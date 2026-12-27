"""LiteLLM callback for our runs: spending cap, reasoning level, cost log.

Runs after the kit's own two callbacks. It writes to the file PLE_CALLS what
each call asked for and what it cost: names and numbers only, never the text of
a request or a reply.

One cap holds for the entry and the judge together, and no call may pass it.
Before a call goes out it is booked at the highest price it can have; afterwards
the booking gives way to the real cost. A call whose cost never comes, such as
one the client broke off, keeps counting at its highest price.

For Claude on Anthropic's own service it also fills in what LiteLLM 1.90 does
not know, and stops the run once the account's credit is used up.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

import litellm
from fastapi import HTTPException
from litellm.integrations import custom_logger
from litellm.llms.openrouter.chat import transformation

LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
JUDGE_SUFFIX = "-judge"  # how the kit marks a judge's request
LEAST_OUTPUT = 4096  # tokens; a call for which the cap leaves less is refused
MOST_OUTPUT = 65536  # tokens, for a call that names no limit
IMAGE_TOKENS = 5000  # more than any model here counts for one image
CLAUDE = "anthropic/"  # how LiteLLM names Anthropic's own service
CLAUDE_IMAGE = 3136  # what Claude counts for the largest image the entry sends, 1568 pixels a side
# Lets Claude leave out thinking that a shortened conversation has made invalid,
# where it could refuse the whole request.
BETA = "thinking-binding-controls-2026-08-01"
KEEP_GOING = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
NO_CREDIT = re.compile(r"credit balance is too low|API usage limits|enforced_spend_limit|billing_error")
LONGEST_CALL = 2000  # seconds; LiteLLM gives up after 1800
STREAMED_COST: dict[str, float] = {}  # by the reply's id
DROPPED: dict[str, int] = {}  # thinking blocks Claude left out, by the reply's id


def get(obj: Any, *names: str) -> Any:
  """Follows `names` through dictionaries and attributes; None if one is missing."""
  for name in names:
    obj = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
  return obj


def number(value: Any) -> float | None:
  ok = isinstance(value, (int, float)) and not isinstance(value, bool)
  return float(value) if ok else None


def nearest(level: str, known: list[str]) -> str:
  """The level a model knows that is nearest to `level`, the lower one of two."""
  if level not in LEVELS:
    return level
  at = LEVELS.index(level)
  return min(known, key=lambda k: (abs(LEVELS.index(k) - at), LEVELS.index(k)))


def most_tokens(data: dict, claude: bool = False) -> int:
  """A request's input tokens, estimated high: one for every two characters.

  Closer for Claude, where a long prompt has another price: one for every three
  characters, and one for five of a signature, which stands for hidden thinking.
  """
  messages = data.get("messages") or []
  if claude:  # the thinking blocks are in there a second time, which is not sent
    messages = [{k: v for k, v in m.items() if k != "provider_specific_fields"} for m in messages]
  text = json.dumps([messages, data.get("tools")], default=str)
  text, images = re.subn(r"data:image/[^\"]+", "", text)
  if not claude:
    return len(text) // 2 + images * IMAGE_TOKENS
  signatures = sum(map(len, re.findall(r'"signature": "([^"]*)"', text)))
  return (len(text) - signatures) // 3 + signatures // 5 + images * CLAUDE_IMAGE


def price_for(rule: dict, tokens: float) -> dict:
  """The price list that holds for a prompt of this many tokens."""
  long = rule.get("price_long")
  return long if long and tokens > long["over"] else rule["price"]


def listed_cost(rule: dict, usage: Any) -> float | None:
  """A call's cost in US$ by our own price list; None without word of its tokens."""
  prompt, output = number(get(usage, "prompt_tokens")), number(get(usage, "completion_tokens"))
  if prompt is None or output is None:
    return None
  price = price_for(rule, prompt)
  read = get(usage, "prompt_tokens_details", "cached_tokens") or 0
  written = get(usage, "cache_creation_input_tokens") or 0
  parts = ((prompt - read - written, "input"), (read, "cached"), (written, "cache_write"), (output, "output"))
  return sum(n * price.get(kind, price["input"]) for n, kind in parts) / 1e6


def in_claudes_words(data: dict) -> None:
  """Sets what LiteLLM would drop, or turn into something this model refuses."""
  level = data.pop("reasoning_effort", None)
  for name in ("temperature", "top_p", "top_k"):
    data.pop(name, None)
  for message in data.get("messages") or []:
    # LiteLLM loses a cache mark beside a list of blocks, such as text and a
    # picture; on the last block it stays, and the call reads from the cache.
    if message.get("role") == "user" and message.get("cache_control") and isinstance(message.get("content"), list):
      message["content"][-1]["cache_control"] = message.pop("cache_control")
  data["thinking"] = KEEP_GOING
  if level:
    data["output_config"] = {"effort": level}
  data["extra_headers"] = {"anthropic-beta": BETA}


def teach_litellm(models: set[str]) -> None:
  """Tells LiteLLM what these Claude models take, and lets our header through.

  Without it, LiteLLM drops the thinking settings and the header without a word.
  """
  from litellm import anthropic_beta_headers_manager  # pylint: disable=import-outside-toplevel
  from litellm.llms.anthropic.chat import handler  # pylint: disable=import-outside-toplevel

  able = ("reasoning", "adaptive_thinking", "output_config", "xhigh_reasoning_effort", "max_reasoning_effort",
          "vision", "prompt_caching", "function_calling", "tool_choice")
  facts = {"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 1_000_000,
           "max_output_tokens": 128_000, **{f"supports_{what}": True for what in able}}
  litellm.register_model({name: dict(facts) for name in models})
  # pylint: disable-next=protected-access
  anthropic_beta_headers_manager._load_beta_headers_config()["anthropic"][BETA] = BETA

  read = handler.ModelResponseIterator.chunk_parser

  def count_dropped(self: Any, chunk: dict) -> Any:
    if lost := get(chunk, "message", "input_transformations"):
      DROPPED[self.response_id] = len(lost)
    return read(self, chunk)

  if read.__name__ != "count_dropped":  # LiteLLM may load this file twice
    handler.ModelResponseIterator.chunk_parser = count_dropped


def read_chunk(self: Any, chunk: dict) -> Any:
  """Saves two things LiteLLM 1.90 loses from a streamed OpenRouter reply.

  Its real cost, and Gemini's thought signature when that comes in a chunk of
  its own: Gemini wants it back with the tool call it belongs to. It travels as
  `provider_specific_fields`, which LiteLLM keeps and clients return. Readable
  reasoning is left out, since it already travels as `reasoning_content`.
  """
  cost = number(get(chunk, "usage", "cost"))
  if cost is not None:
    STREAMED_COST[str(chunk.get("id"))] = cost
  for choice in chunk.get("choices") or []:
    delta = choice.get("delta") or {}
    details = delta.pop("reasoning_details", None) or []
    details = [d for d in details if d.get("type") == "reasoning.encrypted"]
    if details:
      delta["provider_specific_fields"] = {"reasoning_details": details}
  return READ_CHUNK(self, chunk)


Handler = transformation.OpenRouterChatCompletionStreamingHandler
READ_CHUNK = Handler.chunk_parser
if READ_CHUNK.__name__ != "read_chunk":  # LiteLLM may load this file twice
  Handler.chunk_parser = read_chunk


class Meter(custom_logger.CustomLogger):
  """Books and counts what the entry and the judge spend."""

  def __init__(self) -> None:
    super().__init__()
    self.rules = json.loads(os.environ["PLE_RULES"])
    self.calls = os.environ["PLE_CALLS"]
    self.spent = 0.0
    self.no_credit = False
    self.booked: dict[str, tuple[str, float, float]] = {}  # calls under way: whose, US$, start

    sides = (self.rules["entry"], self.rules["judge"])
    if claude := {s["model"].removeprefix(CLAUDE) for s in sides if s["model"].startswith(CLAUDE)}:
      teach_litellm(claude)

  def write(self, **line: Any) -> None:
    with open(self.calls, "a", encoding="utf-8") as f:
      f.write(json.dumps({"at": round(time.time(), 1), **line}) + "\n")

  def room(self, who: str) -> float:
    """What may still be spent, in US$; the entry has to leave the judge's part."""
    keep = self.rules["keep_usd"] if who == "entry" else 0.0
    return self.rules["cap_usd"] - keep - self.spent - sum(b[1] for b in self.booked.values())

  def refusal(self, who: str, why: str) -> HTTPException:
    """Notes a refusal of ours. At a 403 the entry and the kit do not try again."""
    self.write(who=who, status=f"refused: {why}")
    return HTTPException(403, {"error": f"this run's {who}: {why}"})

  async def book(self, who: str, data: dict) -> dict:
    """Books a call at its highest price, lowering its output limit if need be.

    Returns:
      The output limit asked for, the one sent, and the booking.

    Raises:
      HTTPException: If the cap leaves too little for a useful answer, or the
        prompt is longer than the profile allows; the entry then shortens it.
    """
    rule = self.rules[who]
    name = "max_completion_tokens" if data.get("max_completion_tokens") else "max_tokens"
    wanted, tokens = int(data.get(name) or MOST_OUTPUT), most_tokens(data, rule["model"].startswith(CLAUDE))
    if (most := rule.get("largest_call")) and tokens > most:
      self.write(who=who, status="too long", input=tokens)
      # In the words at which each shortens its prompt by itself: the entry, and a task's grader.
      why = (f"This model's maximum context length is {most} tokens. However, you requested {tokens + wanted}"
             f" tokens ({tokens} in the messages, {wanted} in the completion).")
      raise HTTPException(400, {"error": (
          f"prompt is too long: {tokens} tokens > {most} maximum" if who == "judge" else why)})
    price = price_for(rule, tokens)
    inputs = tokens * max(price["input"], price.get("cache_write", 0)) / 1e6
    while True:
      left = self.room(who) - inputs
      limit = min(wanted, int(left / price["output"] * 1e6)) if price["output"] else wanted
      # Calls under way are booked too high, so wait for their real cost first.
      busy = any(time.time() - start < LONGEST_CALL for _, _, start in self.booked.values())
      if limit == wanted or not busy:
        break
      await asyncio.sleep(1)
    if limit < min(wanted, LEAST_OUTPUT):
      raise self.refusal(who, "spending cap reached")
    data[name] = limit
    usd = inputs + limit * price["output"] / 1e6
    self.booked[str(data.get("litellm_call_id"))] = (who, usd, time.time())
    return {"wanted": wanted, "limit": limit, "booked": round(usd, 5)}

  def settle(self, data: dict) -> tuple[str, float]:
    """Ends a booking; returns whose it was and its amount, 0 if there was none."""
    who, usd, _ = self.booked.pop(str(data.get("litellm_call_id")), ("", 0.0, 0.0))
    return who, usd

  def cut_short(self, data: dict) -> None:
    """Counts a call that ended without word of its cost."""
    who, usd = self.settle(data)
    if who:
      self.spent += usd
      self.write(who=who, status="cut short", cost=usd, cost_from="highest price")

  async def async_pre_call_hook(
      self, user_api_key_dict: Any, cache: Any, data: dict, call_type: str
  ) -> dict:
    # effort_default has already taken the suffix off data["model"].
    asked = get(data, "proxy_server_request", "body") or {}
    who = "judge" if str(asked.get("model") or "").endswith(JUDGE_SUFFIX) else "entry"
    rule = self.rules[who]
    if data.get("model") != rule["serves"]:
      # As on the evaluation server: an entry reaches only its own model.
      raise HTTPException(403, {"error": f"this key serves {rule['serves']}"})
    if self.no_credit:
      raise self.refusal(who, "the account's credit is used up")
    booking = await self.book(who, data)
    for message in data.get("messages") or []:
      fields = message.get("provider_specific_fields")
      if isinstance(fields, dict) and fields.get("reasoning_details"):
        message["reasoning_details"] = fields.pop("reasoning_details")
    if rule["efforts"]:
      effort = data.get("reasoning_effort")
      level = effort.get("effort") if isinstance(effort, dict) else effort
      # Always say one: a provider's own default can be lower. Without a level
      # from the entry it is the highest, as in the kit's proxy.
      data["reasoning_effort"] = nearest(level or "max", rule["efforts"])
    self.write(who=who, status="asked", effort=asked.get("reasoning_effort"),
               sent=data.get("reasoning_effort"), **booking)
    if rule["model"].startswith(CLAUDE):
      in_claudes_words(data)
    data["model"] = rule["routes"][0]
    return data

  async def async_post_call_streaming_iterator_hook(
      self, user_api_key_dict: Any, response: Any, request_data: dict
  ) -> Any:
    """Passes a stream on. LiteLLM logs nothing when one breaks off."""
    try:
      async for chunk in response:
        yield chunk
    except BaseException:  # also when the client has hung up
      self.cut_short(request_data)
      raise

  async def async_post_call_failure_hook(
      self, request_data: dict, original_exception: Exception, user_api_key_dict: Any,
      traceback_str: str | None = None,
  ) -> HTTPException | None:
    """The call has failed for good. A provider's refusal costs nothing."""
    if isinstance(original_exception, (litellm.Timeout, litellm.APIConnectionError)):
      self.cut_short(request_data)  # the provider may have worked on it
      return None
    who, _ = self.settle(request_data)
    if not who or not NO_CREDIT.search(str(original_exception)):
      return None
    self.no_credit = True  # nothing will go through any more, so nothing is tried
    return self.refusal(who, "the account's credit is used up")

  def whose(self, kwargs: dict) -> str:
    route = get(kwargs, "litellm_params", "metadata", "model_group")
    return "judge" if route in self.rules["judge"]["routes"] else "entry"

  async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
    who, usage = self.whose(kwargs), get(response_obj, "usage")
    _, highest = self.settle(kwargs)
    cost, source = number(get(usage, "cost")), "provider"
    if cost is None:
      cost = STREAMED_COST.pop(str(get(response_obj, "id")), None)
    if cost is None and self.rules[who]["priced"]:
      cost, source = listed_cost(self.rules[who], usage), "price list"
    if cost is None:
      cost, source = highest, "highest price"
    self.spent += cost
    self.write(
        who=who,
        status="ok",
        model=self.rules[who]["model"],
        input=get(usage, "prompt_tokens") or 0,
        cached=get(usage, "prompt_tokens_details", "cached_tokens") or 0,
        written=get(usage, "cache_creation_input_tokens") or 0,
        output=get(usage, "completion_tokens") or 0,
        reasoning=get(usage, "completion_tokens_details", "reasoning_tokens") or 0,
        dropped=DROPPED.pop(get(response_obj, "id"), 0),
        cost=cost,
        cost_from=source,
        seconds=round((end_time - start_time).total_seconds(), 1),
    )

  async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
    """One attempt failed; LiteLLM may make another."""
    error = kwargs.get("exception")
    if not isinstance(error, HTTPException):  # our own refusals are already written
      code = get(error, "status_code") or ""
      self.write(who=self.whose(kwargs), status=f"failed: {type(error).__name__} {code}".strip())


instance = Meter()
