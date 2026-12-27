"""Tests of the runner that need neither Docker, Linux, a key nor the internet.

  ../.venv/Scripts/python.exe -m pytest test_runner.py

Real here: LiteLLM at the pinned version with the generated configuration and
the kit's callbacks, the kit's own code for the entry's settings, records and
digests, its eval/run.py behind kit_launch.py, git, gpg.
Stand-ins: the model providers (Provider, Claude), and for whole runs the kit
(FAKE_EVAL). LITELLM_EXE names an installed litellm; without it, uv fetches it.
"""

import argparse
import asyncio
import contextlib
import datetime
import hashlib
import http.server
import importlib
import io
import json
import os
import pathlib
import random
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import types

import openai
import pytest
import yaml

import run as runner

HERE = pathlib.Path(__file__).resolve().parent
OFFICIAL = HERE.parent / "official"
SECRET = "TASK-SECRET-7f3a"  # stands for anything a task, a model or the kit says
CALL = {"id": "call_1", "type": "function", "function": {"name": "exec", "arguments": "{}"}}
SIGNED = [{"type": "reasoning.encrypted", "data": "SIGNATURE", "id": "call_1",
           "format": "google-gemini-v1", "index": 0}]
USAGE = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cost": 0.5,
         "prompt_tokens_details": {"cached_tokens": 800},
         "completion_tokens_details": {"reasoning_tokens": 150}}


class Provider(http.server.BaseHTTPRequestHandler):
  """Answers as OpenRouter documents it, and keeps what it was sent."""

  def log_message(self, *args):
    pass

  def send(self, body: bytes, kind: str = "application/json", status: int = 200):
    self.send_response(status)
    self.send_header("Content-Type", kind)
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    self.send(json.dumps({"data": {"usage": 1.25, "limit": 10}}).encode())

  def do_POST(self):
    asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    self.server.seen.append(asked)
    refuse = "opus-5.5" in asked["model"] and "refuse" in json.dumps(asked["messages"])
    reason = "content_filter" if refuse else "tool_calls"
    message = {"role": "assistant", "content": None, "reasoning": SECRET,
               "reasoning_details": SIGNED, "tool_calls": [CALL]}
    head = {"id": f"gen-{len(self.server.seen)}", "provider": "Google", "model": asked["model"], "created": 1}
    said, usage = json.dumps(asked["messages"]), dict(USAGE)
    if "fail" in said:
      return self.send(b'{"error": {"message": "bad request", "code": 400}}', status=400)
    if "dear" in said:  # the most this request allows
      most, limit = asked["provider"]["max_price"], asked.get("max_completion_tokens") or asked["max_tokens"]
      usage["cost"] = (len(said) // 2 * most["prompt"] + limit * most["completion"]) / 1e6
    if "slow" in said:  # a client that has not the patience hangs up
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.end_headers()
      piece = {**head, "object": "chat.completion.chunk", "choices": [
          {"index": 0, "delta": {"role": "assistant", "content": "word "}, "finish_reason": None}]}
      try:
        for _ in range(30):
          self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
          self.wfile.flush()
          time.sleep(0.1)
      except OSError:
        pass
      return None
    if not asked.get("stream"):
      choice = {"index": 0, "finish_reason": reason, "message": message}
      return self.send(json.dumps(
          {**head, "object": "chat.completion", "choices": [choice], "usage": usage}).encode())
    deltas = [
        ({"role": "assistant", "content": "", "reasoning": SECRET, "reasoning_details": [
            {"type": "reasoning.text", "text": SECRET, "format": "google-gemini-v1", "index": 0}]}, None),
        ({"role": "assistant", "content": None, "tool_calls": [{"index": 0, **CALL}]}, None),
        ({"role": "assistant", "content": "", "reasoning_details": SIGNED}, None),
        ({"role": "assistant", "content": ""}, reason),
    ]
    chunks = [{**head, "object": "chat.completion.chunk",
               "choices": [{"index": 0, "delta": d, "finish_reason": f}]} for d, f in deltas]
    chunks.append({**head, "object": "chat.completion.chunk", "usage": usage,
                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
    text = ": OPENROUTER PROCESSING\n\n" + "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    self.send((text + "data: [DONE]\n\n").encode(), "text/event-stream")


class Claude(http.server.BaseHTTPRequestHandler):
  """A strict /v1/messages for claude-haiku-5-5: refuses what the real one refuses.

  It checks that thinking comes back signed, and in the conversation it was
  written in. Words in the last message choose the answer.
  """

  BETA = "thinking-binding-controls-2026-08-01"
  FIELDS = {"model", "max_tokens", "messages", "system", "tools", "tool_choice", "stream", "thinking",
            "output_config", "metadata", "stop_sequences", "cache_control", "service_tier"}
  log_message, send = Provider.log_message, Provider.send

  @staticmethod
  def before(body, upto):
    """What thinking in message `upto` is bound to. Cache marks do not count."""
    def plain(x):
      if isinstance(x, dict):
        x = {k: plain(v) for k, v in x.items() if k != "cache_control"}
        if isinstance(x.get("content"), str):  # the real service takes both as the same
          x["content"] = [{"type": "text", "text": x["content"]}]
        return x
      return [plain(v) for v in x] if isinstance(x, list) else x
    return json.dumps(plain([body.get("system"), body.get("tools"), body["messages"][:upto]]), sort_keys=True)

  def verdict(self, body):
    """Why the request is refused, "" if it is not, and how many thinking blocks are left out."""
    think, messages = body.get("thinking") or {}, body["messages"]
    binding, betas = think.get("block_binding"), self.headers.get("anthropic-beta") or ""
    for why, wrong in {
        "Extra inputs are not permitted": set(body) - self.FIELDS or set(think) - {"type", "display", "block_binding"}
                                          or (binding and self.BETA not in betas)
                                          or any(set(m) != {"role", "content"} for m in messages),
        "max_tokens: Field required": not isinstance(body.get("max_tokens"), int),
        "thinking.type is not supported": think.get("type") not in (None, "adaptive", "disabled"),
        "output_config.effort": (body.get("output_config") or {}).get("effort", "low") not in (
            "low", "medium", "high", "xhigh", "max"),
        "A maximum of 4 blocks with cache_control": json.dumps(body).count('"cache_control"') > 4,
        "first message must use the user role": messages[0]["role"] != "user",
        "does not support assistant message prefill": messages[-1]["role"] == "assistant",
    }.items():
      if wrong:
        return why, 0
    called, left_out = set(), 0
    for i, message in enumerate(messages):
      blocks = message["content"]
      blocks = [{"type": "text", "text": blocks}] if isinstance(blocks, str) else blocks
      if not blocks or any(b["type"] == "text" and not b["text"].strip() for b in blocks):
        return f"messages.{i}: content must be non-empty", 0
      if message["role"] == "user" and called != {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}:
        return f"messages.{i}: tool_use ids without tool_result", 0
      called = {b["id"] for b in blocks if b["type"] == "tool_use"}
      for block in (b for b in blocks if b["type"] == "thinking"):
        if block.get("signature") not in self.server.signed:
          return f"messages.{i}: Invalid `signature` in `thinking` block", 0
        if self.server.signed[block["signature"]] != self.before(body, i):
          if (binding or {}).get("prefix_mismatch_behavior") != "drop_block":
            return f"messages.{i}: The block is bound to a different conversation", 0
          left_out += 1
    return "", left_out

  def do_POST(self):
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    why, left_out = self.verdict(body)
    last = json.dumps(body["messages"][-1])
    if not why and ("EMPTY BALANCE" in last or self.server.empty):
      why = "Your credit balance is too low to access the Anthropic API."
    self.server.seen.append(types.SimpleNamespace(body=body, refused=why, dropped=left_out, key=self.headers["x-api-key"]))
    if why:
      error = {"type": "invalid_request_error", "message": why}
      return self.send(json.dumps({"type": "error", "error": error}).encode(), status=400)
    n = len(self.server.seen)
    self.server.signed[f"sig-{n}"] = self.before(body, len(body["messages"]))
    blocks, stop = [{"type": "thinking", "thinking": "", "signature": f"sig-{n}"}], "end_turn"
    if "DECLINE" in last:
      blocks, stop = [], "refusal"
    elif "CALL A TOOL" in last and (body.get("tool_choice") or {}).get("type") != "none":
      blocks += [{"type": "text", "text": f"Looking at {SECRET}."},
                 {"type": "tool_use", "id": f"toolu_{n}", "name": body["tools"][0]["name"], "input": {"command": "ls"}}]
      stop = "tool_use"
    else:
      blocks.append({"type": "text", "text": f"answer {n}"})
    usage = {"input_tokens": 1000, "cache_creation_input_tokens": 9000,
             "cache_read_input_tokens": 140_000 if "DEAR" in last else 40_000, "output_tokens": 200}
    message = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": body["model"], "stop_sequence": None,
               "input_transformations": [{"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}] * left_out}
    if not body.get("stream"):
      return self.send(json.dumps({**message, "content": blocks, "stop_reason": stop, "usage": usage}).encode())
    events = [("message_start", {"message": {**message, "content": [], "stop_reason": None,
                                             "usage": {**usage, "output_tokens": 1}}})]
    for i, block in enumerate(blocks):
      if block["type"] == "thinking":
        start, delta = {**block, "signature": ""}, {"type": "signature_delta", "signature": block["signature"]}
      elif block["type"] == "text":
        start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
      else:
        start, delta = {**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
      events += [("content_block_start", {"index": i, "content_block": start}),
                 ("content_block_delta", {"index": i, "delta": delta}), ("content_block_stop", {"index": i})]
    events += [("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 200}}),
               ("message_stop", {})]
    self.send("".join(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n" for k, v in events).encode(),
              "text/event-stream")


@contextlib.contextmanager
def listening(handler, path=""):
  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
  server.seen, server.signed, server.empty = [], {}, False
  server.url = f"http://127.0.0.1:{server.server_port}{path}"
  threading.Thread(target=server.serve_forever, daemon=True).start()
  yield server
  server.shutdown()


@pytest.fixture(scope="module")
def provider():
  with listening(Provider, "/api/v1") as server:
    yield server


@pytest.fixture(scope="module")
def claude():
  with listening(Claude) as server:
    yield server


def config(url: str, claude_url: str) -> dict:
  """The real config with the stand-ins' addresses."""
  cfg = runner.load_config(HERE / "config.yaml")
  for up in cfg["profiles"].values():
    for side in (up, runner.judge_of(cfg, up)):
      side["api_base"] = claude_url if side["model"].startswith("anthropic/") else url
    if "credit" in up:
      up["credit"] = 1.0  # the tests have their own: the real one runs out
  return cfg


def free_port() -> int:
  """A port that is free, as is the one above it, below those that the system hands out by itself."""
  for port in random.sample(range(20000, 32000, 2), 100):
    with contextlib.suppress(OSError), socket.socket() as one, socket.socket() as other:
      one.bind(("127.0.0.1", port))
      other.bind(("127.0.0.1", port + 1))
      return port
  raise AssertionError("no free port")


def installed_litellm(cfg, path, port):
  exe = os.environ.get("LITELLM_EXE")
  cmd = [exe, "--config", str(path), "--port", str(port)] if exe else REAL_COMMAND(cfg, path, port)
  # Listening beyond this machine would raise a Windows firewall question.
  return [w for w in cmd if w not in ("--host", "0.0.0.0")] + ["--host", "127.0.0.1"]


REAL_COMMAND = runner.litellm_command


def make_entry(folder: pathlib.Path) -> pathlib.Path:
  """An entry that declares Neon, in a git repository of its own."""
  folder.mkdir()
  (folder / "submission.yaml").write_text(
      "name: trial-entry\nmodel_api: google-cloud/gemini-4-neon\n"
      "serve: python {src}/serve.py\nenv: {A: '1'}\n")
  (folder / "settings.py").write_text("HARNESS_VISION = HARNESS_TRACE = REASONING_EFFORT = 1\n"
                                      "COMPACT_AT_TOKENS = MAX_OUTPUT_TOKENS = HARNESS_TOKEN_BUDGET = HARNESS_COST_BUDGET = 1\n"
                                      "HARNESS_SURVEY = HARNESS_SECOND_OPINION = HARNESS_SWEEP = HARNESS_REVIEW_ROUNDS = 1\n")
  (folder / "serve.py").write_text("")
  (folder / ".gitignore").write_text("__pycache__/\n")
  subprocess.run(["git", "init", "-q", str(folder)], check=True)
  return folder


KIT = f"""
import json, os, pathlib, sys
if sys.platform == "win32":
  sys.path.insert(0, {str(HERE.parent / "testrig")!r})
  import winkit; winkit.install()
sys.path.insert(0, {str(OFFICIAL)!r})
from kit import check, export, spec
entry, own_server = pathlib.Path(sys.argv[1]), sys.argv[2] or None
sub = spec.load(entry)
print(json.dumps({{"env": check.runtime(sub, dict(os.environ), base_url=own_server).env, "sub_env": sub.env,
                  "record": export.provenance(entry, sub.name, sub.model.api)}}))
"""


# ---- the model proxy: real LiteLLM, real kit callbacks ----------------------


PROFILES = {  # the model OpenRouter is asked for, and what becomes of each level
    "deepseek": ("deepseek/deepseek-v4.1-flash-1214", "none none low low high high max | max"),
    "flash": ("google/gemini-3.8-flash", "low low low medium high high high | high"),
    "hydrogen": ("google/gemini-4-hydrogen", "low low low medium high xhigh xhigh | xhigh"),
    "final": ("google/gemini-4-neon", "low low low medium high xhigh xhigh | xhigh"),
}


@contextlib.contextmanager
def proxied(cfg, profile, box, switches, **money):
  """The proxy, called as the kit's own code tells the entry's container to call it."""
  up = cfg["profiles"][profile]
  runner.entry_copy(make_entry(box / "mine"), up, switches, box / "entry")
  with runner.proxy(cfg, up, OFFICIAL, box, free_port(), **money) as env:
    own = up["model_api"].startswith("openai-compatible/")
    values = {**env, **({"MODEL_API_KEY": env["MODEL_PROXY_KEY"]} if own else {})}
    done = subprocess.run([sys.executable, "-c", KIT, str(box / "entry"), env["MODEL_PROXY_URL"] + "/v1" if own else ""],
                          capture_output=True, text=True, env={**os.environ, **values}, timeout=100)
    assert done.returncode == 0, done.stderr[-1500:]
    kit = json.loads(done.stdout.splitlines()[-1])
    url = re.sub(r"//[^:/]+:", "//127.0.0.1:", kit["env"]["MODEL_BASE_URL"])  # we are not in a container
    api = openai.OpenAI(base_url=url, api_key=kit["env"]["MODEL_API_KEY"], max_retries=0)
    yield types.SimpleNamespace(api=api, url=url, kit=kit, name=kit["env"]["MODEL_NAME"], up=up, env=env,
                                calls=box / "calls.jsonl", profile=profile)


@pytest.fixture(scope="module", params=list(PROFILES))
def client(request, provider, tmp_path_factory):
  patch = pytest.MonkeyPatch()
  patch.setenv("OPENROUTER_API_KEY", "sk-or-upstream")
  patch.setattr(runner, "litellm_command", installed_litellm)
  cfg = config(provider.url, "http://127.0.0.1:9")
  switches = {"HARNESS_TRACE": "1", "REASONING_EFFORT": "low"}
  with proxied(cfg, request.param, tmp_path_factory.mktemp(request.param), switches, cap=60, keep=2) as c:
    provider.seen.clear()
    c.seen = provider.seen
    yield c
  patch.undo()


def ask(client, model=None, messages=None, **kw):
  return client.api.chat.completions.create(
      model=model or client.name, messages=messages or [{"role": "user", "content": SECRET}], **kw)


def lines(client, count=0):
  """How calls ended, by the cost log: once it holds `count` lines and is quiet."""
  found, quiet_since = [], time.time()
  for _ in range(150):
    now = [x for x in map(json.loads, client.calls.read_text().splitlines()) if x["status"] != "asked"]
    if len(now) != len(found):
      found, quiet_since = now, time.time()
    if len(found) >= count and time.time() - quiet_since > 0.5:
      return found
    time.sleep(0.1)
  raise AssertionError(f"{len(found)} lines, wanted {count}")


def test_the_kit_records_the_model_that_really_ran(client):
  ask(client)
  called, recorded = client.seen[-1]["model"], client.kit["record"]["model_api"]
  assert called == PROFILES[client.profile][0]
  assert recorded == client.up["model_api"] and runner.same_model(recorded, called)
  assert client.name == recorded.split("/")[1]  # the harness reads its limits from this name
  assert client.kit["sub_env"] == {"A": "1", "HARNESS_TRACE": "1", "REASONING_EFFORT": "low"}


def test_only_private_hosts_get_the_request(client):
  ask(client)
  rules = client.seen[-1]["provider"]
  assert rules["zdr"] is True and rules["data_collection"] == "deny"
  price = client.up["price"]
  assert rules["max_price"] == {"prompt": price["input"], "completion": price["output"]}  # what the cap counts with
  if client.profile == "deepseek":
    assert rules["order"] == rules["only"] == ["deepinfra/fp8", "river", "coreweave/fp8"]
    assert client.seen[-1]["service_tier"] == "default"
  else:
    assert rules["only"] == ["google-vertex"]


def test_effort_arrives_as_sent_or_as_the_nearest_level(client):
  wanted, unset = PROFILES[client.profile][1].split(" | ")
  levels = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
  for level, arrives in zip(levels, wanted.split()):
    ask(client, stream=True, reasoning_effort=level).close()
    assert client.seen[-1]["reasoning_effort"] == arrives, level
  ask(client)
  assert client.seen[-1]["reasoning_effort"] == unset
  noted = runner.spending(client.calls)["entry"]["efforts"]
  for level, arrives in zip(levels, wanted.split()):
    assert noted[level if level == arrives else f"{level} sent as {arrives}"] >= 1
  assert noted[f"unset sent as {unset}"] >= 1


def test_a_request_like_the_harness_sends_arrives_whole(client):
  tools = [{"type": "function", "function": {"name": "exec", "description": "d", "parameters": {
      "type": "object", "properties": {"cmd": {"type": "string"}}}}}]
  picture = [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
  list(ask(client, messages=[{"role": "user", "content": picture}], tools=tools, tool_choice="auto", stream=True,
           stream_options={"include_usage": True}, max_completion_tokens=65536, reasoning_effort="high"))
  sent = client.seen[-1]
  assert sent["tools"] == tools and sent["tool_choice"] == "auto" and sent["stream"] is True
  assert 65536 in (sent.get("max_completion_tokens"), sent.get("max_tokens"))
  assert sent["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png")


def test_streamed_call_records_the_real_cost_and_no_text(client):
  before = len(lines(client))
  list(ask(client, stream=True, stream_options={"include_usage": True}))
  line = lines(client, before + 1)[-1]
  assert (line["who"], line["status"], line["cost"], line["cost_from"]) == ("entry", "ok", 0.5, "provider")
  assert (line["input"], line["cached"], line["output"], line["reasoning"]) == (1000, 800, 200, 150)
  assert SECRET not in client.calls.read_text()


def test_a_reply_the_client_cuts_off_counts_at_its_highest_price(client):
  before = len(lines(client))
  stream = ask(client, messages=[{"role": "user", "content": "slow"}], stream=True, max_completion_tokens=10_000)
  next(iter(stream))
  stream.close()
  line = lines(client, before + 1)[before]
  assert (line["who"], line["status"], line["cost_from"]) == ("entry", "cut short", "highest price")
  assert 0 < line["cost"] - 10_000 * client.up["price"]["output"] / 1e6 < 0.001
  ask(client)  # and the run goes on


def test_a_refused_call_costs_nothing(client):
  before = len(lines(client))
  with pytest.raises(openai.BadRequestError):
    ask(client, messages=[{"role": "user", "content": "fail"}])
  ended = lines(client, before + 1)[before:]
  assert all(x["status"].startswith("failed") and "cost" not in x for x in ended)


def test_signatures_survive_a_round_trip(client):
  """Gemini needs its signature back; our client returns extra delta fields as they came."""
  extra = {}
  for chunk in ask(client, stream=True):
    for choice in chunk.choices:
      for key, value in (choice.delta.model_extra or {}).items():
        if isinstance(value, dict):  # as base_agent.py merges them
          old = extra.setdefault(key, {})
          extra[key] = {**old, **{k: old.get(k, []) + v if isinstance(v, list) else v for k, v in value.items()}}
        elif value is not None and key not in ("reasoning_content", "reasoning"):
          extra[key] = value
  turn = {"role": "assistant", "content": None, "tool_calls": [CALL], "reasoning_content": "thoughts", **extra}
  ask(client, messages=[{"role": "user", "content": "x"}, turn,
                        {"role": "tool", "tool_call_id": "call_1", "content": "y"}])
  back = client.seen[-1]["messages"][1]
  assert back["reasoning_details"] == SIGNED and back["reasoning_content"] == "thoughts"
  assert not back.get("provider_specific_fields")


def test_judge_has_its_own_model_and_no_added_level(client):
  reply = ask(client, "claude-opus-5-5-judge")
  sent = client.seen[-1]
  assert sent["model"] == "anthropic/claude-opus-5.5" and "reasoning_effort" not in sent
  assert sent["provider"]["data_collection"] == "deny" and reply.usage.prompt_tokens == 1000


def test_refused_judge_request_goes_to_the_fallback(client):
  before = len(lines(client))
  ask(client, "claude-opus-5-5-judge", [{"role": "user", "content": "refuse"}])
  assert [s["model"] for s in client.seen[-2:]] == ["anthropic/claude-opus-5.5", "anthropic/claude-opus-5"]
  assert {x["who"] for x in lines(client, before + 2)[before:]} == {"judge"}


def test_entry_cannot_reach_another_model(client):
  others = {"gemini-4-neon", "gemini-3.8-flash", "deepseek-v4.1-flash-1214"} - {client.name}
  for model in ("claude-opus-5-5", "claude-opus-5", "gemini-4-argon", *others):
    seen = len(client.seen)
    with pytest.raises(openai.APIStatusError) as refused:
      ask(client, model)
    assert refused.value.status_code in (400, 403) and len(client.seen) == seen


def test_no_call_passes_the_cap_of_entry_and_judge(client):  # last: it uses the cap up
  """The provider charges the most each request allows, and still nobody gets past 60 in all."""
  def use_up(model, **limit):
    for _ in range(40):
      try:
        ask(client, model, [{"role": "user", "content": "dear"}], **limit)
      except openai.PermissionDeniedError as exc:
        assert "spending cap reached" in str(exc)
        return sum(x.get("cost") or 0 for x in lines(client))
    raise AssertionError("never stopped")

  wanted = int(10e6 / client.up["price"]["output"])  # 10 US$ a call
  spent = use_up(client.name, max_completion_tokens=wanted)
  assert 57.9 < spent <= 58  # the judge's 2 are left alone
  assert client.seen[-1].get("max_completion_tokens", client.seen[-1].get("max_tokens")) < wanted
  assert 59.89 < use_up("claude-opus-5-5-judge", max_tokens=32000) <= 60
  totals = runner.spending(client.calls)
  assert all(totals[who]["refused"] and totals[who]["shortened"] for who in ("entry", "judge"))


# ---- Claude: our entry's own code, the real LiteLLM, a strict stand-in ------

PICTURE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Runs a command.", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


@contextlib.contextmanager
def speaking(cfg, profile, box, **money):
  """The proxy for a profile with its own switches; `say` calls it as our entry does."""
  patch, loop = pytest.MonkeyPatch(), asyncio.new_event_loop()
  patch.setattr(runner, "litellm_command", installed_litellm)
  switches = dict(w.split("=") for w in cfg["profiles"][profile]["switches"].split())
  with proxied(cfg, profile, box, switches, **money) as c:
    for name, value in {**c.kit["env"], "MODEL_BASE_URL": c.url}.items():
      patch.setenv(name, value)
    patch.syspath_prepend(str(HERE.parent / "harness"))
    patch.setattr(sys, "dont_write_bytecode", True)
    c.base = importlib.import_module("base_agent")

    def say(messages, tool_choice="auto"):
      agent = types.SimpleNamespace(
          session=types.SimpleNamespace(time_left=lambda: None), output_limit=lambda: 32000, responses=False, tools=TOOLS,
          effort={"reasoning_effort": c.base.EFFORT}, token_limit="max_completion_tokens", messages=messages)
      return loop.run_until_complete(c.base.Agent.stream(agent, messages, tool_choice, 0))

    c.say = say
    yield c
    loop.run_until_complete(c.base.client.close())
  loop.close()
  patch.undo()
  for name in ("base_agent", "taskbridge"):
    sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def haiku(claude, tmp_path_factory):
  with pytest.MonkeyPatch.context() as patch:
    patch.setenv("ANTHROPIC_API_KEY", "sk-ant-upstream")
    cfg = config("http://127.0.0.1:9", claude.url)
    with speaking(cfg, "haiku", tmp_path_factory.mktemp("haiku"), cap=0.4, keep=0.1) as c:
      c.seen = claude.seen
      yield c


def test_haiku_keeps_its_thinking_until_the_entry_shortens_the_conversation(haiku):
  effort = haiku.kit["sub_env"]["REASONING_EFFORT"]
  messages = [{"role": "system", "content": "An engineer."}, {"role": "user", "content": f"CALL A TOOL {SECRET}"}]
  for turn in range(5):
    reply = haiku.say(messages)
    assert reply.finish == "tool_calls" and reply.usage.prompt_tokens == 50_000
    messages += [reply.message(), {"role": "tool", "tool_call_id": reply.calls[0]["id"], "content": f"{turn} CALL A TOOL"}]
    if turn == 2:
      messages.append({"role": "user", "content": [
          {"type": "text", "text": "a drawing, CALL A TOOL"}, {"type": "image_url", "image_url": {"url": PICTURE}}]})
  assert [(x.refused, x.dropped, x.key) for x in haiku.seen] == [("", 0, "sk-ant-upstream")] * 5
  for sent in (x.body for x in haiku.seen):
    assert sent["model"] == "claude-haiku-5-5" and sent["max_tokens"] == 32000  # the proxy's own limit
    assert sent["output_config"] == {"effort": effort}
    assert sent["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert 2 <= json.dumps(sent).count('"cache_control"') <= 4
  text = json.dumps(haiku.seen[-1].body["messages"])
  assert text.count('"signature"') == 4 and '"media_type": "image/png"' in text

  messages[3]["content"] = "[shortened]"
  assert haiku.say(messages, "none").text == "answer 6"
  assert (haiku.seen[-1].refused, haiku.seen[-1].dropped) == ("", 4)  # all thinking after the change
  line = lines(haiku, 6)[-1]
  assert (line["who"], line["model"], line["dropped"]) == ("entry", "anthropic/claude-haiku-5-5", 4)
  assert SECRET not in haiku.calls.read_text() and runner.spending(haiku.calls)["entry"]["efforts"] == {effort: 6}


def test_haiku_costs_what_the_price_list_says(haiku):
  known = len(lines(haiku))
  haiku.say([{"role": "user", "content": "hello"}])
  haiku.say([{"role": "user", "content": "DEAR"}])  # 150,000 tokens
  short, dear = lines(haiku, known + 2)[-2:]
  assert (short["input"], short["cached"], short["written"], short["output"]) == (50_000, 40_000, 9000, 200)
  assert short["cost"] == pytest.approx((1000 * 0.1 + 9000 * 0.125 + 40_000 * 0.01 + 200 * 0.5) / 1e6)
  assert dear["cost"] == pytest.approx((1000 * 0.5 + 9000 * 0.625 + 140_000 * 0.05 + 200 * 2.5) / 1e6)
  assert short["cost_from"] == dear["cost_from"] == "price list"


def test_haiku_judges_under_its_own_name(haiku):
  known = len(lines(haiku))
  reply = haiku.api.chat.completions.create(
      model=haiku.env["JUDGE_MODEL"] + "-judge", temperature=0, max_completion_tokens=32000,
      messages=[{"role": "system", "content": "Grade."}, {"role": "user", "content": SECRET}])
  assert reply.choices[0].message.content.startswith("answer") and haiku.seen[-1].refused == ""
  assert haiku.seen[-1].body["model"] == "claude-haiku-5-5" and "output_config" not in haiku.seen[-1].body
  line = lines(haiku, known + 1)[-1]
  assert (line["who"], line["model"], line["cost_from"]) == ("judge", "anthropic/claude-haiku-5-5", "price list")


def test_haiku_sends_a_long_prompt_back_so_that_the_entry_shortens_it(haiku):
  before, base = len(haiku.seen), haiku.base
  with pytest.raises(openai.BadRequestError) as failed:
    haiku.say([{"role": "user", "content": "word " * 60_000}])
  said = str(failed.value)
  assert base.CONTEXT_FULL.search(said) and base.WINDOW_RE.search(said)[1] == "98000"
  assert int(base.PROMPT_RE.search(said)[2]) > 98_000  # so it shortens, not only asks for less output
  assert len(haiku.seen) == before and lines(haiku)[-1]["status"] == "too long"


def test_haiku_declining_ends_the_reply_as_filtered(haiku):
  assert haiku.say([{"role": "user", "content": "DECLINE"}]).finish == "content_filter"


def test_haiku_without_credit_is_asked_no_more(haiku):  # last: nothing goes out after it
  before = len(haiku.seen)
  with pytest.raises(openai.PermissionDeniedError, match="credit is used up"):
    haiku.say([{"role": "user", "content": "EMPTY BALANCE"}])
  for name in (haiku.name, haiku.env["JUDGE_MODEL"] + "-judge"):
    with pytest.raises(openai.PermissionDeniedError, match="credit is used up"):
      ask(haiku, model=name)
  assert len(haiku.seen) == before + 1
  spent = runner.spending(haiku.calls)
  assert all("credit is used up" in spent[who]["refused"] for who in ("entry", "judge"))


# ---- the spending rules alone -----------------------------------------------


@pytest.fixture
def meter(monkeypatch, tmp_path):
  """The callback alone. An output token costs 10 US$ per million, the cap is 1.50, 0.50 of it the judge's."""
  class Refusal(Exception):
    def __init__(self, status_code, detail):
      super().__init__(status_code, detail)

  handler = type("Handler", (), {"chunk_parser": lambda self, chunk: chunk})
  for name, what in {
      "fastapi": {"HTTPException": Refusal},
      "litellm": {"Timeout": TimeoutError, "APIConnectionError": ConnectionError},
      "litellm.integrations": {"custom_logger": types.SimpleNamespace(CustomLogger=object)},
      "litellm.llms.openrouter.chat": {"transformation": types.SimpleNamespace(
          OpenRouterChatCompletionStreamingHandler=handler)},
  }.items():
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**what))
  side = {"price": {"input": 1, "output": 10}, "routes": ["m"], "model": "m", "priced": False}
  monkeypatch.setenv("PLE_RULES", json.dumps({"cap_usd": 1.5, "keep_usd": 0.5, "entry": side, "judge": {**side, "routes": ["j"]}}))
  monkeypatch.setenv("PLE_CALLS", str(tmp_path / "calls.jsonl"))
  monkeypatch.syspath_prepend(str(HERE))
  monkeypatch.delitem(sys.modules, "proxy_hooks", raising=False)
  yield __import__("proxy_hooks").instance
  sys.modules.pop("proxy_hooks", None)


def test_a_call_waits_for_the_real_cost_of_those_under_way(meter):
  now = datetime.datetime.now()
  call = lambda name: {"litellm_call_id": name, "messages": [], "max_tokens": 49_000}  # 0.49 at its highest price

  async def ends(name, **usage):
    await meter.async_log_success_event({"litellm_call_id": name}, {"id": name, "usage": usage}, now, now)

  async def go():
    for name in "ab":
      assert (await meter.book("entry", call(name)))["limit"] == 49_000
    third = asyncio.create_task(meter.book("entry", call("c")))  # does not fit beside them
    await asyncio.sleep(0.1)
    await ends("a", cost=0.01)
    await asyncio.sleep(0.1)
    assert not third.done()
    await ends("b", cost=0.01)
    assert (await third)["limit"] == 49_000
    await ends("c")  # no word of its cost: 0.49, so 0.49 of the entry's 1.00 is left
    data = call("d")
    assert 48_000 < (await meter.book("entry", data))["limit"] < 49_000 and data["max_tokens"] < 49_000
    await meter.async_post_call_failure_hook(data, TimeoutError(), None)  # may have cost all of it
    with pytest.raises(Exception, match="spending cap reached"):
      await meter.book("entry", call("e"))
    assert (await meter.book("judge", call("f")))["limit"] == 49_000  # its part was kept

  asyncio.run(go())
  assert 0.99 < meter.spent <= 1.0


def test_a_prompt_that_is_too_long_is_refused_in_words_its_sender_understands(meter):
  long = {"messages": [{"role": "user", "content": "word " * 1000}], "max_tokens": 100}
  said = {}
  for who in ("entry", "judge"):
    meter.rules[who]["largest_call"] = 1000
    with pytest.raises(Exception) as refused:
      asyncio.run(meter.book(who, dict(long)))
    code, detail = refused.value.args
    assert code == 400 and not meter.booked and not meter.spent
    said[who] = detail["error"]
  # What the tasks' graders look for before they cut their longest text and ask again.
  tokens, most = map(int, re.search(r"prompt is too long: (\d+) tokens > (\d+) maximum", said["judge"]).groups())
  assert tokens > most == 1000
  assert "maximum context length is 1000 tokens" in said["entry"] and "prompt is too long" not in said["entry"]


def test_grading_a_saved_run_has_limits_of_its_own():
  cfg = runner.load_config(HERE / "config.yaml")
  up, job = cfg["profiles"]["haiku"], {"judged": True}
  first, again = runner.judge_of(cfg, up), runner.judge_of(cfg, up, again=True)
  assert "largest_call" not in first and again["largest_call"] < up["price_long"]["over"]
  assert {k: v for k, v in again.items() if k not in ("keep_usd", "largest_call")} == {
      k: v for k, v in first.items() if k != "keep_usd"}
  most = {mode: runner.allowance(cfg, types.SimpleNamespace(profile="haiku", mode=mode), job) for mode in ("run", "judge")}
  assert most["run"] == (up["cap_usd"], first["keep_usd"]) and most["judge"] == (again["keep_usd"],) * 2


def test_calls_at_once_near_the_cap_take_turns(meter):
  """Each fits only alone, so they go one after the other, every one with its full limit."""
  now, under_way, most, limits = datetime.datetime.now(), 0, 0, []

  async def one(name):
    nonlocal under_way, most
    booking = await meter.book("entry", {"litellm_call_id": name, "messages": [], "max_tokens": 90_000})
    under_way += 1
    most = max(most, under_way)
    await asyncio.sleep(0.2)
    under_way -= 1
    limits.append(booking["limit"])
    await meter.async_log_success_event({"litellm_call_id": name}, {"id": name, "usage": {"cost": 0.02}}, now, now)

  async def go():
    await asyncio.wait_for(asyncio.gather(*(one(f"call {n}") for n in range(4))), 30)

  asyncio.run(go())
  assert most == 1 and limits == [90_000] * 4 and not meter.booked


# ---- the launcher: the kit's real eval/run.py -------------------------------


def test_launcher_pins_time_limit_and_dataset(tmp_path):
  """Runs the kit's staging and task lookup, with stand-ins for what Windows lacks."""
  task = tmp_path / "tasks" / "some-task"
  (task / "tests").mkdir(parents=True)
  (task / "task.toml").write_text(
      '[metadata]\ngrading = "checks"\n[environment]\ncpus = 2\n[agent]\ntimeout_sec = 21600\n[verifier]\ntimeout_sec = 60\n')
  code = f"""
import pathlib, sys
if sys.platform == "win32":
  sys.path.insert(0, {str(HERE.parent / "testrig")!r})
  import winkit; winkit.install()
sys.path.insert(0, {str(HERE)!r})
import kit_launch
run = kit_launch.load(pathlib.Path({str(OFFICIAL)!r}), 250 * 60, "a" * 40)
staged = run.stage_tasks({{"some-task": pathlib.Path({str(task)!r})}}, pathlib.Path({str(tmp_path / "staged")!r}), None)
asked = []
run.stack.cache_root = lambda: pathlib.Path({str(tmp_path / "cache")!r})
def download(repo, revision, ids, cache, token):
  asked.append(revision)
  for t in ids:
    (cache / "tasks" / t).mkdir(parents=True); (cache / "tasks" / t / "task.toml").write_text("")
run.download_tasks = download
found = run.resolve_tasks(["some-task"], None, {{}})
print("LIMIT", run.task_toml(staged["some-task"])["agent"]["timeout_sec"], "ASKED", asked,
      "RECORD", run.tasks_record(found, None)["tasks_revision"])
"""
  done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
  assert f"LIMIT 15000 ASKED ['{'a' * 40}'] RECORD {'a' * 40}" in done.stdout, done.stderr[-2000:]


# ---- whole runs with a stand-in kit -----------------------------------------

FAKE_EVAL = '''
import json, os, pathlib, sys, time, urllib.request
import yaml
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from kit import spec
def latest_revision(repo, token): raise SystemExit("not pinned")
def ask(base, key, model):
  body = {"model": model, "reasoning_effort": "medium", "max_completion_tokens": 32000, "messages": [{"role": "user", "content": "TASK-SECRET-7f3a"}]}
  urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
      {"Authorization": "Bearer " + key, "Content-Type": "application/json"})).read()
def main(argv):
  print("TASK-SECRET-7f3a", sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k or "PASS" in k))
  print("LIMIT", spec.AGENT_TIMEOUT_SEC, "COMMIT", latest_revision("", ""))
  mode, after = os.environ.get("FAKE_MODE", "ok"), lambda f: argv[argv.index(f) + 1]
  proxy, key = os.environ["MODEL_PROXY_URL"] + "/v1", os.environ["MODEL_PROXY_KEY"]
  regrade, replay = "--regrade" in argv, "--artifacts" in argv
  out = pathlib.Path(after("--regrade") if regrade else after("--out"))
  if regrade:
    saved = json.loads((out / "results.json").read_text())
    task, api = saved["tasks"][0]["id"], saved["model"]
  else:
    task = after("--tasks")
    text = (pathlib.Path(after("--artifacts") if replay else argv[0]) / "submission.yaml").read_text()
    api = yaml.safe_load(text)["model_api"]
    print("ENV", text)
  trial = out / "attempt1/jobs/dev" / (task[:32] + "__x1")
  (trial / "verifier").mkdir(parents=True, exist_ok=True)
  (trial / "agent").mkdir(exist_ok=True)
  (trial / "agent" / "session.log").write_text("TASK-SECRET-7f3a, as HARNESS_TRACE=1 writes it")
  if mode == "hang": time.sleep(600)
  if mode == "crash": raise RuntimeError("TASK-SECRET-7f3a")
  if not regrade and not replay:
    own = api.startswith("openai-compatible/")
    ask(after("--model-base-url") if own else proxy, os.environ["MODEL_API_KEY"] if own else key, api.split("/", 1)[1])
  if replay: assert (pathlib.Path(after("--artifacts")) / "artifacts" / task / "files" / "a.txt").exists()
  else:
    made = out / "artifacts" / task / "files"
    made.mkdir(parents=True, exist_ok=True); (made / "a.txt").write_text("made")
    (out / "artifacts" / "manifest.json").write_text(json.dumps({"dev_set": "d", "tasks": {task: {"files": {"a.txt": "id"}}},
        "harness": {"tree": "t", "model_api": api, "files": {"serve.py": "1", "README.md": task}}}))
  failed = mode == "judge down"
  if not failed: ask(proxy, key, os.environ.get("JUDGE_MODEL", "claude-opus-5-5") + "-judge")  # as the kit does
  (trial / "verifier" / "grade.json").write_text(json.dumps({"items": {"a": {"p": 1, "G": 1}, "b": {"p": 0.5, "G": 0}}}))
  (out / "tasks" / task).mkdir(parents=True, exist_ok=True)
  (out / "tasks" / task / "instruction.md").write_text("TASK-SECRET-7f3a")
  row = {"id": task, "score": 0 if failed else 0.75, "measured": not failed, "seconds": 600,
         "status": "grader failed: TASK-SECRET-7f3a" if failed else "done",
         "kind": "grader failed" if failed else "done", "trial": str(trial.relative_to(out)), "graded_by": ""}
  (out / "results.json").write_text(json.dumps({"submission": "t", "model": api, "tasks": [row]}))
  return int(failed)
'''


FAKE_CHECK = '''
import json, os, pathlib, sys, urllib.request
import yaml
entry, work = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[sys.argv.index("--work") + 1])
model = yaml.safe_load((entry / "submission.yaml").read_text())["model_api"]
print("TASK-SECRET-7f3a", sys.argv[1], model, sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k or "PASS" in k))
body = {"model": model.split("/")[1], "max_completion_tokens": 512, "messages": [{"role": "user", "content": "Reply with the word OK."}]}
urllib.request.urlopen(urllib.request.Request(os.environ["MODEL_PROXY_URL"] + "/v1/chat/completions", json.dumps(body).encode(),
    {"Authorization": "Bearer " + os.environ["MODEL_PROXY_KEY"], "Content-Type": "application/json"})).read()
(work / "source").mkdir(parents=True)
for name in ("source/serve.py", "bundle.tar.gz", "relay.log"): (work / name).write_text("TASK-SECRET-7f3a")
failed = os.environ.get("FAKE_MODE") == "smoke fails"
stages = [{"name": "model", "status": "pass", "detail": "TASK-SECRET-7f3a"}, {"name": "smoke", "status": "fail" if failed else "pass"}]
(work / "check.json").write_text(json.dumps({"stages": stages}))
sys.exit(int(failed))
'''


@pytest.fixture(scope="module")
def fake_kit(tmp_path_factory):
  root = tmp_path_factory.mktemp("fakekit")
  shutil.copytree(OFFICIAL / "kit" / "model_proxy", root / "kit" / "model_proxy")
  (root / "eval").mkdir()
  shutil.copyfile(OFFICIAL / "eval" / "dev_set.yaml", root / "eval" / "dev_set.yaml")
  (root / "eval" / "run.py").write_text(FAKE_EVAL)
  (root / "kit" / "spec.py").write_text("AGENT_TIMEOUT_SEC = 21600\n")
  (root / "kit" / "__main__.py").write_text(FAKE_CHECK)
  shutil.copyfile(OFFICIAL / "kit" / "artifacts.py", root / "kit" / "artifacts.py")
  (root / ".gitignore").write_text("__pycache__/\n")
  git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
  for words in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
    subprocess.run(git + words, check=True, capture_output=True)
  return root, subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()


@pytest.fixture
def world(provider, claude, fake_kit, tmp_path, monkeypatch, capfd):
  """`world(*args)` runs the runner's command line and returns (code, log)."""
  cfg = config(provider.url, claude.url)
  cfg["pins"].update(kit_url=str(fake_kit[0]), kit=fake_kit[1])
  (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
  entry, port = make_entry(tmp_path / "entry"), free_port()
  home = tmp_path / "g"
  home.mkdir()
  for name, value in {"GNUPGHOME": str(home), "RESULTS_PASSPHRASE": "p" * 40, "HF_TOKEN": "hf_x",
                      "OPENROUTER_API_KEY": "sk-or-upstream", "ANTHROPIC_API_KEY": "sk-ant-upstream",
                      "GITHUB_ACTIONS": "true"}.items():
    monkeypatch.setenv(name, value)
  monkeypatch.setattr(runner, "litellm_command", installed_litellm)
  monkeypatch.setattr(runner, "kit_python", lambda kit: pathlib.Path(sys.executable))
  monkeypatch.setattr(runner, "preflight", lambda *a: runner.passphrase())
  for name, stand_in in {"prepare_tools": None, "images": {}, "make_room": None}.items():
    monkeypatch.setattr(runner, name, lambda *a, _v=stand_in: _v)

  def arguments(*words, port=port):
    folders = ["--config", tmp_path / "config.yaml", "--results", tmp_path / "results", "--work", tmp_path / "work"]
    if words[0] != "collect":
      folders += ["--entry", entry, "--port", port, *([] if "--profile" in words else ["--profile", "deepseek"])]
    return [str(w) for w in (words[0], *folders, *words[1:])]

  def command(*words):
    capfd.readouterr()
    code = runner.main(arguments(*words))
    said = capfd.readouterr()
    log = said.out + said.err
    if words[0] != "collect":  # what a public log would show
      assert SECRET not in log and "sk-" not in log and "ppp" not in log
      left = [p for p in (tmp_path / "work").glob("*/runs/**/*") if p.is_file()]
      assert not left, f"unencrypted files left: {left[:3]}"
    return code, log

  command.arguments = arguments
  command.work = tmp_path / "work" / str(port)
  command.path = tmp_path
  command.names = lambda: sorted(p.name.removesuffix(runner.BUNDLE) for p in (tmp_path / "results").rglob("*.gpg"))
  yield command
  subprocess.run(["gpgconf", "--homedir", str(home), "--kill", "all"], capture_output=True)


def test_run_resume_judge_collect(world, monkeypatch):
  """The whole way with the real LiteLLM: run, resume, judge again, collect."""
  task = "fire-test-validation-memo"  # graded by the judge
  code, log = world("run", "--tasks", task, "--set", "HARNESS_VISION=0", "--agent-minutes", 250)
  assert code == 0 and "1 of 1 finished" in log and "1 to do for at most $2.50" in log
  [name] = world.names()
  assert re.fullmatch(rf"deepseek-[0-9a-f]{{8}}__{task}__r1", name)
  assert SECRET.encode() not in (world.path / "results" / (name + runner.BUNDLE)).read_bytes()
  again = ("--tasks", task, "--set", "HARNESS_VISION=0", "--agent-minutes", 250)
  assert "0 to do" in world("run", *again)[1]  # finished runs are skipped
  assert "1 to do" in world("plan", *again, "--runs", 2)[1] or len(json.loads(
      world("plan", *again, "--runs", 2)[1].split("jobs=")[1])) == 1
  assert json.loads(world("plan", "--tasks", task)[1].split("jobs=")[1])  # other switches, other run
  assert world("judge", *again)[0] == 0
  assert world.names() == [name, f"{name}__j1"]
  assert "0 to do" in world("judge", *again)[1]

  assert world("collect", "--out", world.path / "c")[0] == 2  # never in a public log
  monkeypatch.delenv("GITHUB_ACTIONS")
  code, table = world("collect", "--out", world.path / "c")
  row = next(x for x in table.splitlines() if x.startswith("| deepseek-")).split(" | ")
  assert row[1:11] == ["openai-compatible/deepseek-v4.1-flash-1214", task, "1", "0.75", "broken", "claude-opus-5-5",
                       "1000", "800", "200", "0.5"], row
  assert "judged again 1" in table and "mean 0.750 over 1 of 29" in table and "cost $1.50" in table
  assert "entry's effort medium sent as low" in table
  assert "judge: 1 calls with less output, for the cap" in table  # judged again, with the judge's part only
  kept = world.path / "c" / name
  text = (kept / "eval.log").read_text()
  assert "LIMIT 15000" in text and "HARNESS_VISION: '0'" in text and "A: '1'" in text
  assert "['HF_TOKEN', 'MODEL_API_KEY', 'MODEL_PROXY_KEY']" in text  # no provider key, no passphrase
  assert (kept / "run" / "results.json").exists() and not (kept / "run" / "tasks").exists()
  summary = json.loads((kept / "summary.json").read_text())
  assert summary["switches"] == {"HARNESS_VISION": "0"} and summary["key_usage_usd"] == [1.25, 1.25]


def test_a_busy_dataset_host_is_asked_again(monkeypatch):
  answers, waits = [429, 503, 200, 401], []
  monkeypatch.setenv("HF_TOKEN", "hf_x")
  monkeypatch.setattr(runner, "http_status", lambda *_: (answers.pop(0), b""))
  monkeypatch.setattr(runner.time, "sleep", waits.append)
  runner.check_dataset("c" * 40)
  assert answers == [401] and len(waits) == 2
  with pytest.raises(runner.Stop, match="accept its terms"):  # a refusal is final
    runner.check_dataset("c" * 40)
  assert len(waits) == 2


def test_a_haiku_run_names_its_judge_and_ends_with_the_credit(world, claude, monkeypatch):
  haiku, task = ("--profile", "haiku", "--tasks"), "fire-test-validation-memo"  # graded by the judge
  up = config("http://127.0.0.1:9", claude.url)["profiles"]["haiku"]
  own, runs = dict(w.split("=") for w in up["switches"].split()), int(up["credit"] / up["cap_usd"] / 17) + 1
  code, log = world("plan", *haiku, "plain", "--runs", str(runs))
  assert code == 2 and f"{17 * runs} jobs may cost ${17 * runs * up['cap_usd']:.2f} together" in log  # more than the account holds
  assert "jobs=" not in log
  assert world("plan", *haiku, "first")[0] == 0
  code, log = world("run", *haiku, task, "--set", "HARNESS_TRACE=1 REASONING_EFFORT=max")
  assert code == 0 and f"1 to do for at most ${up['cap_usd']:.2f}" in log
  first = world.names()
  monkeypatch.setattr(claude, "empty", True)
  code, log = world("run", *haiku, "roof-deck-design,mv-conveyance-study")
  assert code == 1 and log.count("the model account's credit is used up") == 1  # the second task is not begun
  assert len(world.names()) == len(first) + 1  # what there is of the first is kept

  monkeypatch.delenv("GITHUB_ACTIONS")
  table = world("collect", "--out", world.path / "c")[1]
  assert "openai-compatible/claude-haiku-5-5, judged by claude-haiku-5-5" in table
  row = next(x for x in table.splitlines() if x.startswith("| haiku-") and task in x).split(" | ")
  assert row[4:11] == ["0.75", "broken", "claude-haiku-5-5", "50000", "40000", "200", "0.0017"], row
  summary = json.loads((world.path / "c" / first[0] / "summary.json").read_text())
  assert summary["judge"] == "anthropic/claude-haiku-5-5" and summary["switches"] == {
      **own, "REASONING_EFFORT": "max", "HARNESS_TRACE": "1"}
  assert "['HF_TOKEN', 'MODEL_API_KEY', 'MODEL_PROXY_KEY']" in (world.path / "c" / first[0] / "eval.log").read_text()


def test_the_kits_check_runs_with_our_model_and_is_never_a_result(world, claude, monkeypatch):
  told = "claude-haiku-5-5 in place of google-cloud/gemini-4-neon: a smoke test"
  [job] = json.loads(world("plan", "--profile", "haiku", "--mode", "check")[1].split("jobs=")[1])
  assert job["task"] == "kit-check" and job["name"].startswith("check-")
  code, log = world("check", "--profile", "haiku", "--set", "HARNESS_TRACE=1")
  assert code == 0 and "1 to do for at most $0.05" in log and told in log and "model pass, smoke pass" in log
  assert claude.seen[-1].body["model"] == "claude-haiku-5-5" and claude.seen[-1].refused == ""
  monkeypatch.setenv("FAKE_MODE", "smoke fails")
  code, log = world("check", "--profile", "haiku")
  assert code == 1 and "model pass, smoke fail" in log

  monkeypatch.delenv("GITHUB_ACTIONS")
  into = make_entry(world.path / "submission")
  code, said = world("collect", "--out", world.path / "c", "--into", into)
  assert code == 2 and said.count(told) == 2 and "| check-" not in said and not (into / "artifacts").exists()
  kept = world.path / "c" / world.names()[0]
  assert "'HF_TOKEN'" not in (kept / "eval.log").read_text() and "check google-cloud/gemini-4-neon" in (kept / "eval.log").read_text()
  assert sorted(p.name for p in (kept / "check").iterdir()) == ["check.json", "relay.log"]


def test_artifacts_go_into_the_entry_and_name_their_model(light, monkeypatch):
  tasks = "roof-deck-design,mv-conveyance-study"  # the stand-in kit gives each another README
  assert light("run", "--tasks", tasks, "--profile", "final")[0] == 0
  assert light("run", "--tasks", "roof-deck-design", "--profile", "hydrogen")[0] == 0
  monkeypatch.delenv("GITHUB_ACTIONS")
  into, configs = make_entry(light.path / "submission"), {n.split("__")[0].split("-")[0]: n.split("__")[0] for n in light.names()}
  words = ("collect", "--out", light.path / "c", "--into", into, "--only-config")
  assert "one configuration" in light(*words[:-1])[1]
  code, said = light(*words, configs["final"])
  assert code == 0 and "WARNING" not in said and "google-cloud/gemini-4-hydrogen" in said  # in the table
  held = json.loads((into / "artifacts" / "manifest.json").read_text())
  assert sorted(held["tasks"]) == ["mv-conveyance-study", "roof-deck-design"]
  assert held["harness"]["model_api"] == "google-cloud/gemini-4-neon"
  assert all((into / "artifacts" / t / "files" / "a.txt").exists() for t in held["tasks"])
  code, said = light(*words, configs["hydrogen"])
  assert code == 2 and "WARNING: these artifacts were made with google-cloud/gemini-4-hydrogen" in said
  assert "another model" in said  # and never mixed with the declared model's


class LightProxy:
  """Takes LiteLLM's place where only the runner's own steps are tested."""

  CODE = """
import http.server, json, os, sys
class H(http.server.BaseHTTPRequestHandler):
  def log_message(self, *a): pass
  def reply(self):
    self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
  do_GET = reply
  def do_POST(self):
    model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
    line = {"who": "judge" if model.endswith("-judge") else "entry", "status": "ok", "cost": 0.5,
            "input": 1, "cached": 0, "output": 1, "reasoning": 0}
    open(os.environ["PLE_CALLS"], "a").write(json.dumps(line) + "\\n"); self.reply()
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.fixture
def light(world, monkeypatch):
  monkeypatch.setattr(runner, "litellm_command", lambda cfg, path, port: [sys.executable, "-c", LightProxy.CODE, str(port)])
  monkeypatch.setattr(runner, "LAST_COSTS", 0)
  return world


def test_failed_judge_is_graded_later_without_a_new_run(light, monkeypatch):
  monkeypatch.setenv("FAKE_MODE", "judge down")
  words = ("--tasks", "eor-review-corrections")
  assert light("run", *words)[0] == 1
  [name] = light.names()
  assert ".ungraded-" in name
  assert "0 to do; 1 earlier runs wait" in light("run", *words)[1]  # not paid for twice
  monkeypatch.setenv("FAKE_MODE", "ok")
  assert light("judge", *words)[0] == 0
  assert name.split(".ungraded")[0] in light.names() and "wait" not in light("run", *words)[1]
  monkeypatch.delenv("GITHUB_ACTIONS")
  table = light("collect", "--out", light.path / "c")[1]
  assert "| 0.75 | broken |" in table and "mean 0.750" in table


def test_however_a_run_ends_its_session_log_is_only_in_the_bundle(light, monkeypatch):
  """Crashed, out of time, cancelled, killed: `light` checks the log and that no plain file is left."""
  words = ("run", "--tasks", "roof-deck-design", "--set", "HARNESS_TRACE=1")
  stamps = iter(range(10**13, 10**14))
  real = time.strftime
  monkeypatch.setattr(runner.time, "strftime", lambda f, *a: str(next(stamps)) if f == "%Y%m%d%H%M%S" else real(f, *a))

  monkeypatch.setenv("FAKE_MODE", "crash")
  assert light(*words)[0] == 1
  monkeypatch.setenv("FAKE_MODE", "hang")
  code, log = light(*words, "--deadline-minutes", "0.2")
  assert code == 1 and "out of time" in log

  class Killed(BaseException):
    """Nothing of ours runs after it, as after SIGKILL."""

  wait = subprocess.Popen.wait
  def interrupted(kind):
    def stand_in(process, timeout=None):
      if "kit_launch" in str(process.args) and not hasattr(process, "told"):
        process.told = True
        while not list(light.work.rglob("session.log")):
          time.sleep(0.1)
        raise kind
      return wait(process, timeout)
    return stand_in

  monkeypatch.setattr(subprocess.Popen, "wait", interrupted(KeyboardInterrupt))
  code, log = light(*words)  # Ctrl-C, SIGTERM or a cancelled job
  assert code == 130 and "cancelled" in log
  monkeypatch.setattr(subprocess.Popen, "wait", interrupted(Killed))
  with pytest.raises(Killed):
    light(*words)
  assert list(light.work.rglob("session.log"))  # still there in plain text ...
  monkeypatch.setattr(subprocess.Popen, "wait", wait)
  monkeypatch.setenv("FAKE_MODE", "ok")
  code, log = light(*words)  # ... until the next start, whatever it does
  assert code == 0 and "encrypted what an interrupted run had left" in log

  names = light.names()
  assert len(names) == 5 and sum(".unfinished-" in n for n in names) == 4
  monkeypatch.delenv("GITHUB_ACTIONS")
  table = light("collect", "--out", light.path / "c")[1]
  assert table.count("NOT MEASURED") == 4 and "cancelled" in table and "interrupted" in table
  assert all(list((light.path / "c" / n).rglob("session.log")) for n in names)


def test_two_runs_at_once_share_only_the_results(light, capfd):
  codes = {}
  def go(task, port):
    codes[task] = runner.main(light.arguments("run", "--tasks", task, port=port))
  threads = [threading.Thread(target=go, args=(t, free_port())) for t in ("roof-deck-design", "mv-conveyance-study")]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  assert set(codes.values()) == {0} and len(light.names()) == 2, capfd.readouterr()
  with socket.socket() as other:
    other.bind(("127.0.0.1", 0))
    other.listen()
    busy = other.getsockname()[1]
    monkey = pytest.MonkeyPatch()
    monkey.setattr(runner, "answers", lambda url: True)
    code = runner.main(light.arguments("run", "--tasks", "roof-deck-design", "--again", port=busy))
    monkey.undo()
  assert code == 1 and "another --port" in capfd.readouterr().out


def test_only_a_change_of_code_makes_a_run_new(tmp_path):
  entry = make_entry(tmp_path / "e")
  first = runner.code_digest(entry, OFFICIAL)
  (entry / "docs").mkdir()
  (entry / "__pycache__").mkdir()
  for name in ("README.md", "LICENSE", "docs/changelog.txt", "__pycache__/x.pyc"):
    (entry / name).write_text("new")
  assert runner.code_digest(entry, OFFICIAL) == first
  (entry / "settings.py").write_bytes((entry / "settings.py").read_bytes() + b"# more\n")
  assert runner.code_digest(entry, OFFICIAL) != first
  from kit import artifacts
  assert (runner.DOCS.pattern, runner.DOCS.flags) == (artifacts.DOCS_RE.pattern, artifacts.DOCS_RE.flags)
  (tmp_path / "plain").mkdir()
  with pytest.raises(runner.Stop, match="git repository"):
    runner.code_digest(tmp_path / "plain", OFFICIAL)


def test_the_declared_model_without_switches_leaves_the_entry_unchanged(tmp_path):
  cfg, entry = runner.load_config(HERE / "config.yaml"), make_entry(tmp_path / "e")
  runner.entry_copy(entry, cfg["profiles"]["final"], {}, tmp_path / "copy")
  assert runner.code_digest(tmp_path / "copy", OFFICIAL) == runner.code_digest(entry, OFFICIAL)
  runner.entry_copy(entry, cfg["profiles"]["hydrogen"], {}, tmp_path / "other")
  assert runner.code_digest(tmp_path / "other", OFFICIAL) != runner.code_digest(entry, OFFICIAL)


def test_unexpected_error_shows_only_its_place(light, monkeypatch):
  def broken(*a):
    raise ValueError(SECRET)
  monkeypatch.setattr(runner, "preflight", broken)
  code, log = light("run", "--tasks", "roof-deck-design")
  assert code == 3 and re.search(r"stopped by ValueError at run.py:\d+", log)


# ---- a model on the job's own machine ---------------------------------------

LLAMA = '''
"""Stands for llama-server: loads for a while, wants its key, thinks and calls a tool."""
import argparse, http.server, json, os, pathlib, threading
p = argparse.ArgumentParser()
for name in ("model", "alias", "host", "port", "load-mode", "ctx-size", "parallel", "threads", "cache-ram", "temp",
             "top-k", "repeat-penalty", "predict", "reasoning-budget"): p.add_argument("--" + name, required=True)
for name in ("jinja", "cache-prompt"): p.add_argument("--" + name, action="store_true", required=True)
a, key, looks = p.parse_args(), os.environ["LLAMA_API_KEY"], []
assert pathlib.Path(a.model).read_bytes() == b"weights" and a.host == "127.0.0.1"
print("TASK-SECRET-7f3a", sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k or "PASS" in k), flush=True)
USAGE = {"prompt_tokens": 3000, "completion_tokens": 100, "total_tokens": 3100, "prompt_tokens_details": {"cached_tokens": 2500}}
CALL = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}
class H(http.server.BaseHTTPRequestHandler):
  def log_message(self, *x): pass
  def send(self, status, body):
    self.send_response(status)
    self.send_header("Content-Type", "application/json" if status != 200 or body[:1] == "{" else "text/event-stream")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers(); self.wfile.write(body.encode())
  def do_GET(self):
    looks.append(1)
    if len(looks) < 3: return self.send(503, json.dumps({"error": {"code": 503, "message": "Loading model"}}))
    if os.environ.get("FAKE_MODEL") == "dies": threading.Timer(1, os._exit, [9]).start()
    self.send(200, json.dumps({"status": "ok"}))
  def do_POST(self):
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    with pathlib.Path(__file__).with_name("seen.jsonl").open("a") as f: f.write(json.dumps([self.path, body]) + "\\n")
    if self.headers["Authorization"] != "Bearer " + key: return self.send(401, json.dumps({"error": {"message": "Invalid API Key"}}))
    head = {"id": "x", "created": 1, "model": a.alias}
    if not body.get("stream"):
      message = {"role": "assistant", "content": "", "reasoning_content": "a thought", "tool_calls": [CALL]}
      return self.send(200, json.dumps({**head, "object": "chat.completion", "usage": USAGE,
          "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}]}))
    deltas = [({"role": "assistant", "content": None}, None), ({"reasoning_content": "a "}, None), ({"reasoning_content": "thought"}, None),
              ({"tool_calls": [{"index": 0, **CALL}]}, None), ({}, "tool_calls")]
    chunks = [{**head, "choices": [{"index": 0, "delta": d, "finish_reason": f}]} for d, f in deltas] + [{**head, "choices": [], "usage": USAGE}]
    self.send(200, "".join("data: " + json.dumps({**c, "object": "chat.completion.chunk"}) + "\\n\\n" for c in chunks) + "data: [DONE]\\n\\n")
http.server.ThreadingHTTPServer((a.host, int(a.port)), H).serve_forever()
'''


class Files(http.server.BaseHTTPRequestHandler):
  log_message, send = Provider.log_message, Provider.send

  def do_GET(self):
    self.send(self.server.files[self.path], "application/octet-stream")


@pytest.fixture
def small(world, monkeypatch):
  """`world`, where the profile `small` fetches its two files from here, the program a stand-in."""
  packed, code, path, command = io.BytesIO(), LLAMA.encode(), world.path / "config.yaml", runner.server_command
  with tarfile.open(fileobj=packed, mode="w:gz") as tar:
    member = tarfile.TarInfo("llama-b1/llama-server")
    member.size = len(code)
    tar.addfile(member, io.BytesIO(code))
  with listening(Files) as here:
    here.files = {"/llama.tar.gz": packed.getvalue(), "/model.gguf": b"weights"}
    world.cfg = yaml.safe_load(path.read_text())
    for part, name in (("program", "/llama.tar.gz"), ("model", "/model.gguf")):
      world.cfg["profiles"]["small"]["server"][part] = {
          "url": here.url + name, "sha256": hashlib.sha256(here.files[name]).hexdigest()}
    path.write_text(yaml.safe_dump(world.cfg))
    world.memory = [14.0, 8.0]  # free before the model is loaded, and from then on
    monkeypatch.setattr(runner, "free_memory", lambda: world.memory.pop(0) if len(world.memory) > 1 else world.memory[0])
    monkeypatch.setattr(runner, "server_command", lambda *a: [sys.executable, *command(*a)])
    yield world


def stopped(port: int) -> bool:
  with socket.socket() as s:
    return s.connect_ex(("127.0.0.1", port)) != 0


def test_the_model_on_this_machine_costs_nothing_and_its_judge_little(small, claude, monkeypatch):
  code, log = small("run", "--profile", "small", "--tasks", "fire-test-validation-memo")  # graded by the judge
  assert code == 0 and "1 to do for at most $0.01" in log
  plain = runner.allowance(small.cfg, argparse.Namespace(profile="small", mode="run"), {"judged": False})
  assert plain == (0, 0)  # without a judge there is nothing to spend
  assert "the model takes 6.0 GB of memory and leaves 8.0 GB" in log and stopped(int(small.work.name) + 1)
  [asked] = map(json.loads, next(small.work.rglob("seen.jsonl")).read_text().splitlines())
  assert asked[0] == "/v1/chat/completions" and asked[1]["max_completion_tokens"] == 32000
  assert claude.seen[-1].body["model"] == "claude-haiku-5-5" and claude.seen[-1].refused == ""

  monkeypatch.delenv("GITHUB_ACTIONS")
  table = small("collect", "--out", small.path / "c")[1]
  row = next(x for x in table.splitlines() if x.startswith("| small-")).split(" | ")
  assert row[4:10] == ["0.75", "broken", "claude-haiku-5-5", "3000", "2500", "100"] and float(row[10]) == 0, row
  assert float(row[11]) > 0 and "at least 8.0 GB of memory free" in row[14]
  [name] = small.names()
  summary = json.loads((small.path / "c" / name / "summary.json").read_text())
  assert summary["cap_usd"] == 0.012 and summary["memory_gb"] == {"model": 6.0, "least_free": 8.0}
  assert f"{SECRET} ['LLAMA_API_KEY']" in (small.path / "c" / name / "model.log").read_text()
  assert "['HF_TOKEN', 'MODEL_API_KEY', 'MODEL_PROXY_KEY']" in (small.path / "c" / name / "eval.log").read_text()


def test_thoughts_and_tool_calls_pass_between_the_entry_and_the_model(small, monkeypatch):
  up, box = small.cfg["profiles"]["small"], small.path / "box"
  up["api_base"] = f"http://127.0.0.1:{free_port()}/v1"
  monkeypatch.setenv("LLAMA_API_KEY", "for-this-start")
  box.mkdir()
  with (runner.model_server(up, argparse.Namespace(work=small.work, mode="run"), box, {}) as watch,
        speaking(small.cfg, "small", box, cap=0.012, keep=0.012) as c):
    messages = [{"role": "system", "content": "An engineer."}, {"role": "user", "content": SECRET}]
    for _ in range(2):
      reply = c.say(messages)
      assert (reply.finish, reply.reasoning, reply.usage.prompt_tokens) == ("tool_calls", "a thought", 3000)
      messages += [reply.message(), {"role": "tool", "tool_call_id": reply.calls[0]["id"], "content": "a.txt"}]
    watch()
    spent = runner.spending(c.calls)["entry"]
    assert (spent["calls"], spent["cost_usd"], spent["cached"], spent["shortened"]) == (2, 0, 5000, 0)
    with pytest.raises(openai.PermissionDeniedError, match="this key serves lfm2.5-8b-a1b"):
      ask(c, model="claude-haiku-5-5")  # the one that costs money
  sent = json.loads(next(small.work.rglob("seen.jsonl")).read_text().splitlines()[-1])[1]
  assert sent["model"] == "lfm2.5-8b-a1b" and sent["tools"] == TOOLS and sent["stream_options"] == {"include_usage": True}
  assert sent["messages"][2]["reasoning_content"] == "a thought"
  assert json.loads(sent["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}


def test_without_its_model_a_run_ends_and_says_so(small, light, monkeypatch):
  words, port = ("run", "--profile", "small", "--tasks", "roof-deck-design"), int(small.work.name) + 1
  small.memory = [9.0, 4.2]
  code, log = small(*words)
  why = "the model does not fit beside a task: it leaves 4.2 GB, and 5 are needed"
  assert code == 1 and why in log and stopped(port)

  small.memory = [8.0]
  (small.work / "models" / "model.gguf").write_bytes(b"damaged")
  code, log = small(*words)
  assert code == 1 and "model.gguf is not the file that the config names" in log
  monkeypatch.setenv("FAKE_MODEL", "dies")
  monkeypatch.setenv("FAKE_MODE", "hang")
  code, log = small(*words)  # with the model fetched anew
  assert code == 1 and "the model server ended during the run" in log and stopped(port)

  assert len(small.names()) == 3 and all(".unfinished-" in n for n in small.names())  # none of them counts
  monkeypatch.delenv("GITHUB_ACTIONS")
  assert f"NOT MEASURED: {why}" in small("collect", "--out", small.path / "c")[1]
  assert not next((small.path / "c").glob("*/summary.json")).with_name("eval.log").exists()  # the kit never began


# ---- settings, limits, workflow ---------------------------------------------


def test_bad_settings_are_refused(light, tmp_path):
  entry = light.path / "entry"
  for words, why in ((["--set", "HARNESS_VISON=0"], "no switch"), (["--set", "VISION=0"], "form HARNESS"),
                     (["--tasks", "nonsense"], "no practice task")):
    code, log = light("run", *words)
    assert code == 2 and why in log
  text = (entry / "submission.yaml").read_text()
  (entry / "submission.yaml").write_text(text.replace("neon", "argon"))
  assert "but the entry declares google-cloud/gemini-4-argon" in light("run", "--profile", "final")[1]
  assert "no profile 'dev'" in light("run", "--profile", "dev")[1]
  cfg = yaml.safe_load((HERE / "config.yaml").read_text())
  for change, why in (({"extra_body": {}}, "data_collection"), ({"price": {"input": 5}}, "needs a price"),
                      ({"keep_usd": 2.5}, "the cap of deepseek is no higher than the judge's part"),
                      ({"model": "openrouter/anthropic/claude-opus-5"}, "would be recorded as claude-opus-5-5")):
    bad = {**cfg, "judge": {**cfg["judge"], **change}}
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(runner.Stop, match=why):
      runner.load_config(tmp_path / "bad.yaml")
  for change, why in (({"data_terms": None}, "haiku does not state its provider's data_terms"),
                      ({"price": {"input": 1, "output": 1}}, "haiku needs a price for cache_write, cached"),
                      ({"judge": {**cfg["profiles"]["haiku"]["judge"], "serves": "claude-opus-5-5"}},
                       "would be recorded as claude-opus-5-5")):
    bad = {**cfg, "profiles": {"haiku": {**cfg["profiles"]["haiku"], **change}}}
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(runner.Stop, match=why):
      runner.load_config(tmp_path / "bad.yaml")


def test_preflight_and_room_with_a_stand_in_docker(monkeypatch, capsys):
  cfg, said = runner.load_config(HERE / "config.yaml"), []
  replies = {"info": f"2 {8 * 2**30} /docker", "images": "a python\nb plebench-serve-t\nc hb__task\nd mine"}
  def docker(cmd, what, *a, **kw):
    said.append(" ".join(cmd))
    if "rm" in cmd:
      raise runner.Stop("an image is in use")
    return "/docker" if cmd[-1] == "{{.DockerRootDir}}" else replies.get(cmd[1], "")
  free, status = {"gb": 100}, {"huggingface.co": 200, "openrouter.ai": 200, "api.anthropic.com": 401}
  monkeypatch.setattr(runner, "quiet", docker)
  monkeypatch.setattr(runner, "docker_free", lambda root: free["gb"])
  monkeypatch.setattr(runner, "http_status", lambda url, headers: (status[url.split("/")[2]], b'{"data": {"limit": 5}}'))
  monkeypatch.setattr(runner.shutil, "which", lambda name: name)
  monkeypatch.setattr(runner.sys, "platform", "linux")
  for name in ("HF_TOKEN", "OPENROUTER_API_KEY", "RESULTS_PASSPHRASE"):
    monkeypatch.delenv(name, raising=False)
  check = lambda: runner.preflight(cfg, cfg["profiles"]["deepseek"], ["les-mesh-resolution"])
  with pytest.raises(runner.Stop, match="at least 32"):
    check()
  monkeypatch.setenv("RESULTS_PASSPHRASE", "p" * 32)
  with pytest.raises(runner.Stop, match="HF_TOKEN is not set"):
    check()
  monkeypatch.setenv("HF_TOKEN", "x")
  monkeypatch.setenv("OPENROUTER_API_KEY", "x")
  check()
  assert "2 CPUs, 8 GB memory, 100 GB free" in (out := capsys.readouterr().out) and "warning: most tasks" in out
  free["gb"] = 20
  check()
  assert "may need about 45 GB" in capsys.readouterr().out
  status["huggingface.co"] = 403
  with pytest.raises(runner.Stop, match="accept its terms"):
    check()
  status["openrouter.ai"] = 401
  with pytest.raises(runner.Stop, match="OPENROUTER_API_KEY was refused"):
    check()
  status["huggingface.co"] = 200
  monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
  monkeypatch.delenv("OPENROUTER_API_KEY")  # this profile needs no other key
  with pytest.raises(runner.Stop, match="ANTHROPIC_API_KEY was refused"):
    runner.preflight(cfg, cfg["profiles"]["haiku"], ["les-mesh-resolution"])

  said.clear()
  runner.make_room(cfg, {"d": "mine"}, allowed=False)  # someone's own machine: a warning only
  assert "--remove-images would" in capsys.readouterr().out and not any(" rm " in s or "prune" in s for s in said)
  runner.make_room(cfg, {"d": "mine"}, allowed=True)  # keeps what was there before and the entry's own image
  assert "docker image rm --force a c" in said and "docker builder prune --force" in said
  said.clear()
  free["gb"] = 100
  runner.make_room(cfg, {"d": "mine"}, allowed=True)
  assert not any(" rm " in s for s in said)


def test_selection():
  cfg = runner.load_config(HERE / "config.yaml")
  ids = runner.dev_tasks(cfg, OFFICIAL)
  assert len(runner.select(cfg, ids, "all")) == 29 and len(runner.select(cfg, ids, "apps")) == 12
  plain, first = runner.select(cfg, ids, "plain"), runner.select(cfg, ids, "first")
  assert len(plain) == 17 and set(first) <= set(plain)
  kinds = {t["id"]: t.get("grading", "checks") for t in yaml.safe_load(
      (OFFICIAL / "eval" / "dev_set.yaml").read_text(encoding="utf-8"))["tasks"]}
  assert [(kinds[t], ids[t]) for t in first].count(("checks", False)) == 2 and len(first) == 3
  assert ("rubric", True) in [(kinds[t], ids[t]) for t in first]
  assert runner.select(cfg, ids, "roof-*, les-mesh-resolution") == ["les-mesh-resolution", "roof-deck-design"]


def test_hard_limits(tmp_path):
  def grade(**files):
    for old in tmp_path.iterdir():
      old.unlink()
    for name, value in files.items():
      (tmp_path / f"{name}.json").write_text(json.dumps(value))
    return runner.hard_limits(tmp_path)
  assert grade(artifacts={"items": {"a": {"p": 1.0, "G": 1.0}}}, metrics={"valid": 1}) == "met"
  assert grade(grade={"per_item": [{"p": 1, "G": 1}, {"p": 0.9, "G": 0}]}) == "broken"
  assert grade(grade={"items": [{"p": 0.8, "H": 1}]}) == "met"
  assert grade(grade={"grades": [{"passed": True}]}) == "-"
  assert grade(grade={"G": 79300, "p": 2}) == "-"  # a quantity, not a flag
  assert grade(metrics={"valid": 0.0}) == "broken" and grade() == "-"


def test_long_paths_from_linux_open_here(light, tmp_path):
  """Trial folders nest deeper than the 260 characters Windows takes by default."""
  name = "run/" + "/".join(["folder" * 12] * 5) + "/file.json"
  with tarfile.open(tmp_path / "x.tgz", "w:gz") as tar:
    info = tarfile.TarInfo(name)
    info.size = 2
    tar.addfile(info, io.BytesIO(b"{}"))
  runner.gpg(["--s2k-count", 65011712, "--output", tmp_path / "x.gpg", "--symmetric", tmp_path / "x.tgz"])
  runner.unpack(tmp_path / "x.gpg", tmp_path / "out")
  with open(runner.far(tmp_path / "out" / name)) as f:
    assert f.read() == "{}"
  runner.remove(tmp_path / "out")
  assert not (tmp_path / "out").exists()


def test_the_passphrase_can_come_from_a_file_and_a_wrong_one_opens_nothing(light, monkeypatch):
  assert light("run", "--tasks", "roof-deck-design")[0] == 0
  monkeypatch.delenv("GITHUB_ACTIONS")
  monkeypatch.setenv("RESULTS_PASSPHRASE", "w" * 40)
  code, said = light("collect", "--out", light.path / "c")
  assert code == 2 and "is RESULTS_PASSPHRASE the one used before?" in said
  monkeypatch.delenv("RESULTS_PASSPHRASE")
  assert "RESULTS_PASSPHRASE must hold" in light("collect", "--out", light.path / "c")[1]
  monkeypatch.delenv("HF_TOKEN")
  secrets = light.path / "local.env"
  secrets.write_text(f"# mine\nHF_TOKEN=hf_unused\nexport RESULTS_PASSPHRASE = '{'p' * 40}'\nPATH=nowhere\n")
  code, said = light("collect", "--out", light.path / "c", "--env", secrets)
  assert code == 0 and "mean 0.750" in said and "ppp" not in said
  assert "HF_TOKEN" not in os.environ and os.environ["PATH"] != "nowhere"  # it takes only what it needs
  assert "cannot be read" in light("collect", "--env", light.path / "none")[1]


def test_workflow():
  text = (HERE / ".github" / "workflows" / "practice.yml").read_text()
  flow = yaml.safe_load(text)
  assert list(flow[True]) == ["workflow_dispatch"]  # YAML reads `on` as true; no fork can start it
  assert flow["permissions"] == {"contents": "read", "actions": "read"}
  inputs, cfg = flow[True]["workflow_dispatch"]["inputs"], runner.load_config(HERE / "config.yaml")
  assert inputs["profile"]["options"] == list(cfg["profiles"]) and inputs["profile"]["default"] == "haiku"
  assert inputs["mode"]["options"] == ["run", "judge", "check"]
  assert inputs["tasks"]["default"] == "first" and inputs["switches"]["default"] == "HARNESS_TRACE=1"
  for job in flow["jobs"].values():
    assert job["timeout-minutes"] <= 360
    for step in job["steps"]:
      assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step.get("uses", "a@" + "0" * 40))  # pinned by commit
      assert "${{" not in step.get("run", "")  # an input is never part of a command
      if "upload" in step.get("uses", ""):  # one encrypted file, never a folder
        assert step["with"]["path"].endswith("}}.tgz.gpg") and "artifact" in step["if"]
      if "HF_TOKEN" in step.get("env", {}):
        assert step["name"] == "Run the task"
  assert text.count("secrets.HF_TOKEN") == text.count("secrets.RESULTS_PASSPHRASE") == 1
  keys = {name: {runner.judge_of(cfg, up)["key"], up["key"]} for name, up in cfg["profiles"].items()}
  assert [n for n, k in keys.items() if "ANTHROPIC_API_KEY" in k] == ["haiku", "small"]  # as the workflow has them
  assert text.count("""contains(fromJSON('["haiku", "small"]'), inputs.profile)""") == 2 and "secrets.LLAMA" not in text


def test_setup_stores_only_the_keys_of_the_profile(tmp_path, monkeypatch, capsys):
  import setup_github  # pylint: disable=import-outside-toplevel
  sent, env = {}, tmp_path / "local.env"

  def gh(*words, stdin=None):
    if words[:2] == ("secret", "set"):
      sent[words[2]] = stdin
    return {"repo deploy-key list": json.dumps([{"id": 1, "title": setup_github.KEY_TITLE}]),
            "secret list --repo": '[{"name": "ENTRY_KEY"}]'}.get(" ".join(words[:3]), "")

  monkeypatch.setattr(setup_github, "gh", gh)
  monkeypatch.setattr(sys, "argv", ["setup_github.py", "me/runner", "me/entry", "--env", str(env)])
  env.write_text("HF_TOKEN=hf_x\nOPENROUTER_API_KEY=sk-or-x\n")
  with pytest.raises(SystemExit, match="add a line ANTHROPIC_API_KEY=... to"):
    setup_github.main()
  env.write_text("HF_TOKEN=hf_x\nOPENROUTER_API_KEY=sk-or-x\nANTHROPIC_API_KEY=sk-ant-x\n")
  setup_github.main()
  said = capsys.readouterr().out
  assert (sent["HF_TOKEN"], sent["ANTHROPIC_API_KEY"], sorted(sent)) == (
      "hf_x", "sk-ant-x", ["ANTHROPIC_API_KEY", "HF_TOKEN", "RESULTS_PASSPHRASE"])
  assert len(sent["RESULTS_PASSPHRASE"]) == 64 and sent["RESULTS_PASSPHRASE"] in env.read_text()
  assert not any(value in said for value in sent.values())
  sent.clear()
  monkeypatch.setattr(sys, "argv", [*sys.argv, "--profile", "small"])  # its model's key is nobody's to give
  setup_github.main()
  assert sorted(sent) == ["ANTHROPIC_API_KEY", "HF_TOKEN", "RESULTS_PASSPHRASE"]
