# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml==6.0.5"]
# ///
"""Runs our entry on the practice tasks with the official kit, results encrypted.

  uv run run.py run     --entry ../harness --tasks first
  uv run run.py judge   --entry ../harness --tasks first
  uv run run.py check   --entry ../harness
  uv run run.py collect --env ../local.env

All but `collect` need Linux with Docker. `collect` works anywhere and is the only
command that shows results. README.md has the setup.

What the others print is ours alone: task ids, phases, exit codes and
minutes. Everything a task, a model, the entry or the kit says goes to files
that end up inside the encrypted bundle, however the run ends.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request

import yaml

HERE = pathlib.Path(__file__).resolve().parent
PORT = 4000  # unless --port says otherwise
LAST_COSTS = 3  # seconds LiteLLM gets to write its last cost lines
DATASET = "google/physical-engineerings-last-exam"
PASSPHRASE = "RESULTS_PASSPHRASE"
BUNDLE = ".tgz.gpg"
SWITCH = re.compile(r"(HARNESS_[A-Z0-9_]+|REASONING_EFFORT|COMPACT_AT_TOKENS|MAX_OUTPUT_TOKENS)=(\S*)")
OWN_SERVER = "openai-compatible/"  # the kit's name for a model we serve ourselves
CLAUDE = "anthropic/"  # LiteLLM's name for Anthropic's own service
# What the kit counts as documentation, not code (DOCS_RE in kit/artifacts.py).
DOCS = re.compile(r"(readme|licen[cs]e|changelog)(\.(md|txt|rst|markdown))?", re.IGNORECASE)
NOT_COPIED = ("__pycache__", ".venv", ".pytest_cache", "artifacts")
# Not in a bundle: the kit's copies of the task folders, and what was unpacked.
NOT_PACKED = ("run/tasks", "entry/.git", "first", "check/source", "check/bundle.tar.gz")
GPG = ["gpg", "--batch", "--yes", "--quiet", "--no-symkey-cache"]
GPG += ["--pinentry-mode", "loopback", "--passphrase-fd", "0"]


class Stop(Exception):
  """A problem to fix before going on. Its text never quotes a task."""


def say(text: str) -> None:
  print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


# ---- settings ---------------------------------------------------------------


def load_config(path: pathlib.Path) -> dict:
  cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
  own = {f"the judge of {name}": up["judge"] for name, up in cfg["profiles"].items() if up.get("judge")}
  for name, up in {**cfg["profiles"], "judge": cfg["judge"], **own}.items():
    needed, judge = {"input", "output"}, "serves" in up
    if up["model"].startswith("openrouter/"):
      rules = (up.get("extra_body") or {}).get("provider") or {}
      if rules.get("data_collection") != "deny":
        raise Stop(f"config: {name} does not set provider.data_collection: deny")
    elif not up.get("data_terms"):
      raise Stop(f"config: {name} does not state its provider's data_terms")
    if up["model"].startswith(CLAUDE):
      needed |= {"cached", "cache_write"}
    if not all(needed <= set(up.get(k) or {}) for k in ("price", *(["price_long"] if "price_long" in up else []))):
      raise Stop(f"config: {name} needs a price for {', '.join(sorted(needed))}, or the cap could not count")
    if not judge and "server" not in up and up["cap_usd"] <= judge_of(cfg, up)["keep_usd"]:
      raise Stop(f"config: the cap of {name} is no higher than the judge's part of it")
    # The kit records the name it is given, so that name has to be the truth.
    recorded = up["serves"] if judge else up["model_api"]
    if not same_model(recorded, up["model"]):
      raise Stop(f"config: {name} calls {up['model']}, but its runs would be recorded as {recorded}")
  return cfg


def judge_of(cfg: dict, up: dict, again: bool = False) -> dict:
  """Who grades the runs of a profile: its own judge, or the one for all.

  With `again`, under the limits that hold for grading a saved run.
  """
  judge = up.get("judge") or cfg["judge"]
  return {**judge, **judge.get("again", {})} if again else judge


def same_model(recorded: str, route: str) -> bool:
  """google-cloud/claude-opus-5-5 is openrouter/anthropic/claude-opus-5.5."""
  names = [n.split("/")[-1].split("@")[0].replace(".", "-") for n in (recorded, route)]
  return names[0] == names[1]


def served(up: dict) -> str:
  """The name the entry asks the proxy for: <id> of `model_api: google-cloud/<id>`."""
  return up["model_api"].split("/", 1)[1]


def load_env(path: pathlib.Path | None, *names: str) -> None:
  """Takes from a file of NAME=value lines the names that the environment lacks."""
  if path is None:
    return
  try:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
  except (OSError, UnicodeError):
    raise Stop(f"{path} cannot be read") from None
  for line in lines:
    match = re.fullmatch(r"\s*(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*", line)
    if match and match[1] in names and not os.environ.get(match[1]):
      os.environ[match[1]] = match[2].strip("'\"")


def declared_model(entry: pathlib.Path) -> str:
  """The `model_api` in the entry's own submission.yaml."""
  try:
    text = (entry / "submission.yaml").read_text(encoding="utf-8")
  except OSError:
    raise Stop(f"{entry} holds no submission.yaml") from None
  return str((yaml.safe_load(text) or {}).get("model_api"))


def parse_switches(words: list[str], entry: pathlib.Path) -> dict[str, str]:
  """Reads NAME=VALUE switches, refusing a name the entry never mentions."""
  found = {}
  code = "".join(p.read_text(encoding="utf-8", errors="replace") for p in entry.glob("*.py"))
  for word in " ".join(words).split():
    match = SWITCH.fullmatch(word)
    if not match:
      raise Stop(f"{word!r} is not of the form HARNESS_NAME=value")
    if match[1] not in code:
      raise Stop(f"the entry has no switch {match[1]}")
    found[match[1]] = match[2]
  return dict(sorted(found.items()))


def code_digest(entry: pathlib.Path, kit: pathlib.Path) -> str:
  """Names the entry's code as the kit sees it, so equal digests are the same code.

  The kit compares the files git would commit, as git stores them, and takes a
  change of README, LICENSE or CHANGELOG for a note only.
  """
  if str(kit) not in sys.path:
    sys.path.append(str(kit))
  from kit import artifacts  # pylint: disable=import-outside-toplevel

  try:
    files = artifacts.harness_files(artifacts.worktree_entries(entry) or ())
  except (artifacts.Unreadable, artifacts.GitFailed):
    raise Stop("git could not list the entry's files") from None
  if not files:
    raise Stop("the entry has to be the top folder of a git repository")
  return hashlib.sha256(json.dumps(only_code(files), sort_keys=True).encode()).hexdigest()


def only_code(files: dict[str, str]) -> dict[str, str]:
  return {p: what for p, what in files.items() if not DOCS.fullmatch(p.rsplit("/", 1)[-1])}


def config_name(cfg: dict, a: argparse.Namespace) -> str:
  """Names what a run depends on: the same name means the same conditions.

  The judge, prices and caps are left out: they do not change what the entry does.
  So is the address of a model of our own, and a.switches has all the switches.
  """
  other = ("cap_usd", "price", "price_long", "credit", "judge", "data_terms", "switches", "api_base")
  up = {k: v for k, v in cfg["profiles"][a.profile].items() if k not in other}
  what = [cfg["pins"], up, a.switches, a.agent_minutes, a.digest]
  text = json.dumps(what, sort_keys=True, default=str)
  return f"{a.profile}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def dev_tasks(cfg: dict, kit: pathlib.Path) -> dict[str, bool]:
  """The practice tasks in order, each with whether its grading asks the judge."""
  dev = yaml.safe_load((kit / "eval" / "dev_set.yaml").read_text(encoding="utf-8"))
  tasks = {t["id"]: t.get("grading", "checks") != "checks" for t in dev["tasks"]}
  if {*cfg["apps"], *cfg["first"]} - set(tasks):
    raise Stop("config: `apps` or `first` names a task the kit does not have")
  return tasks


def select(cfg: dict, ids: list[str], words: str) -> list[str]:
  """Turns `first`, `all`, `plain`, `apps`, ids and patterns into task ids, in order."""
  apps, wanted = set(cfg["apps"]), set()
  groups = {"first": set(cfg["first"]), "all": set(ids), "apps": apps, "plain": set(ids) - apps}
  for word in re.split(r"[\s,]+", words.strip()):
    hits = groups.get(word) or set(fnmatch.filter(ids, word))
    if not hits:
      raise Stop(f"no practice task is called {word!r}")
    wanted |= hits
  return [t for t in ids if t in wanted]


# ---- processes --------------------------------------------------------------


def clean_env(*allow: str, **extra: str) -> dict[str, str]:
  """This process's environment without any secret except those in `allow`."""
  secret = re.compile(r"TOKEN|KEY|PASSPHRASE|PASSWORD|SECRET|CREDENTIAL", re.I)
  kept = {k: v for k, v in os.environ.items() if k in allow or not secret.search(k)}
  if os.name != "nt":  # where `uv tool install` puts Harbor
    kept["PATH"] = f"{pathlib.Path.home()}/.local/bin:{kept.get('PATH', '')}"
  return {**kept, **extra}


def pinned(cfg: dict) -> dict[str, str]:
  return {"UV_EXCLUDE_NEWER": f"{cfg['pins']['packages_until']}T00:00:00Z"}


def quiet(cmd: list, what: str, log: pathlib.Path | None = None, **kw) -> str:
  """Runs a command, returns its output, and never shows it."""
  kw.setdefault("env", clean_env())
  done = subprocess.run(
      [str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw
  )
  text = done.stdout.decode("utf-8", "replace")
  if log:
    with log.open("a", encoding="utf-8") as f:
      f.write(f"$ {what}\n{text}\n")
  if done.returncode:
    raise Stop(f"{what} failed with exit code {done.returncode}")
  return text


def kit_clone(cfg: dict, work: pathlib.Path) -> pathlib.Path:
  """The official kit at the pinned commit, checked to be unmodified."""
  kit, pin = work / "kit", cfg["pins"]["kit"]
  work.mkdir(parents=True, exist_ok=True)
  if not (kit / ".git").exists():
    quiet(["git", "clone", "--quiet", cfg["pins"]["kit_url"], kit], "cloning the kit")
  quiet(["git", "-C", kit, "checkout", "--quiet", pin], "checking out the kit's commit")
  head = quiet(["git", "-C", kit, "rev-parse", "HEAD"], "reading the kit's commit").strip()
  if head != pin or quiet(["git", "-C", kit, "status", "--porcelain"], "git status").strip():
    raise Stop("the copy of the kit is not the pinned commit: delete work/kit")
  return kit


def kit_python(kit: pathlib.Path) -> pathlib.Path:
  return kit / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare_tools(cfg: dict, kit: pathlib.Path) -> None:
  """The kit's own environment, and Harbor at the version it asks for."""
  env = clean_env(**pinned(cfg))
  quiet(["uv", "sync", "--quiet"], "installing the kit's packages", cwd=kit, env=env)
  want = cfg["pins"]["harbor"]
  with contextlib.suppress(OSError, Stop):
    if want in quiet(["harbor", "--version"], "harbor --version"):
      return
  cmd = ["uv", "tool", "install", "--quiet", "--force", f"harbor=={want}", "--with", "websockets"]
  quiet(cmd, "installing Harbor", env=env)


def litellm_command(cfg: dict, config: pathlib.Path, port: int) -> list[str]:
  """The kit's own command (kit/model_proxy/start.sh) with our config file."""
  package = f"litellm[proxy,google]=={cfg['pins']['litellm']}"
  cmd = ["uv", "run", "--no-project", "--python", "3.11", "--with", package]
  return [*cmd, "litellm", "--config", str(config), "--host", "0.0.0.0", "--port", str(port)]


def proxy_config(up: dict, judge: dict) -> dict:
  """LiteLLM's configuration: the entry's model, the judge and its fallback."""

  def route(name: str, side: dict, model: str) -> dict:
    price, body = side["price"], side.get("extra_body")
    params = {"model": model, "api_key": f"os.environ/{side['key']}"}
    if not model.startswith(CLAUDE):  # for Claude, proxy_hooks.py sees to it
      # LiteLLM 1.90 knows none of these models on OpenRouter, and would
      # drop the reasoning level without a word.
      params["allowed_openai_params"] = ["reasoning_effort"]
    if side.get("api_base"):
      params["api_base"] = side["api_base"]
    if model.startswith("openrouter/"):
      # OpenRouter reports the real cost, and refuses a host dearer than this.
      most = {"prompt": price["input"], "completion": price["output"]}
      body = {**body, "provider": {**body["provider"], "max_price": most}}
    if body:
      params["extra_body"] = body
    info = {"supports_xhigh_reasoning_effort": True}
    return {"model_name": name, "litellm_params": params, "model_info": info}

  models = [route(served(up), up, up["model"]), route(f"judge/{judge['serves']}", judge, judge["model"])]
  if judge.get("fallback"):
    models.append(route("claude-opus-5", judge, judge["fallback"]))  # judge_fallback.py's name
  return {
      "model_list": models,
      "litellm_settings": {
          "callbacks": ["effort_default.instance", "judge_fallback.instance", "proxy_hooks.instance"],
          "drop_params": True,
          "num_retries": 3,
          "request_timeout": 1800,
      },
      # A call that timed out may have cost money, so it is not repeated unbooked.
      "router_settings": {"retry_policy": {"TimeoutErrorRetries": 0}},
      "general_settings": {"master_key": "os.environ/MODEL_PROXY_KEY"},
  }


@contextlib.contextmanager
def proxy(cfg: dict, up: dict, kit: pathlib.Path, box: pathlib.Path, port: int, cap: float, keep: float):
  """Serves the models the kit asks for from our upstreams; yields the kit's settings.

  Entry and judge together may spend `cap` US$, the entry all but `keep` of it.
  """
  judge, folder = judge_of(cfg, up), box / "proxy"
  folder.mkdir()
  for name in ("effort_default.py", "judge_fallback.py"):
    shutil.copyfile(kit / "kit" / "model_proxy" / name, folder / name)
  shutil.copyfile(HERE / "proxy_hooks.py", folder / "proxy_hooks.py")
  config = folder / "config.yaml"
  config.write_text(json.dumps(proxy_config(up, judge), indent=1), encoding="utf-8")

  def rule(side: dict, serves: str, *routes: str) -> dict:
    return {"serves": serves, "routes": routes, "model": side["model"], "price": dict(side["price"]),
            "price_long": side.get("price_long"), "largest_call": side.get("largest_call"),
            "efforts": side.get("efforts"), "priced": not side["model"].startswith("openrouter/")}

  fallback = ["claude-opus-5"] if judge.get("fallback") else []
  rules = {"cap_usd": cap, "keep_usd": keep, "entry": rule(up, served(up), served(up)),
           "judge": rule(judge, judge["serves"], f"judge/{judge['serves']}", *fallback)}
  # A request the judge refuses is read a second time, by the fallback.
  rules["judge"]["price"]["input"] *= 1 + len(fallback)
  key = "sk-" + secrets.token_hex(24)
  env = clean_env(
      up["key"], judge["key"], **pinned(cfg), MODEL_PROXY_KEY=key,
      PLE_RULES=json.dumps(rules), PLE_CALLS=str(box / "calls.jsonl"),
      LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS="True",  # no lists from the internet
      PYTHONUTF8="1",
  )
  (box / "calls.jsonl").touch()
  url = f"http://localhost:{port}"
  if answers(url):
    raise Stop(f"port {port} is already in use; give this run another --port")
  with (box / "proxy.log").open("wb") as log:
    server = subprocess.Popen(
        litellm_command(cfg, config, port), cwd=folder, env=env, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
      end = time.time() + 900  # the first start installs LiteLLM
      while not answers(url):
        if server.poll() is not None or time.time() > end:
          raise Stop("the model proxy did not start; see proxy.log")
        time.sleep(1)
      try:
        yield {"MODEL_PROXY_URL": url, "MODEL_PROXY_KEY": key, "JUDGE_MODEL": judge["serves"]}
      finally:
        time.sleep(LAST_COSTS)
    finally:
      end_process(server)


def answers(url: str) -> bool:
  try:
    with urllib.request.urlopen(f"{url}/health/liveliness", timeout=5) as reply:
      return reply.status == 200
  except urllib.error.HTTPError:
    return True
  except OSError:
    return False


def end_process(process: subprocess.Popen) -> None:
  """Ends a process and everything it started."""
  if os.name == "nt":
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    process.wait(30)
    return
  for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
    with contextlib.suppress(ProcessLookupError):
      os.killpg(process.pid, sig)
    with contextlib.suppress(subprocess.TimeoutExpired):
      process.wait(wait)
      return


def free_memory() -> float:
  """What a new program could take without swapping, in GB of 2**30."""
  text = pathlib.Path("/proc/meminfo").read_text(encoding="ascii")
  return int(re.search(r"MemAvailable:\s+(\d+)", text)[1]) / 2**20


def fetched(item: dict, folder: pathlib.Path) -> pathlib.Path:
  """A file the config pins: downloaded unless it is there, and checked each time."""
  path = folder / item["url"].rsplit("/", 1)[1]
  if not path.exists():
    part = folder / f"{path.name}.part"
    # Jobs that start together can meet a host's rate limit.
    patience = ["--retry", 5, "--retry-delay", 45, "--retry-all-errors", "--speed-limit", 5_000_000, "--speed-time", 60]
    quiet(["curl", "--fail", "--silent", "--location", *patience, "--output", part, item["url"]],
          f"downloading {path.name}")
    part.replace(path)
  with path.open("rb") as f:
    found = hashlib.file_digest(f, "sha256").hexdigest()
  if found != item["sha256"]:
    path.unlink()
    raise Stop(f"{path.name} is not the file that the config names")
  return path


def server_command(program: pathlib.Path, model: pathlib.Path, up: dict) -> list[str]:
  port = up["api_base"].rsplit(":", 1)[1].removesuffix("/v1")
  return [str(program), "--model", str(model), "--alias", served(up), "--host", "127.0.0.1", "--port", port,
          *up["server"]["args"].split()]


@contextlib.contextmanager
def model_server(up: dict, a: argparse.Namespace, box: pathlib.Path, summary: dict):
  """Runs the model of a profile with a `server` on this machine, for one run.

  No container can reach it: the entry goes through the proxy, as always. Yields
  what `evaluate` calls now and then: it stops the run if the model has ended.
  """
  own, folder = up.get("server"), a.work / "models"
  if not own or a.mode == "judge":
    yield lambda: None
    return
  say("  fetching and loading the model")
  folder.mkdir(parents=True, exist_ok=True)
  model, packed = fetched(own["model"], folder), fetched(own["program"], folder)
  remove(folder / "program")
  with tarfile.open(packed) as tar:
    tar.extractall(folder / "program", filter="data")
  program = next(iter((folder / "program").rglob("llama-server")), None)
  if not program:
    raise Stop(f"{packed.name} holds no llama-server")
  before, end = free_memory(), time.time() + 900
  with (box / "model.log").open("wb") as log:
    server = subprocess.Popen(
        server_command(program, model, up), cwd=program.parent, stdin=subprocess.DEVNULL,
        env=clean_env(up["key"], LD_LIBRARY_PATH=str(program.parent)),  # it reads its key from there
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
  try:
    status = 0
    while status != 200:  # 503 while it loads
      time.sleep(1)
      if server.poll() is not None or time.time() > end:
        raise Stop("the model server did not start; see model.log")
      with contextlib.suppress(Stop):
        status = http_status(up["api_base"].removesuffix("/v1") + "/health", {})[0]
    left = free_memory()
    memory = summary["memory_gb"] = {"model": round(before - left, 1), "least_free": round(left, 1)}
    say(f"  the model takes {before - left:.1f} GB of memory and leaves {left:.1f} GB")
    if left < own["leave_gb"]:
      raise Stop(f"the model does not fit beside a task: it leaves {left:.1f} GB, and {own['leave_gb']} are needed")

    def watch() -> None:
      memory["least_free"] = min(memory["least_free"], round(free_memory(), 1))
      if server.poll() is not None:
        raise Stop("the model server ended during the run; see model.log")

    yield watch
  finally:
    end_process(server)


def evaluate(kit: pathlib.Path, arguments: list, env: dict, box: pathlib.Path,
             end: float | None, watch=lambda: None) -> tuple[int, bool]:
  """Runs a command of the kit; returns its exit code and whether time ran out.

  Every five seconds it calls `watch`, which can end the run with a `Stop`.
  """
  with (box / "eval.log").open("ab") as log:
    process = subprocess.Popen(
        [str(c) for c in (kit_python(kit), *arguments)], cwd=kit, env=env, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
      while True:
        try:
          return process.wait(5 if end is None else max(1, min(5, end - time.time()))), False
        except subprocess.TimeoutExpired:
          if end is not None and time.time() >= end:
            raise
          watch()
    except (subprocess.TimeoutExpired, KeyboardInterrupt, Stop) as why:
      # The kit turns this signal into a tidy stop that removes its containers.
      process.terminate()
      with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(240)
      if not isinstance(why, subprocess.TimeoutExpired):
        raise
      return process.poll() if process.poll() is not None else -1, True
    finally:
      if process.poll() is None:
        end_process(process)


# ---- checks before any money is spent ---------------------------------------


def http_status(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
  """GET with a key in `headers`, never following a redirect with it."""

  class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
      return None

  request = urllib.request.Request(url, headers=headers)
  try:
    with urllib.request.build_opener(Stay).open(request, timeout=30) as reply:
      return reply.status, reply.read(100_000)
  except urllib.error.HTTPError as exc:
    return exc.code, b""
  except OSError:
    raise Stop(f"{url.split('/')[2]} could not be reached") from None


def key_usage(up: dict, warn: bool = True) -> float | None:
  """What an OpenRouter key has spent so far; None for other upstreams."""
  if not up["model"].startswith("openrouter/"):
    return None
  base = up.get("api_base") or "https://openrouter.ai/api/v1"
  status, body = http_status(f"{base}/key", {"Authorization": f"Bearer {os.environ[up['key']]}"})
  if status != 200:
    raise Stop(f"the model key in {up['key']} was refused (HTTP {status})")
  data = json.loads(body).get("data") or {}
  if warn and data.get("limit") is None:
    say(f"warning: the key in {up['key']} has no credit limit; set one as a second barrier")
  return data.get("usage")


def check_key(side: dict) -> None:
  """Stops at a key its provider refuses. Costs nothing."""
  key_usage(side)
  if side["model"].startswith(CLAUDE):
    base, model = side.get("api_base") or "https://api.anthropic.com", side["model"].removeprefix(CLAUDE)
    headers = {"x-api-key": os.environ[side["key"]], "anthropic-version": "2023-06-01"}
    status, _ = http_status(f"{base}/v1/models/{model}", headers)
    if status != 200:
      raise Stop(f"the model key in {side['key']} was refused (HTTP {status})")


def usage_or_none(up: dict) -> float | None:
  with contextlib.suppress(Stop, ValueError):
    return key_usage(up, warn=False)


def passphrase() -> str:
  secret = os.environ.get(PASSPHRASE, "").strip()
  if len(secret) < 32:
    raise Stop(f"{PASSPHRASE} must hold at least 32 random characters (openssl rand -hex 32)")
  return secret


def preflight(cfg: dict, up: dict, tasks: list[str]) -> None:
  if sys.platform != "linux":
    raise Stop("tasks run on Linux with Docker only")
  missing = [t for t in ("git", "gpg", "uv", "docker") if not shutil.which(t)]
  if missing:
    raise Stop(f"not installed: {', '.join(missing)}")
  passphrase()
  judge = judge_of(cfg, up)
  for name in dict.fromkeys(("HF_TOKEN", up["key"], judge["key"])):
    if not os.environ.get(name):
      raise Stop(f"{name} is not set")
  for side in {side["key"]: side for side in (judge, up)}.values():
    check_key(side)
  quiet(["docker", "compose", "version"], "docker compose version")
  facts = quiet(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}} {{.DockerRootDir}}"], "docker info")
  cpus, memory, root = facts.split(maxsplit=2)
  free = docker_free(root.strip())
  say(f"machine: {cpus} CPUs, {int(memory) / 2**30:.0f} GB memory, {free:.0f} GB free for Docker")
  if int(cpus) < 4 or int(memory) < 15 * 2**30:
    say("warning: most tasks ask for 4 CPUs and up to 12 GB, plus 4 GB for the entry")
  need = cfg["disk_gb"]["apps" if set(tasks) & set(cfg["apps"]) else "plain"]
  if free < need:
    say(f"warning: these tasks may need about {need} GB")
  check_dataset(cfg["pins"]["tasks"])


def check_dataset(commit: str) -> None:
  """Raises Stop unless the token opens the dataset."""
  url = f"https://huggingface.co/datasets/{DATASET}/resolve/{commit}/release.json"
  for wait in (20, 60, 120, 0):  # jobs that start together can meet its rate limit
    status, _ = http_status(url, {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
    busy = status == 429 or status >= 500
    if not busy or not wait:
      break
    time.sleep(wait)
  if busy:
    raise Stop(f"Hugging Face is busy (HTTP {status}): try again later")
  if status >= 400:
    raise Stop(f"Hugging Face refused the dataset (HTTP {status}): accept its terms, check HF_TOKEN")


def docker_free(root: str) -> float:
  # Only root may enter this folder, but anyone may ask how full its disk is.
  return shutil.disk_usage(root).free / 1e9


def images() -> dict[str, str]:
  text = quiet(["docker", "images", "--no-trunc", "--format", "{{.ID}} {{.Repository}}"], "docker images")
  return dict(line.split(" ", 1) for line in text.splitlines() if " " in line)


def make_room(cfg: dict, before: dict[str, str], allowed: bool) -> None:
  """Between tasks on a small disk: removes the images the last task added.

  Docker cannot tell whose images they are, so only where --remove-images says
  that nothing else uses this machine.
  """
  root = quiet(["docker", "info", "--format", "{{.DockerRootDir}}"], "docker info").strip()
  free = docker_free(root)
  if free >= cfg["disk_gb"]["apps"]:
    return
  if not allowed:
    say(f"  warning: {free:.0f} GB free for Docker; --remove-images would make room after each task")
    return
  # The entry's own image is the same for every task, so it stays.
  added = [i for i, repo in images().items() if i not in before and not repo.startswith("plebench-serve")]
  if added:
    with contextlib.suppress(Stop):
      quiet(["docker", "image", "rm", "--force", *added], "removing this task's images")
  with contextlib.suppress(Stop):
    quiet(["docker", "builder", "prune", "--force"], "clearing Docker's build cache")
  say(f"  removed this task's images, {docker_free(root):.0f} GB free")


# ---- bundles ----------------------------------------------------------------


def far(path: pathlib.Path) -> str:
  """A path Windows accepts beyond 260 characters."""
  return "\\\\?\\" + str(path.resolve()) if os.name == "nt" else str(path)


def gpg(arguments: list, **kw) -> subprocess.CompletedProcess:
  done = subprocess.run(
      [*GPG, *map(str, arguments)], input=f"{passphrase()}\n".encode(),
      stdout=kw.get("stdout", subprocess.DEVNULL), stderr=subprocess.DEVNULL,
      env=clean_env(),
  )
  if done.returncode:
    raise Stop(f"gpg failed with exit code {done.returncode}; is {PASSPHRASE} the one used before?")
  return done


def pack(box: pathlib.Path, target: pathlib.Path, leave_out: tuple[str, ...]) -> int:
  """Encrypts a run's folder into `target`, checks it opens, deletes the folder.

  Returns:
    How many files could not be read (written by root inside a container).
  """
  plain, unread = box.with_name(box.name + ".tgz"), 0
  with tarfile.open(plain, "w:gz", compresslevel=6) as tar:
    for folder, dirs, files in os.walk(box):
      here = pathlib.Path(folder).relative_to(box).as_posix()
      wanted = lambda name, here=here: f"{here}/{name}".removeprefix("./") not in leave_out
      dirs[:] = filter(wanted, dirs)
      for name in filter(wanted, files):
        path = pathlib.Path(folder, name)
        if path.is_file() and not path.is_symlink():
          try:
            tar.add(far(path), arcname=path.relative_to(box).as_posix(), recursive=False)
          except OSError:
            unread += 1
  part = target.with_name(target.name + ".part")
  target.parent.mkdir(parents=True, exist_ok=True)
  try:
    # The highest iteration count, also so that gpg need not ask its agent for one.
    gpg(["--cipher-algo", "AES256", "--s2k-digest-algo", "SHA512", "--s2k-count", 65011712,
         "--compress-algo", "none", "--output", part, "--symmetric", plain])
    opened = hashlib.sha256(gpg(["--decrypt", part], stdout=subprocess.PIPE).stdout).digest()
    if opened != hashlib.sha256(plain.read_bytes()).digest():
      raise Stop("the encrypted bundle does not open to what went in; the folder was kept")
    os.replace(part, target)
  finally:
    plain.unlink(missing_ok=True)
    part.unlink(missing_ok=True)
  remove(box)
  return unread


def unpack(bundle: pathlib.Path, dest: pathlib.Path) -> None:
  remove(dest)
  dest.mkdir(parents=True)
  plain = dest.with_name(dest.name + ".tgz")
  try:
    gpg(["--output", plain, "--decrypt", bundle])
    with tarfile.open(plain) as tar:
      tar.extractall(far(dest), filter="data")
  finally:
    plain.unlink(missing_ok=True)


def remove(folder: pathlib.Path) -> None:
  shutil.rmtree(far(folder), ignore_errors=True)
  if folder.exists() and shutil.which("sudo"):
    # Containers leave files that belong to root.
    subprocess.run(["sudo", "-n", "rm", "-rf", str(folder)], capture_output=True)


def own_files(box: pathlib.Path) -> None:
  """Takes over files that containers wrote as root, where sudo asks nothing."""
  if os.name != "nt" and shutil.which("sudo"):
    subprocess.run(["sudo", "-n", "chown", "-R", str(os.getuid()), str(box)], capture_output=True)


# ---- what a run gave --------------------------------------------------------


def read_json(path: pathlib.Path) -> dict:
  try:
    data = json.loads(open(far(path), encoding="utf-8").read())
  except (OSError, ValueError):
    return {}
  return data if isinstance(data, dict) else {}


def write_json(path: pathlib.Path, data: dict) -> None:
  """Writes all or nothing, so that a killed run leaves a readable file."""
  part = path.with_name(path.name + ".part")
  part.write_text(json.dumps(data, indent=1), encoding="utf-8")
  os.replace(part, path)


def hard_flags(node):
  """Every graded item's flag for its hard limits (G in docs/rules.md)."""
  if isinstance(node, dict):
    flag = next((node[k] for k in ("G", "H") if node.get(k) in (0, 1)), None)
    if flag is not None and "p" in node:
      yield bool(flag)
    else:
      for value in node.values():
        yield from hard_flags(value)
  elif isinstance(node, list):
    for value in node:
      yield from hard_flags(value)


def hard_limits(verifier: pathlib.Path) -> str:
  """`met`, `broken`, or `-` where the task has no such limits (rubric tasks)."""
  graded = [read_json(verifier / n) for n in ("grade.json", "artifacts.json")]
  flags = [f for g in graded for f in hard_flags(g)]
  if not flags and not any(graded):  # graders that only say whether the design is valid
    valid = read_json(verifier / "metrics.json").get("valid")
    flags = [valid > 0] if isinstance(valid, (int, float)) else []
  return "-" if not flags else "met" if all(flags) else "broken"


def spending(calls: pathlib.Path) -> dict:
  lines, total = [], {}
  for text in calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []:
    with contextlib.suppress(ValueError):  # a line cut short
      lines.append(json.loads(text))
  for who in ("entry", "judge"):
    mine = [x for x in lines if x["who"] == who]
    done, asked = ([x for x in mine if x["status"] == s] for s in ("ok", "asked"))
    refused = dict.fromkeys(x["status"].split(": ")[1] for x in mine if x["status"].startswith("refused"))
    total[who] = {
        "calls": len(done),
        "failed_calls": sum(x["status"].startswith("failed") for x in mine),
        "cost_usd": round(sum(x.get("cost") or 0 for x in mine), 4),
        # Calls without word of their cost, and calls the cap allowed only a shorter answer.
        "at_highest_price": sum(x.get("cost_from") == "highest price" for x in mine),
        "shortened": sum(x["limit"] < x["wanted"] for x in asked),
        "too_long": sum(x["status"] == "too long" for x in mine),
        "dropped": sum(bool(x.get("dropped")) for x in done),
        # What was asked for, and what went out where the model lacks that level.
        "efforts": dict(collections.Counter(
            x["sent"] if x["effort"] == x["sent"] else f"{x['effort'] or 'unset'} sent as {x['sent']}"
            for x in asked if x["sent"])),
        "refused": " and ".join(refused),
        **{k: sum(x.get(k) or 0 for x in done) for k in ("input", "cached", "written", "output", "reasoning")},
    }
  return total


def outcome(run: pathlib.Path, task: str) -> dict:
  results = read_json(run / "results.json")
  row = next((t for t in results.get("tasks") or [] if t.get("id") == task), {})
  trial = row.get("graded_by") or row.get("trial")
  return {
      "measured": bool(row.get("measured")),
      "score": row.get("score") if row.get("measured") else None,
      "hard_limits": hard_limits(run / trial / "verifier") if trial else "-",
      "status": row.get("status") or "no result",
      "kind": row.get("kind") or "no result",
      "agent_minutes": round((row.get("seconds") or 0) / 60, 1),
      "recorded_as": results.get("model"),  # the model by the kit's own record
  }


def checked(work: pathlib.Path) -> dict:
  """How the stages of the kit's own check ended. Never measured: it is no result."""
  stages = read_json(work / "check.json").get("stages") or []
  ended = ", ".join(f"{s['name']} {s['status']}" for s in stages)
  return {"measured": False, "stages": ended or "no stage was reached"}


# ---- commands ---------------------------------------------------------------


def bundles(a: argparse.Namespace) -> set[str]:
  """Names of the bundles that exist: here, and those listed in --have.

  A finished run has the plain name. `.ungraded-<time>` is one whose judge
  failed, and `.unfinished-<time>` one without a result.
  """
  names = {p.name.removesuffix(BUNDLE) for p in a.results.rglob(f"*{BUNDLE}")}
  return names | set(a.have.read_text(encoding="utf-8").split() if a.have else ())


def jobs(cfg: dict, a: argparse.Namespace, kit: pathlib.Path) -> list[dict]:
  """The runs asked for that are still to do, every task once first."""
  if a.mode == "check":
    name = f"check-{a.digest[:8]}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}"
    return [{"task": "kit-check", "run": 1, "name": name, "source": None, "judged": False}]
  judged, have = dev_tasks(cfg, kit), bundles(a)
  tasks, listed, config = select(cfg, list(judged), a.tasks), [], config_name(cfg, a)
  for k in [a.only_run] if a.only_run else range(1, a.runs + 1):
    for task in tasks:
      run = f"{config}__{task}__r{k}"
      ungraded = max((n for n in have if n.startswith(f"{run}.ungraded-")), default=None)
      if a.mode == "judge":
        if run not in have and ungraded:
          name, source = run, ungraded  # its grade makes the run finished
        else:
          name, source = f"{run}__j{a.tag}", run
        wanted = source in have and (a.again or name not in have)
      else:
        name, source = run, None
        wanted = a.again or not (run in have or ungraded)
      if wanted:
        listed.append({"task": task, "run": k, "name": name, "source": source, "judged": judged[task]})
  return listed


def allowance(cfg: dict, a: argparse.Namespace, job: dict) -> tuple[float, float]:
  """The most a job may spend in US$, and how much of it is the judge's alone."""
  up = cfg["profiles"][a.profile]
  keep = judge_of(cfg, up, a.mode == "judge")["keep_usd"] if job["judged"] else 0
  # A model on this machine costs nothing, so all such a run may spend is the judge's.
  return (keep if a.mode == "judge" or "server" in up else up["cap_usd"]), keep


def most_together(cfg: dict, a: argparse.Namespace, todo: list[dict]) -> float:
  """The most these jobs may spend in US$. Stops if the account does not hold it."""
  total, credit = round(sum(allowance(cfg, a, j)[0] for j in todo), 2), cfg["profiles"][a.profile].get("credit")
  if credit is not None and total > credit:
    raise Stop(f"{len(todo)} jobs may cost ${total:.2f} together, but `credit` in the config is ${credit:.2f}:"
               " choose fewer tasks or runs")
  return total


def entry_copy(entry: pathlib.Path, up: dict, switches: dict, dest: pathlib.Path) -> None:
  """Copies the entry, with the model that really runs and the switches.

  Both go into the copy's submission.yaml: the kit takes them from there, tells
  the harness its model's name and records it. Nothing changes for the model
  the entry declares without switches, so its artifacts belong to its code.
  """
  shutil.copytree(entry, dest, symlinks=True, ignore=shutil.ignore_patterns(*NOT_COPIED))
  path = dest / "submission.yaml"
  old = yaml.safe_load(path.read_text(encoding="utf-8"))
  new = {**old, "model_api": up["model_api"]}
  if up["model_api"].startswith(OWN_SERVER):
    # The kit wants a public address here; --model-base-url leads to our proxy.
    host = "api.anthropic.com" if up["model"].startswith(CLAUDE) else "openrouter.ai/api"
    host = "llm.example.org" if "server" in up else host  # a model on this machine has none
    new["model_base_url"] = f"https://{host}/v1"
  if switches:
    new["env"] = {**(old.get("env") or {}), **switches}
  if new != old:
    path.write_text(yaml.safe_dump(new, sort_keys=False), encoding="utf-8", newline="\n")


def one(cfg: dict, a: argparse.Namespace, kit: pathlib.Path, job: dict) -> bool:
  """Runs or judges one task and leaves one encrypted bundle. True if finished."""
  box, started, up = a.work / "runs" / job["name"], time.time(), cfg["profiles"][a.profile]
  late_grade = ".ungraded-" in (job["source"] or "")  # its grade completes the run itself
  judge = judge_of(cfg, up, a.mode == "judge")
  remove(box)
  box.mkdir(parents=True, mode=0o700)
  summary = {
      **job, "mode": "run" if late_grade else a.mode, "profile": a.profile, "switches": a.switches,
      "stand_in": a.stand_in,
      "model_api": up["model_api"], "model": up["model"], "judge": judge["model"],
      "judged_by": judge["serves"] if job["judged"] else None,
      "pins": cfg["pins"], "entry_digest": a.digest, "agent_limit_minutes": a.agent_minutes,
      "cap_usd": allowance(cfg, a, job)[0],
      "exit_code": None, "out_of_time": False, "note": "interrupted", "minutes": 0,
  }
  write_json(box / "summary.json", summary)  # for `rescue`, should this process be killed
  out, note, code, late, cancelled, used = box / "run", "", None, False, False, usage_or_none(up)
  try:
    if a.mode == "check":
      arguments = ["-m", "kit", "check", a.entry, "--work", box / "check"]
    elif a.mode == "judge":
      unpack(next(a.results.rglob(job["source"] + BUNDLE)), box / "first")
      if late_grade:
        summary["entry_spent"] = read_json(box / "first" / "summary.json").get("spent", {}).get("entry")
        for part in ("run", "entry"):
          os.rename(box / "first" / part, box / part)
        arguments = ["--regrade", out]
      else:
        # The kit grades an entry's artifacts/ without running the entry.
        entry = box / "first" / "entry"
        take_over(box / "first" / "run", entry)
        arguments = ["--artifacts", entry, "--tasks", job["task"], "--out", out]
    else:
      entry_copy(a.entry, up, a.switches, box / "entry")
      arguments = [box / "entry", "--tasks", job["task"], "--trials", 1, "--no-export", "--out", out]
    with (model_server(up, a, box, summary) as watch,
          proxy(cfg, {**up, "judge": judge}, kit, box, a.port, *allowance(cfg, a, job)) as client):
      if up["model_api"].startswith(OWN_SERVER):  # "A model you serve yourself", eval/README.md
        client["MODEL_API_KEY"] = client["MODEL_PROXY_KEY"]
        if a.mode == "run":
          arguments += ["--model-base-url", client["MODEL_PROXY_URL"] + "/v1"]
      if a.mode == "check":
        say("  checking")
        env = clean_env(**client)
      else:
        say(f"  {'judging' if a.mode == 'judge' else 'running'} (agent limit {a.agent_minutes} min)")
        env = clean_env("HF_TOKEN", **client)
        arguments = [HERE / "kit_launch.py", kit, a.agent_minutes * 60, cfg["pins"]["tasks"], *arguments]
      code, late = evaluate(kit, arguments, env, box, a.end, watch)
  except Stop as exc:
    note = str(exc)
  except KeyboardInterrupt:
    note, cancelled = "cancelled", True
  summary.update(
      exit_code=code, out_of_time=late, note=note, minutes=round((time.time() - started) / 60, 1),
      key_usage_usd=[used, usage_or_none(up)],
      finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  )
  a.no_credit = any("credit" in side["refused"] for side in spending(box / "calls.jsonl").values())
  done, name, unread = seal(a, box, summary)
  say(f"  {'finished' if done else 'NOT finished'}: exit code {code}, {summary['minutes']:.0f} min"
      + (", out of time" if late else "") + (f", {note}" if note else "")
      + (", the model account's credit is used up" if a.no_credit else "")
      + (f", {unread} files could not be read" if unread else ""))
  if a.mode == "check":
    say(f"  {summary['stages']}")
  if os.environ.get("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
      f.write(f"artifact={name}\n")
  if cancelled:
    raise KeyboardInterrupt
  return done


def seal(a: argparse.Namespace, box: pathlib.Path, summary: dict) -> tuple[bool, str, int]:
  """Turns a run's folder into its encrypted bundle and deletes the folder.

  Returns:
    Whether the run is finished, the bundle's name, and the unreadable files.
  """
  own_files(box)
  check = summary["mode"] == "check"
  summary.update(checked(box / "check") if check else outcome(box / "run", summary["task"]))
  summary["spent"] = spending(box / "calls.jsonl")
  if summary.get("entry_spent"):
    summary["spent"]["entry"] = summary["entry_spent"]  # what the run itself cost
  write_json(box / "summary.json", summary)
  name = summary["name"]
  if not summary["measured"] and not check:
    # The kit can grade a run again only while the judge was all that failed.
    why = "ungraded" if summary["kind"] == "grader failed" else "unfinished"
    name += f".{why}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}"
  unread = pack(box, a.results / (name + BUNDLE), NOT_PACKED)
  return summary["exit_code"] == 0 if check else summary["measured"], name, unread


def rescue(a: argparse.Namespace) -> None:
  """Encrypts and deletes what an earlier run left when it was killed."""
  for box in sorted((a.work / "runs").glob("*")):
    summary = read_json(box / "summary.json")
    if summary:
      say(f"encrypted what an interrupted run had left: {seal(a, box, summary)[1]}")
    elif box.is_dir():
      remove(box)  # nothing had run yet
    else:
      box.unlink()  # a bundle's unencrypted half; its folder comes next


@contextlib.contextmanager
def alone(work: pathlib.Path):
  """Keeps a second start of this script out of the same work folder."""
  work.mkdir(parents=True, exist_ok=True)
  with (work / "lock").open("w") as lock:
    if os.name != "nt":
      import fcntl  # pylint: disable=import-outside-toplevel

      try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except OSError:
        raise Stop(f"another run uses {work}; give this one another --port") from None
    yield


def ready(a: argparse.Namespace) -> dict:
  """Reads the settings all commands but `collect` share."""
  cfg = load_config(a.config)
  a.entry = a.entry.resolve()
  a.agent_minutes = a.agent_minutes or cfg["agent_minutes"]
  if a.profile not in cfg["profiles"]:
    raise Stop(f"config: no profile {a.profile!r}, only {', '.join(cfg['profiles'])}")
  up, declared = cfg["profiles"][a.profile], declared_model(a.entry)
  a.switches = parse_switches([up.get("switches") or "", *a.set], a.entry)  # the last word counts
  if "server" in up:  # one port above the proxy's, with a key for this start only
    up["api_base"] = f"http://127.0.0.1:{a.port + 1}/v1"
    os.environ[up["key"]] = secrets.token_hex(24)
  a.stand_in = ""
  if a.mode == "check":  # of the entry as it is: no switches, and the name it declares
    if not declared.startswith("google-cloud/"):
      raise Stop(f"the check reaches our proxy only as a google-cloud/ model, but the entry declares {declared}")
    a.switches, a.stand_in = {}, f"{up['model'].rsplit('/', 1)[1]} in place of {declared}"
    cfg["profiles"][a.profile] = {**up, "model_api": declared, "cap_usd": cfg["check_cap_usd"]}
  load_env(a.env, "HF_TOKEN", PASSPHRASE, up["key"], judge_of(cfg, up)["key"])
  if up.get("declared") and up["model_api"] != declared:
    raise Stop(f"profile {a.profile} is for {up['model_api']}, but the entry declares {declared}")
  return cfg


def cmd_run(a: argparse.Namespace) -> int:
  a.end = time.time() + 60 * a.deadline_minutes if a.deadline_minutes else None
  cfg = ready(a)
  with alone(a.work):
    kit = kit_clone(cfg, a.work)
    a.digest = code_digest(a.entry, kit)
    rescue(a)
    todo, have = jobs(cfg, a, kit), bundles(a)
    waiting = sum(".ungraded-" in n and n.split(".ungraded-")[0] not in have for n in have)
    say(f"{config_name(cfg, a)}: {len(todo)} to do"
        + (f" for at most ${most_together(cfg, a, todo):.2f}" if todo else "")
        + (f"; {waiting} earlier runs wait for `judge`" if waiting and a.mode == "run" else ""))
    if not todo:
      return 0
    if a.stand_in:
      say(f"the kit's own check with {a.stand_in}: a smoke test only, nothing of it is a result")
    preflight(cfg, cfg["profiles"][a.profile], [j["task"] for j in todo])
    prepare_tools(cfg, kit)
    good = 0
    for n, job in enumerate(todo, 1):
      say(f"[{n}/{len(todo)}] {job['task']} run {job['run']}")
      before = images() if a.remove_images else {}
      good += one(cfg, a, kit, job)
      if a.no_credit:
        break  # the other tasks could not make a single call
      if n < len(todo):
        make_room(cfg, before, a.remove_images)
  say(f"{good} of {len(todo)} finished; bundles are in {a.results}")
  return 0 if good == len(todo) else 1


def cmd_plan(a: argparse.Namespace) -> int:
  """Prints the jobs as one line of JSON for the workflow's matrix."""
  cfg = ready(a)
  kit = kit_clone(cfg, a.work)
  a.digest = code_digest(a.entry, kit)
  todo = jobs(cfg, a, kit)
  most_together(cfg, a, todo)
  print("jobs=" + json.dumps(todo))
  return 0


COLUMNS = ("config", "model", "task", "run", "score", "hard limits", "judge", "input tokens", "cached",
           "output tokens", "cost $", "judge $", "agent min", "total min", "remarks")


def table_row(s: dict) -> dict:
  spent = s.get("spent") or {}
  entry, judge = spent.get("entry") or {}, spent.get("judge") or {}
  sides = (("entry", entry), ("judge", judge))
  counted = {
      "shortened": "with less output, for the cap", "at_highest_price": "counted at the highest price",
      "too_long": "sent back as too long", "dropped": "without some of the earlier thinking",
  }
  remarks = [
      f"judged again {s['name'].rsplit('__j', 1)[1]}" if s["mode"] == "judge" else "",
      "" if s["measured"] else f"NOT MEASURED: {s['note'] or s['status']}",
      *(f"{who} stopped: {side['refused']}" for who, side in sides if side.get("refused")),
      "out of time" if s["out_of_time"] else "",
      f"at least {s['memory_gb']['least_free']} GB of memory free" if s.get("memory_gb") else "",
      *(f"{who}'s effort {e}" for who, side in sides for e in side.get("efforts", ()) if " sent as " in e),
      *(f"{who}: {side[key]} calls {what}" for who, side in sides for key, what in counted.items() if side.get(key)),
  ]
  values = (
      s["name"].split("__")[0], s["recorded_as"] or s["model_api"], s["task"], s["run"], s["score"], s["hard_limits"],
      s.get("judged_by") or "-", entry.get("input"), entry.get("cached"), entry.get("output"), entry.get("cost_usd"), judge.get("cost_usd"),
      s["agent_minutes"], s["minutes"], "; ".join(r for r in remarks if r),
  )
  return dict(zip(COLUMNS, values))


def cmd_collect(a: argparse.Namespace) -> int:
  """Decrypts every bundle and writes one table. For your own machine only."""
  if os.environ.get("GITHUB_ACTIONS"):
    raise Stop("collect shows results, and this log is not private")
  load_env(a.env, PASSPHRASE)
  rows, runs, checks, cost = [], {}, [], 0.0
  for bundle in sorted(a.results.rglob(f"*{BUNDLE}")):
    folder = a.out / bundle.name.removesuffix(BUNDLE)
    if not (folder / "summary.json").exists():
      unpack(bundle, folder)
    summary = read_json(folder / "summary.json")
    cost += sum(side.get("cost_usd") or 0 for side in (summary.get("spent") or {}).values())
    if summary["mode"] == "check":
      checks.append(f"{folder.name}: {summary['stages']} (exit code {summary['exit_code']}). The kit's own"
                    f" check with {summary['stand_in']}: a smoke test, not a result.")
      continue
    rows.append(table_row(summary))
    if summary["measured"] and summary["mode"] == "run":
      runs[folder.name] = summary
  if not rows and not checks:
    raise Stop(f"no bundle in {a.results}")
  a.out.mkdir(parents=True, exist_ok=True)
  with (a.out / "table.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
  text = "\n".join([
      "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS),
      *("| " + " | ".join("" if v is None else str(v) for v in r.values()) + " |" for r in rows),
      "", *means(runs.values()), *checks,
      f"All {len(rows) + len(checks)} bundles together cost ${cost:.2f}.", "",
  ])
  (a.out / "table.md").write_text(text, encoding="utf-8")
  print(text)
  if a.into:
    import_artifacts(a, runs)
  return 0


def means(runs) -> list[str]:
  """One line per configuration: the mean over tasks of each task's mean."""
  lines, by_config = [], {}
  for s in runs:
    by_config.setdefault(s["name"].split("__")[0], {}).setdefault(s["task"], []).append(s)
  for config, tasks in sorted(by_config.items()):
    mean = sum(sum(s["score"] for s in t) / len(t) for t in tasks.values()) / len(tasks)
    cost = sum(x["cost_usd"] for t in tasks.values() for s in t for x in s["spent"].values())
    some = next(iter(tasks.values()))[0]
    switches = " ".join(f"{k}={v}" for k, v in some["switches"].items()) or "no switches"
    judges = sorted({s["judged_by"] for t in tasks.values() for s in t if s.get("judged_by")})
    model = some["recorded_as"] + (f", judged by {' and '.join(judges)}" if judges else "")
    lines.append(f"{config}: mean {mean:.3f} over {len(tasks)} of 29 tasks, ${cost:.2f} in all"
                 f" ({model}, {switches})")
  return lines


def import_artifacts(a: argparse.Namespace, runs: dict[str, dict]) -> None:
  """Fills an entry's artifacts/ with one run per task, all of one configuration."""
  chosen = [n for n, s in runs.items() if s["run"] == (a.only_run or 1)]
  if a.only_config:
    chosen = [n for n in chosen if n.startswith(a.only_config + "__")]
  configs = sorted({n.split("__")[0] for n in chosen})
  if len(configs) != 1:
    raise Stop(f"artifacts must come from one configuration; add --only-config, one of {configs}")
  declared, used = declared_model(a.into), {runs[n]["recorded_as"] for n in chosen}
  if used != {declared}:
    print(f"\nWARNING: these artifacts were made with {', '.join(sorted(used))}, but the entry declares"
          f" {declared}. They do not show what the entry does, so do not submit them for it.\n")
  for name in chosen:
    take_over(a.out / name / "run", a.into)
  print(f"{len(chosen)} of 29 tasks are now in {a.into / 'artifacts'}. Check them with the kit:"
        f" uv run python -m kit artifacts {a.into}")


def take_over(run: pathlib.Path, entry: pathlib.Path) -> None:
  """Merges a run's artifacts/ into an entry's, as docs/artifacts.md describes.

  The kit's own command for it (`kit artifacts ENTRY --from RUN`) needs Linux.
  """
  src, dest = run / "artifacts", entry / "artifacts"
  new, old = read_json(src / "manifest.json"), read_json(dest / "manifest.json")
  if not new.get("tasks"):
    raise Stop(f"{run} holds no artifacts")

  def made_by(manifest: dict) -> list:
    made = manifest["harness"]
    return [only_code(made.get("files") or {}) or made.get("tree"), made.get("model_api"), manifest["dev_set"]]

  if old and made_by(old) != made_by(new):
    raise Stop(f"{dest} was made by other code or another model; delete it first")
  for task in new["tasks"]:
    remove(dest / task)
  shutil.copytree(far(src), far(dest), dirs_exist_ok=True)
  merged = {**new, "tasks": {**old.get("tasks", {}), **new["tasks"]}}
  (dest / "manifest.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  commands = parser.add_subparsers(dest="command", required=True)
  for name in ("run", "judge", "check", "plan", "collect"):
    p = commands.add_parser(name)
    p.set_defaults(func={"plan": cmd_plan, "collect": cmd_collect}.get(name, cmd_run),
                   mode=name if name in ("judge", "check") else "run")
    p.add_argument("--config", type=pathlib.Path, default=HERE / "config.yaml")
    p.add_argument("--results", type=pathlib.Path, default=HERE / "results", help="encrypted bundles")
    p.add_argument("--work", type=pathlib.Path, default=HERE / "work", help="the kit and runs under way")
    p.add_argument("--only-run", type=int, help="this run number only")
    p.add_argument("--env", type=pathlib.Path, help="file of NAME=value lines with the secrets")
    if name == "collect":
      p.add_argument("--out", type=pathlib.Path, default=HERE / "collected")
      p.add_argument("--into", type=pathlib.Path, help="entry whose artifacts/ to fill")
      p.add_argument("--only-config", help="with --into: the configuration to take")
      continue
    p.add_argument("--entry", type=pathlib.Path, default=HERE.parent / "harness")
    p.add_argument("--tasks", default="first", help="first, plain, apps, all, ids or patterns, by commas")
    p.add_argument("--profile", default="haiku", help="a profile of the config file")
    p.add_argument("--runs", type=int, default=1, help="runs per task")
    p.add_argument("--set", action="append", default=[], metavar="HARNESS_X=V",
                   help="switches of the entry; REASONING_EFFORT, COMPACT_AT_TOKENS and MAX_OUTPUT_TOKENS too")
    p.add_argument("--agent-minutes", type=int, help="time limit of the agent")
    p.add_argument("--deadline-minutes", type=float, help="stop, and still save, after this long")
    p.add_argument("--again", action="store_true", help="also repeat finished runs")
    p.add_argument("--tag", default="1", help="judge: name of this judging")
    p.add_argument("--port", type=int, default=PORT, help="the model proxy's port; two runs at once need two")
    p.add_argument("--remove-images", action="store_true",
                   help="low on disk: remove the images each task added and Docker's build cache")
    p.add_argument("--have", type=pathlib.Path, help="file naming runs finished elsewhere")
    if name == "plan":
      p.add_argument("--mode", choices=("run", "judge", "check"), default="run")
  a = parser.parse_args(argv)
  for key in ("results", "work"):
    setattr(a, key, getattr(a, key).resolve())
  if a.command != "collect":
    a.work /= str(a.port)  # so runs at the same time share nothing but the results
  try:
    return a.func(a)
  except Stop as exc:
    print(f"stopped: {exc}", file=sys.stderr, flush=True)
    return 2
  except KeyboardInterrupt:
    print("cancelled", file=sys.stderr, flush=True)
    return 130
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if not os.environ.get("GITHUB_ACTIONS"):
      raise
    # A traceback can quote what was being read, so a public log gets the place.
    line = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__][-1]
    print(f"stopped by {type(exc).__name__} at run.py:{line}", file=sys.stderr, flush=True)
    return 3


if __name__ == "__main__":
  for stop_signal in ("SIGTERM", "SIGHUP"):  # as Ctrl-C: end tidily and encrypt
    if hasattr(signal, stop_signal):
      signal.signal(getattr(signal, stop_signal), signal.default_int_handler)
  sys.exit(main())
