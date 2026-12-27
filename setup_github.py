# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml==6.0.5"]
# ///
"""Stores what the practice runs need on GitHub. Run it yourself, once.

  uv run setup_github.py OWNER/RUNNER OWNER/ENTRY --env ../local.env

It needs `gh`, signed in, and a file with two lines of yours:

  HF_TOKEN=...
  ANTHROPIC_API_KEY=...    or what else the --profile names as its key

It prints names, never a value, and says which line is missing. In the runner's
repository it sets
- the secrets HF_TOKEN and the profile's key, from the file;
- the secret RESULTS_PASSPHRASE, which it makes up and adds to the file, because
  nothing else opens the encrypted results;
- the secret ENTRY_KEY, a new key that can only read the entry's repository;
- the variable ENTRY_REPO, the name of that repository.
Running it again replaces the values. It adds no second key unless --new-key is given.
"""

import argparse
import json
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import tempfile

import run

KEY_TITLE = "practice runner (read only)"


def gh(*words: str, stdin: str | None = None) -> str:
  """Runs the GitHub command line. A failure never shows what was sent."""
  # As bytes: Windows would turn the line ends of a key into its own, and ssh
  # could no longer read it.
  done = subprocess.run([shutil.which("gh") or "gh", *words], input=stdin and stdin.encode(), capture_output=True)
  if done.returncode:
    raise SystemExit(f"stopped: `gh {' '.join(words[:3])}` failed: {done.stderr.decode('utf-8', 'replace').strip()[:300]}")
  return done.stdout.decode("utf-8")


def read_env(path: pathlib.Path) -> dict[str, str]:
  try:
    text = path.read_text(encoding="utf-8-sig")
  except OSError:
    raise SystemExit(f"stopped: {path} cannot be read") from None
  found = {}
  for line in text.splitlines():
    match = re.fullmatch(r"\s*(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*", line)
    if match and (value := match[2].strip("'\"")):
      found[match[1]] = value
  return found


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("runner", help="the public repository with the workflow, as OWNER/NAME")
  parser.add_argument("entry", help="the repository of the entry, as OWNER/NAME")
  parser.add_argument("--env", type=pathlib.Path, required=True, help="the file with your two keys")
  parser.add_argument("--profile", default="haiku", help="the profile of config.yaml whose keys to store")
  parser.add_argument("--new-key", action="store_true", help="replace the key that reads the entry")
  a = parser.parse_args()

  cfg = run.load_config(run.HERE / "config.yaml")
  if a.profile not in cfg["profiles"]:
    raise SystemExit(f"stopped: no profile {a.profile!r}, only {', '.join(cfg['profiles'])}")
  up = cfg["profiles"][a.profile]
  # A model on the job's own machine has a key that run.py makes.
  yours = list(dict.fromkeys(["HF_TOKEN", *([] if "server" in up else [up["key"]]), run.judge_of(cfg, up)["key"]]))
  values = read_env(a.env)
  if missing := [name for name in yours if name not in values]:
    raise SystemExit(f"stopped: add a line {'=... and '.join(missing)}=... to {a.env}")
  for repo in (a.runner, a.entry):
    gh("repo", "view", repo, "--json", "name")  # stops here if one does not exist yet

  if "RESULTS_PASSPHRASE" not in values:
    values["RESULTS_PASSPHRASE"] = secrets.token_hex(32)
    text = a.env.read_text(encoding="utf-8-sig")
    with a.env.open("a", encoding="utf-8", newline="\n") as f:
      f.write(f"{'' if text.endswith(chr(10)) else chr(10)}RESULTS_PASSPHRASE={values['RESULTS_PASSPHRASE']}\n")
    print(f"made a passphrase and added it to {a.env}: keep that file, nothing else opens the results")
  for name in (*yours, "RESULTS_PASSPHRASE"):
    gh("secret", "set", name, "--repo", a.runner, stdin=values[name])
    print(f"set the secret {name}")

  # Without any key, gh prints nothing at all.
  old = [k["id"] for k in json.loads(gh("repo", "deploy-key", "list", "--repo", a.entry, "--json", "id,title") or "[]") if k["title"] == KEY_TITLE]
  have = {s["name"] for s in json.loads(gh("secret", "list", "--repo", a.runner, "--json", "name"))}
  if a.new_key or not old or "ENTRY_KEY" not in have:
    with tempfile.TemporaryDirectory() as folder:
      key = pathlib.Path(folder) / "key"
      made = subprocess.run([shutil.which("ssh-keygen") or "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", KEY_TITLE, "-f", str(key)],
                            capture_output=True, text=True)
      if made.returncode:
        raise SystemExit("stopped: ssh-keygen could not make a key")
      gh("repo", "deploy-key", "add", str(key) + ".pub", "--repo", a.entry, "--title", KEY_TITLE)  # read only unless asked
      gh("secret", "set", "ENTRY_KEY", "--repo", a.runner, stdin=key.read_text(encoding="utf-8"))
    for number in old:
      gh("repo", "deploy-key", "delete", str(number), "--repo", a.entry)
    print(f"set the secret ENTRY_KEY, a new key that can only read {a.entry}")
  gh("variable", "set", "ENTRY_REPO", "--repo", a.runner, "--body", a.entry)
  print(f"set the variable ENTRY_REPO to {a.entry}\ndone")


if __name__ == "__main__":
  sys.exit(main())
