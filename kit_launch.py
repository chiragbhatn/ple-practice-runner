"""Starts the kit's eval/run.py, its files unchanged, with two values set.

    <kit>/.venv/bin/python kit_launch.py KIT AGENT_SECONDS TASKS_COMMIT [eval/run.py arguments]

The kit has no option for either: it always takes the dataset's latest commit,
and it always gives the agent six hours, which is a whole GitHub job. At six
hours, and while the pinned commit is the latest, a run is the official one.
"""

import importlib.util
import pathlib
import sys


def load(kit: pathlib.Path, seconds: int, commit: str):
  """Returns the kit's eval/run.py as a module, with both values set."""
  spec = importlib.util.spec_from_file_location(
      "ple_eval_run", kit / "eval" / "run.py"
  )
  run = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = run  # its dataclasses look their module up
  spec.loader.exec_module(run)
  run.spec.AGENT_TIMEOUT_SEC = seconds
  run.latest_revision = lambda repo, token: commit
  return run


if __name__ == "__main__":
  sys.exit(
      load(pathlib.Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
      .main(sys.argv[4:])
  )
