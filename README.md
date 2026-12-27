# Runner for the 29 practice tasks

Runs our entry with the official kit and its `eval/run.py` at commit `40357c9`,
on the dataset at `a10b6d1`, one task at a time. Every result is saved as one
encrypted file. The same script runs on any Linux machine with Docker and in a
GitHub Actions workflow with one job per task.

**State on 27 December 2026.** Runs on GitHub work, also for the app tasks with their
images of 17 GB. The route in use is the profile `haiku`: Claude Haiku 5.5 from
Anthropic itself, on prepaid credit, for the entry and for the judge. As it is
configured, a run costs at most 12.5 cents and takes about 10 minutes, and 20 more
for an app task. The profile `small` is a free model on the job's own machine. The
other profiles are paid models on OpenRouter and have not run.

| File | What it does |
|---|---|
| `config.yaml` | models, prices, caps, pinned versions |
| `run.py` | `run`, `judge`, `collect` (and `plan`, for the workflow) |
| `kit_launch.py` | starts the kit with our time limit and dataset commit |
| `proxy_hooks.py` | the model proxy's spending cap, reasoning levels and cost log |
| `setup_github.py` | stores the secrets on GitHub; you run it once |
| `.github/workflows/practice.yml` | the workflow; this folder is the repository's root |
| `test_runner.py` | tests that need no Docker, key or model |

## 1. Set up

Both ways need a file `../local.env`, which must never be committed:

```
HF_TOKEN=...            from the account that accepted the dataset's terms, read access
ANTHROPIC_API_KEY=...   prepaid credit, without automatic top-up
RESULTS_PASSPHRASE=...  openssl rand -hex 32; without it no result opens, so keep a copy
```

The other profiles need `OPENROUTER_API_KEY` in place of `ANTHROPIC_API_KEY`: a
key with a credit limit, the only guard over all runs together.

**GitHub**

1. Create a **public** repository with the contents of this folder at its root.
   Private repositories get 2 CPUs and 8 GB, which is too small. Keep the entry in
   its own repository; that one can be private.
2. Run the setup script. It needs `gh`, signed in. It makes the passphrase if the
   file has none, gives the workflow a key that can only read the entry, and prints
   names, never a value:

   ```
   uv run setup_github.py OWNER/RUNNER OWNER/ENTRY --env ../local.env
   ```

   It sets the secrets `HF_TOKEN`, `ANTHROPIC_API_KEY`, `RESULTS_PASSPHRASE` and
   `ENTRY_KEY`, and the variable `ENTRY_REPO`. For another `--profile` it takes
   that one's key.
3. Actions > practice run > Run workflow, or the command below. The defaults are
   the profile `haiku`, the three tasks of `first` and `HARNESS_TRACE=1`.

   ```
   gh workflow run practice.yml --repo OWNER/RUNNER -f agent_minutes=150
   ```

**Own machine** (Ubuntu 24.04, 8 CPUs, 32 GB, 150 GB of disk)

1. Install Docker with the compose plugin, `git`, `gpg` and `uv`; add your user to
   the `docker` group. The script installs Harbor and LiteLLM itself.
2. Keep port 4000 closed to the internet. The model proxy listens on it so that
   containers can reach it, behind a random key.
3. Use the commands below inside `tmux`.

## 2. Use

```
uv run run.py run   --env ../local.env --entry ../harness --tasks first --set HARNESS_TRACE=1
uv run run.py run   --env ../local.env --entry ../harness --tasks "roof-*,les-mesh-resolution" --runs 2
uv run run.py judge --env ../local.env --entry ../harness --tasks first --set HARNESS_TRACE=1 --tag 2
uv run run.py check --env ../local.env --entry ../harness
```

- `--tasks`: `first` (three to start with: plain checks, one graded by the judge,
  one design), `plain` (17), `apps` (12), `all`, ids or patterns.
- `--profile`: `haiku` (the default), `small` (free, see below), `deepseek`, `flash`, `hydrogen`, `final` (the
  model the entry declares), `hydrogen-flex`, `final-flex`.
- `--set`: switches of the entry, `HARNESS_...`, `REASONING_EFFORT`,
  `COMPACT_AT_TOKENS` or `MAX_OUTPUT_TOKENS`. They come on top of the profile's own
  `switches`; the last word counts.
- `--env`: takes from the file only the names it needs and the environment lacks.
- The entry must be the top folder of a git repository. Finished runs are skipped.
  A run is the same if the entry's code, the switches, the model, the agent's time
  limit and the pinned versions are the same; the eight letters in its name stand
  for them. A change of README, LICENSE or CHANGELOG is no change of code, as in
  the kit. `--again` repeats a run anyway.
- `judge` grades finished runs again without running the entry; a new `--tag`
  adds another opinion. If the judge failed during a run, `judge` completes that
  run. Give it the same settings as the run.
- `check` (in the workflow `-f mode=check`) runs the kit's own `kit check` on the
  entry as it is. We cannot reach the model that the entry declares, so the
  profile's model answers under its name, for at most `check_cap_usd`. It is a smoke
  test of the code: it makes no artifacts, has no row in the table, and the log, the
  summary and `collect` say so. The log shows how each stage ended; the details are
  in the bundle, `check-...`.
- Two runs at once need another `--port`, different tasks, 12 CPUs and about 33 GB.
- `--remove-images`: when less than 45 GB is free, removes the images each task
  added and Docker's whole build cache. Use it only where Docker serves nothing
  else. Without it the script only warns.

Results, on your own computer (on Windows from Git Bash, which has `gpg`):

```
gh run download --repo OWNER/RUNNER --pattern "haiku-*" --dir results
uv run run.py collect --env ../local.env
uv run run.py collect --env ../local.env --into ../harness --only-config haiku-1a2b3c4d
```

`collect` writes `collected/table.md` and `table.csv`: model, score, hard limits met
or broken, who judged, tokens, cost, minutes, and remarks. `--into` fills the entry's
`artifacts/` and warns if another model than the declared one made them; then check
them with the kit's own `kit artifacts`. Hard limits show `-` for tasks that have
none (the 14 graded by rubric).

### The free profile `small`

```
gh workflow run practice.yml --repo OWNER/RUNNER -f profile=small -f tasks=first
```

llama.cpp runs the open model LFM2.5-8B-A1B on the job's own machine. The script
fetches both at pinned versions, checks their hashes and starts the server at an
address that no container can reach. The entry goes through our proxy as always, at
price 0. Only the judge, Claude Haiku 5.5, can cost money, at most its `keep_usd`
a run. It needs the same secrets as `haiku`.

- If less than `leave_gb` of memory is free once the model is loaded, the run does not
  begin, and the log and the summary say so. If the model's server ends during a run,
  the run is stopped and does not count. The table shows the least that was free.
- Its runs do not wait for those of the other profiles.
- It is a weak model, and slow on four CPUs: six calls took 14 minutes. It often writes
  a tool call as text, which runs nothing. Its scores say little about the entry with
  a strong model, but it shows what the entry does when a model gets things wrong.

## 3. What is not exactly the official run

- The kit's files are untouched, but two values are set when it starts: the
  agent's time limit (only if you ask for less than 360 minutes) and the dataset's
  commit. The kit has no option for either.
- The kit runs a copy of the entry. Its `submission.yaml` names the model that
  really runs, so the kit's records are true, and holds the switches. With the
  declared model and no switches the copy is unchanged.
- A reasoning level the model does not know goes out as the nearest one, the lower
  of two. The table says so.
- The models come from Anthropic or through OpenRouter, not from the competition's
  own gateway.
- In the profile `haiku` the judge is Claude Haiku 5.5 as well, not the kit's own
  Claude Opus 5.5. Its scores compare our runs with each other, not with others'.
- Claude may leave out earlier thinking once the entry has shortened the
  conversation. The table says in how many calls.
- Near the spending cap, calls go out with a lower output limit. The table says so.
- When a saved run is graded again in the profile `haiku`, the judge gets very long
  texts cut to a size with the normal price. The grader's result says what was cut.

## 4. Money

- `cap_usd` is the most one task run may cost, harness and judge together. Before a
  call goes out, the proxy books it at the highest price it can have, and does not
  send it if that would pass the cap. Afterwards the real cost takes the booking's
  place. A call without word of its cost, such as one cut off halfway, keeps
  counting at its highest price.
- `keep_usd` of it is kept for the judge where the task has one, so a harness that
  used up its part can still be graded.
- The input is estimated at one token for every two characters, which is high. For
  Claude it is one for every three, because a prompt over 100,000 tokens costs five
  times as much, and the cap and the cost log count that.
- `largest_call`: a longer prompt of the entry goes back to it as too long, so that
  it shortens the conversation. That costs nothing.
- `credit`: the runs of one start may not cost more than this together, each at its
  cap. It knows nothing of earlier starts, so lower it by what they have cost.
- Once Anthropic says that the credit is used up, nothing more is sent, the run is
  saved as it is, and the script starts no further task.
- OpenRouter refuses a host dearer than `price`. If prices rise, calls fail and cost
  nothing until the config is corrected.
- Before it starts, the script prints the most the chosen runs may cost.

## 5. Privacy

- The log shows task ids, phases, exit codes and minutes. All other output goes
  into the encrypted file (gpg, AES-256): also the session log, which with
  `HARNESS_TRACE=1` holds task content. That is so for runs that fail, run out of
  time or are cancelled. If the script itself is killed, its folder stays on that
  machine and is encrypted at the next start. GitHub uploads encrypted files only
  and deletes the machine.
- `collect` refuses to run on GitHub.
- Anthropic does not train on what comes through its API without permission.
- Every request says `data_collection: deny`, and the script refuses an OpenRouter
  model without it. No host used here trains on prompts. The DeepSeek hosts and the
  judge's keep nothing. Google Vertex may keep prompts that its safety filter flags
  for up to 90 days; an account set to refuse even that cannot use the Gemini
  profiles. The `flex` profiles use Google AI Studio, which keeps prompts for 55 days.
- Encrypted files in a public repository can be downloaded by anyone signed in to
  GitHub, so the passphrase is the only protection. Under 32 characters is refused.

## 6. Known limits, and what only a real run can prove

- **Disk on GitHub.** The app tasks need images of about 17 GB each, and GitHub
  promises 14 GB. The workflow deletes unused toolsets and moves Docker to the
  second disk if there is one, then prints what is free. The machines we got had
  more than 110 GB left, so every image fitted.
- **Time on GitHub.** Six hours per job. The agent gets 250 minutes; 335 minutes in,
  the script stops the kit and still saves what exists. Such a run has no score.
- **Memory on GitHub.** 16 GB, while the largest tasks may use 12 GB plus 4.25 GB, and
  the model of the profile `small` needs more. The first app task lost its machine
  after half an hour. Since then the workflow adds 16 GB of swap and prints the free
  memory every minute, and it has not happened again.
- **Not seen in a real run yet:** stopping a run at its time limit, and the providers
  behind OpenRouter. In the tests a strict stand-in takes Anthropic's place: it refuses
  what the documentation says is refused.

## 7. Tests

```
../.venv/Scripts/python.exe -m pytest test_runner.py
```

They use the real LiteLLM (fetched by `uv`, or named by `LITELLM_EXE`), gpg, git
and parts of the kit itself, with a stand-in for the model provider and, for whole
runs, for the kit. They take about seven minutes on a laptop; `-k` picks a part.
