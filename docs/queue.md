# Queue

Planned work that has been approved to queue but not yet carried out. Newest item last, one section per
item. When an item is done, its requirement changes go into [requirements.md](requirements.md) and the
section is removed here.

## 1. Find out why GLM times out when rating by function call (queued 2026-11-12)

### Context

On 2026-11-12 the rater moved to a forced `submit_rating` function call, with `reasoning` ahead of `rating`
(`triage.rate_with_openrouter`; Ask Structured Answer in requirements.md). GLM was left on JSON in text
(`config.MODEL_NAME_RATING_TEXT_REPLY`) because of a GLM-only problem found by
`scripts/replay_forced_tool_ab.py` (`run_dir/replays/forced-tool-ab-20261112-124054`):

- As a function call, `glm-5.3-flash` (the fallback rater, `MODEL_NAME_RATING_FALLBACKS`) timed out at
  `LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS` on 3 of 10 saved rater inputs. The other 7 took a median of about 100 s.
- In text, the same 10 had no timeout and took a median of about 89 s.
- DeepSeek answered all of its asks in either form in about 9 s.

That is only 10 inputs, each asked once, and that run used the rating-first schema, not today's reasoning-first one.
The cause is not known. It may be longer thinking when GLM is made to call a function, or a slow endpoint for function calls.

### Steps

- Read the 3 timed-out calls: which endpoint was pinned (`routing_for`), and whether the server logged a partial reply.
- Ask GLM again on its saved inputs in both forms, with repeats and today's reasoning-first schema:
  `uv run python scripts/replay_forced_tool_ab.py --rater 206 --gate 0 --model z-ai/glm-5.3-flash --forms text=2,tool=2`
  (costs cents; needs a go-ahead). Compare time, completion tokens and timeouts.
- If the function call is no slower, drop GLM from `MODEL_NAME_RATING_TEXT_REPLY`. Otherwise record the cause
  in requirements.md (Known open issues) and keep it in text.

## 2. Next run: Stage 1b on the remote DeepSeek, then revert (queued 2026-12-16)

The user's choice for the next run only: Stage 1b on `MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH` instead of the
local `MODEL_NAME_SCRAPER_LOCAL_QWEN4`, to compare time and yield with the recent local runs. Set in config, not by
flag (the user's choice), so the command is the plain one:

    python main.py -n

### After the run

- Revert `config.MODEL_NAME_SCRAPER` to `MODEL_NAME_SCRAPER_LOCAL_QWEN4` and drop the TEMPORARY comment above it.
- Compare Stage 1b minutes, cost and `Stage 1b yield` lines with run-2026-12-15_122057 (qwen4) and
  run-2026-12-11_155525 (DeepSeek), and remove this entry.

## 3. A remote and a local model option per task, chosen per run; logged at start (queued 2026-12-16)

The user's choice (2026-12-16): every task has a remote option and a local option, and a run-scoped switch
picks one per task, with no automatic cross-over between them. Every run logs at start which model each task
uses. Waiting until no other session is editing `agent.py`: this touches about 100 call sites.

### Steps

- `config.py`: `ModelOptions(remote, local, default)` per task in `MODEL_OPTIONS`. Remote = today's model;
  local = the run's one local model (`MODEL_NAME_SCRAPER_LOCAL_QWEN4`), except OCR (vision, `MODEL_NAME_LOCAL_OCR`),
  whose remote vision option is still to be chosen (`tools-llm-catalog-n-compare.choose_model`). Defaults equal
  today's choices.
- `model_for(task)` read at call time; call sites and `model: str = MODEL_NAME_*` defaults move to it.
- `chat_openrouter` / `chat_openrouter_tool` become route-aware: an Ollama id goes to `tools_llm_local`, a forced
  function call asked as JSON in text (`shadow.as_text_request` already does this). The Haiku `sdk_query` sites
  get the same branch.
- CLI `--local TASK[,…|all]` / `--remote TASK[,…|all]`; a local side runs `preflight_local_model` once per model.
- `model_roles.py`, `log_model_roles()`: called in `main()` after the switches, before the mode branch. One line
  per task: the chosen model and route, the other option, and `(switched)` when it is not the default.
- Tests: both sides per task route as labelled; `--local all` flips every task; every `MODEL_NAME_*` maps to a
  task or a reasoned `NOT_A_TASK` entry; `chat_model` dispatch per side (mocked).
- Docs: requirements.md use cases **Choose Model Per Task** and **Log Models In Use**; architecture.md routing;
  AGENTS.md commands and file structure.
