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

## 3. Replay the sites moved to forced calls in both forms (queued 2026-12-21)

On 2026-12-21 queries, location classify/guess, company identity, blacklist, repost, salary, pay estimate, evidence
relocation and page sections moved from JSON in text to a forced function call, without the per-site replay
comparison (requirements: Known open issues). Done: each site's saved calls asked in both forms, answers compared,
and any site that answers worse moved back with its reason in `TEXT_REPLY_ALLOWED`. First step: extend
`scripts/replay_forced_tool_ab.py` past the rater and gate fields (the Job Traces hold each call's prompt); the live
replay costs cents and needs a go-ahead.

## 4. Move the Job Location model to forced calls when it is wired in (queued 2026-12-21)

`location_model.ask` and `adjudicate` still ask JSON in text; they run only in `scripts/replay_location_model.py`.
Converting them now would change what that replay compares. Done: both ask `chat_openrouter_tool` with a schema, and
their entries leave `TEXT_REPLY_ALLOWED` in tests/test_dsml_tool_call.py. First step: when the model is wired into
Stage 2.
