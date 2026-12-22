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

- Done 2026-12-21: the 3 timed-out calls were unpinned (OpenRouter chose the endpoint per ask) and returned nothing.
  GLM was slow in both forms: text 18-178 s (one 2 s under the limit), tool 33-171 s plus the 3 timeouts at 180 s.
  Ten inputs cannot tell a slower function call from GLM's own spread.
- The script now reads the rater's saved calls in either form and asks another model with `--ask-model`:
  `uv run python scripts/replay_forced_tool_ab.py --rater 40 --gate 0 --ask-model z-ai/glm-5.3-flash --forms text=2,tool=2`
  (about 40 min and under $1; needs a go-ahead). Compare time, completion tokens and timeouts.
- If the function call is no slower, drop GLM from `MODEL_NAME_RATING_TEXT_REPLY`. Otherwise record the cause
  in requirements.md (Known open issues) and keep it in text.

## 2. Replay the sites moved to forced calls in both forms (queued 2026-12-21)

On 2026-12-21 queries, location classify/guess, company identity, blacklist, repost, salary, pay estimate, evidence
relocation and page sections moved from JSON in text to a forced function call, without the per-site replay
comparison (requirements: Known open issues). Done: each site's saved calls asked in both forms, answers compared,
and any site that answers worse moved back with its reason in `TEXT_REPLY_ALLOWED`. The script covers them since
2026-12-21 (`OTHER_SITES`; queries, location guess, blacklist and page sections leave no Job Trace):
`uv run python scripts/replay_forced_tool_ab.py --rater 0 --gate 0 --other 30 --forms text=2,tool=2`
(about 10-15 min and under $0.50; needs a go-ahead).

## 3. Compare qwen4 with DeepSeek on the rater and the moved sites (queued 2026-12-21)

The user asked for a qwen4 comparison. It was stopped after about 2 minutes so it would not compete with the
user's live run for Ollama. It is local, so it costs nothing, and it never touches the account. Run it when no
job-search run is going (about 30-60 min):
`uv run python scripts/replay_forced_tool_ab.py --rater 20 --gate 0 --other 10 --ask-model qwen4:35b-a3b-nvfp4 --forms text=1,tool=1 --concurrent 2`
Each site's report line "differ from the run" counts qwen4's answers that differ from the one DeepSeek gave in the run.

## 4. Move the Job Location model to forced calls when it is wired in (queued 2026-12-21)

`location_model.ask` and `adjudicate` still ask JSON in text; they run only in `scripts/replay_location_model.py`.
Converting them now would change what that replay compares. Done: both ask `chat_openrouter_tool` with a schema, and
their entries leave `TEXT_REPLY_ALLOWED` in tests/test_dsml_tool_call.py. First step: when the model is wired into
Stage 2.
