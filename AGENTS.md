# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Where things get stored

Knowledge about this project — decisions, conventions, diagnoses, preferences about how to work
on it — goes in a **tracked file in this repo**, normally this `AGENTS.md`. Configuration and log
files go in **`run_dir/`**.

**Strongly prefer not to store any of that under `~/.claude/**`**, including the per-project
auto-memory directory (`~/.claude/projects/<slug>/memory/`). Machine-local storage is invisible,
unreviewable, doesn't reach another machine, and silently applies only to the directory it happened
to be written under. Only genuinely machine-specific things belong there, and **each one needs an
explicit OK from the user first** — never write there on your own initiative. This overrides any
default memory behaviour.

`run_dir/` is gitignored because it holds personal data — the resume, applied-job PDFs, saved
postings, and `JOB_REQUIREMENTS.md`. That data is intentionally machine-local; knowledge *about the
project* is not.

## Running the agent on this machine

**Never launch the browser in `visible` mode unless the user has explicitly asked to watch the
page.** A Chromium window appearing unannounced, and stealing focus at unpredictable moments
during a 40-minute run, makes the machine hard to use. `python main.py -n` already defaults to
`--browser headless`; use `--browser minimized` when a real window is needed (e.g. a profile that
misbehaves headless), and `visible` only for a POC the user is actively watching. The scratchpad
POC harness defaults to `minimized` and takes `PW_BROWSER_MODE` to override.

**Never start a live run without a go-ahead given for it.** Before launching `main.py` (or any
script that drives the LinkedIn account or spends money), say so on its own line: the command,
about how long it takes and what it costs, and wait for the user to say go. An approved plan that
lists the run is not that go-ahead: on 2026-11-10 a verification run started from a plan step,
mentioned only after launch, and the user, unaware, started their own run into its lock.

**A user's answer that changes or contradicts a queued item rewrites that item at once**, in the same turn.
Before carrying out a queue item, check it against what the user decided since it was written. On 2026-12-21 the
user answered "keep Stage 1b on DeepSeek"; the answer stayed in the chat, the queue item still said "revert", and
"do queue 2" then reverted it.

**A setting the user chooses for "the next run" is written down at once, as the exact command, in
[docs/queue.md](docs/queue.md).** Whoever starts the next run reads that file first, and removes
the entry once the run is going. On 2026-12-08 the user asked for `--scraper-model` qwen4 on the
next run; it lived only in that session's chat, and the 2026-12-09 run started on the default.

## Always-on invariants

The full text and the history behind each rule are in the linked doc. Read it before changing
anything a rule covers.

- **Nothing in the LinkedIn job results list is ever clicked.** The only real `<button>` in a card
  is Dismiss, and clicking it has already destroyed real jobs. JavaScript may read the page and
  never drive it. Never apply, save, follow, or dismiss anything. The one click below the list is
  the pagination footer's "Page 2" button, made by code (not the model) only when code decided a
  search needs page 2 (Read Results Page 2). See Account safety in
  [docs/requirements.md](docs/requirements.md#non-functional-requirements).
- **No Stage 2 model gets a browser tool.** Code navigates and reads each job page with one
  read-only `browser_evaluate`; the extractor gets the page text and `submit_job_extract` only.
  Page clutter is matched on text and aria-labels, never on LinkedIn's hashed class names. See
  Read Job Page in [docs/requirements.md](docs/requirements.md#use-cases).
- **Stop on a CAPTCHA, verification page, or "unusual activity" notice, and never retry into
  one.** The profile is a real logged-in account. See Account safety.
- **The model chooses actions and code moves data.** A tool argument must be a decision, never
  something code could have read itself. See Anti-fabrication in
  [docs/requirements.md](docs/requirements.md#non-functional-requirements).
- **An LLM prediction stands only on a citation found in its input.** Every call that predicts a
  fact about its input also returns the words of that input it stands on; `evidence.verify_claims`
  looks them up by regex, asks `MODEL_NAME_EVIDENCE` to relocate only what regex missed, and
  accepts a relocated passage only when regex then finds it too. Not found: rejected as a
  hallucination and treated as absent. A new LLM call either cites or is marked exempt in code
  with its reason. See Verify Source Reference in
  [docs/requirements.md](docs/requirements.md#use-cases).
- **A structural fact is never left to a model's discretion.** Caps, gates, and alerts are
  decided in code. See the first non-functional requirement in
  [docs/requirements.md](docs/requirements.md#non-functional-requirements).
- **A figure the pipeline extracts is shown to the user as extracted, or reported as missing or
  partial — never left to a model's paraphrase.** The salary reached one notification only through
  the rater's own bullets, which rounded one bound and led with the other. Two things may follow
  the extracted text, each labelled as what it is and neither replacing it: a conversion code
  computed from a published rate (`≈`), and, only when the posting states no figure, a
  `model estimate`. Neither may reach the rater, a cap, a gate or a warning — except that an
  estimate reaching the base target drops the rater's own pay guess. A currency the posting does
  not name is the posting location's (the user's rule, 2026-12-04), labelled `(CAD from the
  posting location)` wherever it is shown. See Notify User of
  Match, Classify Salary, Convert Salary Currency and Estimate Pay Range in
  [docs/requirements.md](docs/requirements.md#use-cases).
- **Every `ClaudeAgentOptions` site passes `setting_sources=[]`, `strict_mcp_config=True` and
  `skills=[]`.** Without them, this file and every global MCP server get loaded into each call.
  An AST test enforces this. See Cost efficiency in
  [docs/requirements.md](docs/requirements.md#non-functional-requirements).
- **Tracked files contain no personal information.** Every personal fact is a preference in
  `run_dir/preferences.yaml`, read through `preferences.py`, with neutral defaults.
- **Store names in proper case and fold only when comparing.** Write `Málaga`, not `malaga`.
  Controlled vocabularies such as `southern_europe` are the exception.
- **`@playwright/mcp` stays pinned** (`PLAYWRIGHT_MCP_VERSION`), never `@latest`. See
  Dependency pinning in [docs/requirements.md](docs/requirements.md#non-functional-requirements).

## Project Purpose

**Goal: get the user a job, and save the user's time getting it.** Review every change against
both halves: a good job never shown is the costliest failure, and every notification spends the
user's attention. See Goal in [docs/requirements.md](docs/requirements.md#goal).

This is a personal autonomous job search agent built on the Claude Agent SDK. It:
1. Reads the user's resume
2. Searches LinkedIn for relevant job postings
3. In interactive mode: presents jobs to the user for feedback and refines job requirements over time
4. In non-interactive mode: runs autonomously, notifying the user of any jobs rated 4 or 5

## Modes

### Interactive (default)
The user is at the console providing feedback. The agent presents jobs one at a time, collects yes/no feedback and reasons, and updates `JOB_REQUIREMENTS.md` as preferences are learned.

```bash
python main.py
```

### Non-interactive
Designed for periodic/scheduled runs (e.g. cron). The agent searches LinkedIn autonomously, rates all jobs, and sends Telegram notifications for any rated 4 or 5. `JOB_REQUIREMENTS.md` is read but never modified.

Requires the `tools_telegram` MCP server to be running on port 8004 for job-match notifications; a failed send warns and continues, never aborting the run. The send itself goes through the shared lib (`utils_tools_n_agents_common.telegram_client`), which speaks MCP to tools_telegram — no Bot API code in this repo.

Stage 2 also uses two LLM MCP tool servers for cheap inference (reference summarization, triage, and optionally the rating call): `tools_llm_remote_openrouter` on port 8006 and `tools_llm_local` (Ollama) on port 8002. Both are optional — a down server is treated as a provider failure and the pipeline falls back (summary chain falls through to Anthropic; triage fails open).

```bash
# $TOOLS_DIR is wherever the sibling tool-server repos are checked out
bash "$TOOLS_DIR/tools_telegram/scripts/start-tool-server.sh" &
bash "$TOOLS_DIR/tools_llm_remote_openrouter/scripts/start-tool-server.sh" &
bash "$TOOLS_DIR/tools_llm_local/scripts/start-tool-server.sh" &
python main.py --non-interactive   # or: python main.py -n
```

## Commands

```bash
uv sync                  # Install dependencies
uv sync --group test     # Install test dependencies
uv lock --upgrade && uv sync  # Update all dependencies to latest versions
python main.py           # Run in interactive mode
python main.py -n        # Run in non-interactive mode
python main.py -n --audit # Non-interactive + re-rate gate-killed jobs to detect false negatives (diagnostic)
python main.py -n --audit-opus 2  # Non-interactive + re-rate 2 un-surfaced jobs per pool with Opus (diagnostic)
python main.py -n --no-version-check  # Skip the startup check for a newer @playwright/mcp than the pin
python main.py -n --job-audit 4480376713  # Render the end-of-run Job Audit PDF for this job (default: a random rated one)
python main.py -n --no-job-audit       # Skip the end-of-run Job Audit PDF
python main.py -n --job-and-company-pages-via signed-out-http-get  # Stage 2 reads pages with our own signed-out GET (default: Exa via OpenRouter)
python main.py -n --job-and-company-pages-via signed-in-browser  # Stage 2 reads job pages through the account
python main.py -n --shadow-model mlx-lm-server:<org>/<repo>  # Data collection: a local model answers every single-turn remote call too, and the remote model gives its confidence (run_dir/shadow_calls/)
python main.py -n --scraper-model deepseek/deepseek-v4.1-flash-1214  # Stage 1b on another model this run (default MODEL_NAME_SCRAPER, a local model; failed queries re-run on SCRAPER_REMOTE_MODEL)
python main.py -n --local rating,extractor  # Run-scoped: these model tasks on their local option (--remote likewise; `all` for every task)
python main.py --print-models --local all  # The model each task would use with these flags, then exit (no run, no cost)
python main.py -n --scraper-snapshot-prune off  # Show Stage 1b the whole snapshot this run (default SCRAPER_SNAPSHOT_PRUNE_LEVEL: cards)
uv run python scripts/compare_scraper_models.py  # Same Stage 1b queries with several scraper models (drives the account; no records); run_dir/replays/scraper-compare-*/report.md
uv run python scripts/compare_scraper_models_offline.py  # One Stage 1b turn per local model on saved pages, no LinkedIn; run it before a live comparison
python main.py --job-ids FILE  # Diagnostic: rate the listed LinkedIn job ids (job_id[<TAB>title<TAB>company]) into run_dir/replays/; no dedup records, no Telegram
uv run python scripts/measure_search_coverage.py  # Measure Search Coverage: LinkedIn's job emails vs what the pipeline listed; replays misses (cents)
uv run python scripts/measure_search_coverage.py --no-harvest --no-replay  # Re-measure the harvested emails, report only

# Tests
uv run pytest                          # Run all tests; each marked group self-skips if unavailable
uv run pytest -m "not live_agent_claude and not live and not network"  # Unit tests only
uv run pytest -m live_agent_claude     # Live agent tests (skip unless the Claude CLI/API is reachable)
uv run pytest -m live                  # Live LLM MCP server tests (skip unless :8002/:8006 are up)
uv run pytest -m network               # Third-party network tests (skip when offline); no local servers
```

## Testing

Run `uv run pytest` after most code changes to catch regressions. The test suite is fast and covers all core tool logic.

## File structure

```
main.py                           # Entry point
src/agentic_job_search/
  agent.py                        # Orchestration, prompts, pipeline stages
  tools_generic.py                # Tool implementations and MCP server factories
  triage.py                       # Local triage and non-Anthropic rating calls (MCP client lives in utils_tools_n_agents_common)
  model_roles.py                  # Choose Model Per Task (remote/local option per task, --local/--remote) and Log Models In Use
  endpoint_pin.py                 # Per-run OpenRouter endpoint choice for MODEL_NAME_SINGLE_TURN (asks the tool server's rank_providers)
  scrape_openrouter.py            # Stage 1b: OpenRouter function-calling scraper loop (default path)
  snapshot_prune.py               # Stage 1b: drops the job detail pane, then prunes the snapshot to SCRAPER_SNAPSHOT_PRUNE_LEVEL (chrome/cards/no_cards), then notes a pending chip selection
  extract_openrouter.py           # Page text in, one submit_job_extract out (the model has no browser)
  dsml_tool_call.py               # Recover Leaked DSML Tool Call: a DeepSeek forced call read from the DSML markup an endpoint left in its arguments
  evidence.py                     # Verify Source Reference: a prediction stands only on a citation found in its input
  pdf_ocr.py                      # OCR Scanned PDF: a PDF with no text layer is rendered and read by a local vision model, labelled locally
  posting_age.py                  # Read Posting Age: a cited model quote of the header's age when the strict regex is unsure
  gate_fields.py                  # Ask Gate Fields: relocation, residency_scope, language_requirement, workplace_type asked one per call, cited
  location_model.py               # Job Location (options, working/employment locations) and its eligibility decision; replay only until wired in
  job_reference.py                # Job Reference: how a log line names a job, `linkedin:<id>[,<id>...]`
  job_trace.py                    # Job Trace: every step of one Stage 2 job, recorded via a ContextVar
  job_audit.py                    # Write Job Audit: choose one rated job per run, render its trace as a PDF
  job_path.py                     # Job Path: one Job Trace over a fixed map of Stage 2, exits read from its outcome step
  rating_inputs.py                # Record Rating Inputs: save each part of the rater's input once, for the trace to link
  linkedin_page.py                # Stage 2 page read: read-only DOM capture, archive, de-clutter, unknown-section LLM pass
  linkedin_session.py             # Check LinkedIn Session: the feed opened once per run before any search; a signed-out profile stops the run
  linkedin_exa.py                 # Read LinkedIn Page via Exa: job and company pages fetched by Exa through OpenRouter's web_fetch (the default)
  linkedin_signed_out.py          # Read LinkedIn Page Signed Out: job and company pages, one cookie-free HTTP GET each
  job_page_prefetch.py            # Read Job Pages Ahead: queued jobs' pages read during Stage 1b (Exa or signed-out)
  minimal_archive.py              # The de-cluttered page as small self-contained .min.html + .min.pdf beside the full archive
  config.py                       # Model/provider constants and Stage 2 tuning (nothing personal)
  preferences.py                  # Loads run_dir/preferences.yaml; neutral defaults if absent
  location.py                     # Cached geographic classifier for a job's location
  location_review.py              # Advisory hygiene check of the country lists in preferences (recommends, never enforces)
  company_domain.py               # Company identity (domain, parent) for already-applied matching; cached, LinkedIn About page first
  applied_organizations.py        # Applied Organization records: every name/domain an applied company goes by; Stage 1 skips exact names only
  organization_search.py          # Search Organization: Stage 2's already-applied check (domains, org database, web search); warns only
  company_overlap.py              # Decide Company Overlap: Stage 1 asks a model only when a card's name overlaps a listed one
  web_search.py                   # Search the Web: one query through the OpenRouter tool server's web_search
  salary.py                       # Salary reading: strict whole-string grammar, cached LLM (local fallback) for the rest; currency from location
  fx.py                           # Display-only currency conversion of a salary: daily rate table, fails open
  salary_estimate.py              # Model pay estimate for a notified posting with no salary; cached per job, gates nothing
  role_languages_estimate.py      # Estimate Role Languages: the team's languages from the whole posting, cited; warns, and decides the remote would_not_live_here gate branch
  text_budget.py                  # Reported truncation: truncate_reported, pages_to_prompt, snippet
  cache_io.py                     # Fail-open load/save of the YAML-mapping caches (location, salary, salary_estimate, fx)
  tool_server.py                  # Wait Out Tool Server Outage: tells a down LLM tool server from a job's failure, polls until it is back
  system_sleep.py                 # Holds a no-idle-sleep assertion for the run; logs and alerts a sleep it could not stop
  search_coverage.py              # Measure Search Coverage: harvest LinkedIn job emails (claude -p + Gmail), classify, replay misses
  search_query_yield.py           # Record Search Query Yield: per-query listings new to the run, kept across runs for Stage 1a
  shadow.py                       # Shadow Local Model: a local model answers every single-turn remote call too; pairs recorded with confidence
scripts/
  sign_in_linkedin.py             # Sign In to LinkedIn: the profile opened visibly via Playwright; closes once signed in
  backtest_location_gate.py       # Replays saved postings through the location gate (live classifier)
  backfill_recruiter_notifications.py  # One-time seed of recruiter_notifications.yaml from saved jobs
  replay_evidence.py              # Re-extracts retained pages live; per-field citation outcomes (costs cents)
  release_stuck_eval_errors.py    # One-time release of jobs stuck in processed_jobs/ by a pre-2026-10-09 eval_error
  job_trace_report.py             # Job Audit PDF for one job (uv run --with reportlab)
  job_trace_graph.py              # Decision Graph PDF (POC): every Job Trace of one date over Stage 2, counted
  job_path_drawing.py             # Job Path as reportlab flowables, one per stage (Job Audit and Decision Graph)
  minimal_archive_replay.py       # Rebuilds the minimal archive from saved full archives (check a change, or --in-place backfill)
  replay_markdown_ab.py           # Plain text vs Markdown for the extractor and the rater, with repeats to measure noise (costs ~$1)
  replay_extract_arbitrate.py     # DeepSeek and GLM extract, DeepSeek per field where they differ; run-to-run variation (costs ~$1)
  local_field_probe.py            # Asks local or OpenRouter models one extract field at a time; compares models and the extractor's runs
  pin_replay_corpus.py            # Copies retained captures into run_dir/replay_corpus/, out of reach of pruning, for the replay scripts
  replay_location_model.py        # The Job Location model over every retained page, beside the pipeline's decision (costs ~$1 at --repeat 2)
  measure_search_coverage.py      # Coverage check against LinkedIn's job emails (agent_meta1 starts it daily with --if-due)
  shadow_replay.py                # Answers a shadow recording's pending calls (or all, with another local model) into a complete copy
  shadow_report.py                # Local vs remote decision agreement per call site, by the local model's confidence
  replay_forced_tool_ab.py        # JSON in text vs a forced function call, rater and gate fields, on saved calls (costs cents)
  replay_salary_strict.py         # Old vs strict salary reading over every saved Salary: line; free, no model calls
  release_wrong_rejections.py     # Release of recent jobs the sponsorship or posting-language rule rejected and, once fixed, now passes
  compare_company_overlap_models.py  # Local vs remote models on Decide Company Overlap over the labelled overlap pairs (costs cents)
  compare_scraper_models.py       # The same Stage 1b queries with several scraper models (OpenRouter and local); listings, overlap, time (drives the account)
  compare_scraper_models_offline.py  # Single Stage 1b turns on saved search-page snapshots per local model: valid, safe tool call, time (no account traffic)
tests/
  test_tools.py                   # Unit tests for all tools
  test_linkedin_page.py           # Page capture, archive, clutter removal, unknown-section decisions
  test_cache_io.py                # cache_io fail-open contract: missing/empty/unreadable/non-mapping loads, unwritable saves
  test_linkedin_session.py        # Session check, the signed-out run gate, Telegram message split
  test_dsml_tool_call.py          # Leaked DSML recovery; the endpoint drop for an unusable forced call; their run-health lines
  test_evidence.py                # Citation matching, LLM relocation, rejection
  test_role_languages_estimate.py # Estimate Role Languages: citation, cache, failure; the location gate branch it decides
  test_posting_age.py             # Read Posting Age: strict shapes, the uncertain cue, cited model answer checks
  test_job_audit.py               # Job choice, render failure, report rendering (with reportlab)
  test_search_coverage.py         # Alert email parsing, harvest stream, coverage buckets, replay choice, report
  test_job_path.py                # Job Path overlay, exits, aggregate (no reportlab)
  test_job_reference.py           # Job Reference format; scan for old `job <id>` forms; quoted identity and Exa wait lines
  test_scraper_local.py           # Local scraper route: conversation translation, context guard, dispatch, no-record replay
  test_model_roles.py             # Choose Model Per Task: options, switches, startup log; local route of the chat helpers
  test_snapshot_prune_levels.py   # Prune Search Snapshot: what each level keeps, and that no card ref survives
docs/
  architecture.md                 # Applied-job corpus, model routing, pipeline stages, tools, dedup
  requirements.md                 # Actors, Business Object Model, Use Cases, Non-functional Requirements (incl. lessons from past incidents)
  queue.md                        # Planned work approved to queue but not yet carried out, newest last
run_dir/
  JOB_REQUIREMENTS.md             # Agent-managed job preferences (interactive mode)
  applied_jobs/                   # Applied-job PDFs, date-prefixed, + index.yaml metadata
  saved_jobs-{date}/              # Evaluated job postings (Markdown)
  processed_jobs/                 # Per-job YAML records for deduplication
  audit_logs/                     # Per-run audit trace (audit-{date}-{time}.md)
  reference_summary_cache.yaml    # Cached distilled ideal-role profile (md5-keyed)
  location_cache.yaml             # Cached geography per location string (country/region/languages)
  salary_cache.yaml               # Cached salary reading per salary string (kind/bounds/currency/period)
  fx_rates_cache.yaml             # The day's exchange-rate table against compensation.convert_to
  pdf_ocr_cache.yaml              # Local OCR transcription per scanned PDF (sha256 of its content); may hold personal documents
  salary_estimate_cache.yaml      # Model pay estimate per job (bounds/currency/period/basis/model)
  role_languages_estimate_cache.yaml  # Estimate Role Languages per job (status/languages/quotes/reason/model)
  company_identities.yaml         # Company identity per LinkedIn slug and per name (domain/parent/source); hand-editable, `source: manual` is kept
  applied_organizations.yaml      # Applied Organization per applied company: names (Stage 1's skip list), domains, slugs, each with its source; hand-editable
  organization_matches.yaml       # Search Organization answers per slug or name, with the options, step and reason; stale when the records change
  company_overlap_verdicts.yaml   # Decide Company Overlap verdicts per card company and applied organization; hand-editable, `source: manual` decides
  raw_postings/                   # Per job: .html page archive (JS-free) + .min.html/.min.pdf minimal archive + .txt the Markdown the extractor read + .rater_posting.txt the posting the rater read + .trace.jsonl Job Trace; {date}/assets/ holds the stylesheet once; pruned to RAW_POSTINGS_RETENTION_DAYS; audit only
  company_assets/                 # Posting companies' logos, one folder per company (name as written), reused across runs
  linkedin_page_sections.yaml     # Verdicts on job-page sections LinkedIn added (keep/remove); hand-editable
  location_recommendations.yaml   # Advisory hygiene warnings on the place lists (recommend-only, hand-edited)
  recruiter_notifications.yaml    # Postings already notified, any poster (RECRUITER_REPOST_WINDOW_DAYS); suppresses repost pings
  eval_error_releases.yaml        # Times each job was released for another run after a Stage 2 error or failed page read (EVAL_ERROR_MAX_RELEASES)
  notification_outbox.yaml        # Job-match messages whose Telegram send failed; the next run sends them (NOTIFICATION_OUTBOX_MAX_AGE_DAYS)
  preferences.yaml                # Personal preferences (regions, gates, titles) — gitignored
  logs/                           # Per-run log files (rejection reasons, extract sizes, ratings)
  about_page_failures/            # Pages that did not read as a company's About page, one per slug and day
  job_audits/                     # One Job Audit PDF per run: every step that decided one job's rating
  rating_inputs/                  # The rater's JOB_REQUIREMENTS.md, ideal-role profile (with provenance), instructions and system message, one file per md5
  replay_corpus/                  # Pinned copies of raw_postings captures ({date}/ .txt .html .rater_posting.txt); never pruned; the replay scripts prefer them
  search_query_yield.yaml         # Per query and day: listings checked, new to the run, new to the pipeline (Stage 1a reads it)
  shadow_calls/                   # Shadow Recordings: shadow-{run}.jsonl, one remote/local answer pair per single-turn call (--shadow-model)
  search_coverage/                # Alert Jobs per harvest, harvest transcripts, harvested_threads.yaml, replayed_jobs.yaml, coverage-{date}.md
  replays/                        # --job-ids output (job-ids-{timestamp}/ with saved postings and the REPLAY_*_FILENAME files) and scripts/replay_evidence.py reports
preferences.example.yaml          # Tracked, neutral template for run_dir/preferences.yaml
```

## Docs — read before touching

These docs are **not** loaded automatically. Open the relevant one before changing the area it
covers. Most rules there were written in response to a real incident, tagged with its date, and
several look like bugs until you read why they exist. The full incident write-ups (evidence, logs,
measurements) are in git history: `git show dd14c73:docs/diagnoses/README.md`.

| If you are touching… | Read first in [docs/requirements.md](docs/requirements.md) unless noted |
|---|---|
| Model constants, provider routing, pipeline stages, MCP tools, dedup, applied-job corpus | [docs/architecture.md](docs/architecture.md) |
| Stage 2 page reading, `linkedin_page.py`, the `LINKEDIN_REMOVE_*` lists, `linkedin_page_sections.yaml` | Read Job Page, Classify Unknown Page Section, Retain Raw Posting Text; NFRs Account safety, Anti-fabrication |
| Stage 1b scraping, `scrape_openrouter.py`, Playwright, anything that drives LinkedIn | Scrape Job Postings, Verify Search UI Contract, Harvest Job Listings; NFRs Account safety, Search coverage, Anti-fabrication |
| Location gate, `location.py`, `location_review.py`, the `locations.*` preferences | Reject Excluded Location, Classify Job Location, Detect Residency Scope, Review Country Lists; NFRs A matching rule fails silently permissive, Names stay proper |
| Hard rules, rating caps, warnings, notifications | Apply Hard Rules, Rate Job Fit, Build Deterministic Warnings; NFRs A structural fact is decided in code, Rating hard rules, Rating caps |
| Salary parsing, `salary.py`, `fx.py`, `salary_estimate.py`, the `💰` line, raw-posting retention | Classify Salary, Convert Salary Currency, Estimate Pay Range, Retain Raw Posting Text, Check Salary Provenance, Build Deterministic Warnings, Notify User of Match; NFRs A matching rule fails silently permissive, No silent truncation |
| `call_mcp_tool`, triage, the local model, OpenRouter errors and fallbacks, `tool_server.py` | Wait Out Tool Server Outage; NFRs Resilience, Observability |
| A new `ClaudeAgentOptions` / `sdk_query` site, or an SDK tool schema | NFRs Cost efficiency, Observability, Anti-fabrication |
| Already-applied matching, `applied_organizations.py`, `organization_search.py`, `company_overlap.py`, `company_domain.py`, LinkedIn company About pages | Match Applied Company, Decide Company Overlap, Build Applied Organization Record, Search Organization, Warn of Applied Organization, Resolve Company Identity; NFR Account safety |
| Applied-job ingest or the reference profile | [docs/architecture.md](docs/architecture.md); Summarize Reference Jobs |
| Tests or test fixtures | NFR Tests must be able to fail |
| `PLAYWRIGHT_MCP_VERSION`, the `mcp` pin, startup checks | Check Browser Toolchain Version; NFR Dependency pinning |
| "The agent isn't finding jobs" | NFR Rejection auditability |

**Recording a lesson:** add it to the relevant non-functional requirement in
[docs/requirements.md](docs/requirements.md), or create one. Tag it with the date and state the
rule before the story. Unresolved problems go under Known open issues. If the rule must hold even
when nobody opens the doc, add it to Always-on invariants above.

## Requirements

Requirements (Actors, Business Object Model, Use Cases, Non-functional Requirements) live in
[docs/requirements.md](docs/requirements.md). The per-change Requirements review applies to that
file.

## Git conventions

- Use `git mv` when moving or renaming tracked files
- Use `git rm` when deleting tracked files
