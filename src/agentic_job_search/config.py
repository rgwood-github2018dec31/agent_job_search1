from http import HTTPStatus
from pathlib import Path

from utils_tools_n_agents_common.models import ANTHROPIC_MODEL_NAME_LOW

# Job search parameters
JOB_MAX_AGE_DAYS = 21
JOB_STALE_AGE_DAYS = 30  # hard rule: postings older than this are auto-rated RATING_AUTO_REJECT
MAX_REFERENCE_JOBS = 20
THINKING_MAX_CHARS = 1000
# A location's spoken languages are a distribution (`likely_spoken_languages`), and the warning
# fires when the languages the user works in hold less than this share of it. A threshold rather
# than "the top language", because a single answer to an ambiguous place is a coin flip:
# "Berlin, Germany (Remote across Europe)" is a role open across a continent, and
# {german: 0.6, english: 0.4} should still warn for an English-only user (0.4 < 0.5) while a
# certain answer in a language they speak (mass 1.0) never does. 0.5 reads as "more likely than
# not that the office works in a language you do not" — see Detect Likely Spoken Languages.
WORKING_LANGUAGE_MIN_KNOWN_MASS = 0.5
# Applied-job corpus: only records applied to within this window feed query generation,
# the ideal-role profile, and the already-applied company blocklist. Older PDFs are kept
# on disk but never read. An applied-to company must stay blocked long enough to cover a
# repost cycle, so this matches COMPANY_BLACKLIST_EXPIRY_DAYS and both lapse rules read
# alike. Was 90 until 2026-09-15: a GitLab role applied to on 2026-05-12 aged out of the
# blocklist on 08-10, and the identical reposted role — same title, same location, a new
# LinkedIn job id — was notified as a 5 on 09-13, 124 days after the application.
APPLIED_JOBS_HORIZON_DAYS = 180
# Company blacklist: an entry stops rejecting this many days after its `added` date. A standing
# "never show me this company" decision goes stale — six months on, the reason for it may not
# hold any more — so the entry lapses and is reported rather than silently outliving its reason.
COMPANY_BLACKLIST_EXPIRY_DAYS = 180
# Recruiter reposts: how far back to look for an already-notified posting from the SAME agency
# before deciding a new one is the same role. Agencies re-advertise one role under a new LinkedIn
# job id every few days with a different country and day rate — six notifications for one pharma
# role between 2026-09-02 and 09-10 — and each new id defeats (site, job_id) deduplication.
# Since 2026-10-23 the same holds for any poster: Mimica, the employer itself, posted one role once
# per country, and two of them were notified in one run.
RECRUITER_REPOST_WINDOW_DAYS = 14
# ...and how many of those postings the judgement call is shown, newest first. An agency that posts
# daily would otherwise grow the prompt without bound: every prior carries a description capped at
# RECRUITER_DESCRIPTION_MAX_CHARS (~9.7K chars at 7 priors was measured before that cap was raised
# on 2026-09-24; the ceiling is this many priors times that cap, about 80k tokens at the most, inside
# the rating model's context). A repost
# is re-advertised within days of the original, so the newest few are the ones that can match.
RECRUITER_REPOST_MAX_PRIORS = 8

# Job-fit rating scale (1-5). The threshold and rejection rating are structural facts decided
# in code, not model discretion points (docs/requirements.md, "A structural fact is decided
# in code") — the predicates below are the only way call sites touch them.
RATING_MIN = 1
RATING_MAX = 5
# Jobs at/above this rating reach the user (Telegram notification, high-rated count, recruiter-
# repost checks, Opus-audit FALSE NEGATIVE verdicts). If this ever moves off 4, update the
# "rated 4 or 5" prose in AGENTS.md and docs/requirements.md to match.
RATING_NOTIFICATION_THRESHOLD = 4
# A job-match message whose Telegram send failed waits in the notification outbox and is sent again
# by the next run, until it is this old; then it is dropped with an ERROR naming its jobs, since a
# week-old posting may well be closed. (Resend Failed Notification, 2026-11-13.)
NOTIFICATION_OUTBOX_MAX_AGE_DAYS = 7
# The rating recorded for every deterministic rejection (hard rules, already-applied): the job
# is saved and audited, never notified.
RATING_AUTO_REJECT = RATING_MIN
# Surfaced but not acted on — the --audit-opus mid_rated pool. Derived from the two ratings it
# sits between so it can never drift out of step with them.
RATINGS_MID_RATED = frozenset(range(RATING_AUTO_REJECT + 1, RATING_NOTIFICATION_THRESHOLD))


def should_notify_based_on_rating(rating: int) -> bool:
    '''True when a job at/above RATING_NOTIFICATION_THRESHOLD reaches the user.'''
    return rating >= RATING_NOTIFICATION_THRESHOLD


def is_auto_reject_rating(rating: int) -> bool:
    '''True for the deterministic-rejection rating (hard rules, already-applied).'''
    return rating == RATING_AUTO_REJECT


def is_mid_rated(rating: int) -> bool:
    '''True when the job surfaced but was not acted on — the --audit-opus mid_rated pool.'''
    return rating in RATINGS_MID_RATED


# NOTE: personal preferences — search regions, acceptable hybrid locations, the hybrid rating cap,
# work-authorization/language/education gates, and target titles — deliberately do NOT live here.
# They are loaded from the gitignored run_dir/preferences.yaml via preferences.py, so this repo
# carries no information about whoever is running it. See preferences.example.yaml.

# Local/remote LLM MCP tool servers (started via their scripts/start-tool-server.sh)
# The project root (src/agentic_job_search/ -> src/ -> project root). Its folder name is the project's
# name wherever one is shown, so a renamed checkout names itself correctly.
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
RUN_DIR = PROJECT_DIR / 'run_dir'

LLM_LOCAL_MCP_URL = 'http://127.0.0.1:8002/mcp'
LLM_OPENROUTER_MCP_URL = 'http://127.0.0.1:8006/mcp'
# Caller identity tools_llm_local requires on every model-touching call (its run_dir/call_log.jsonl
# is how "what keeps loading granite?" gets answered — Ollama's own log only says 127.0.0.1).
# service_name names THIS program; each purpose slug names why one call is made.
LLM_LOCAL_SERVICE_NAME = PROJECT_DIR.name.replace('_', '-')  # tools_llm_local wants lowercase kebab
# The provider name a local call reports where a remote one names its OpenRouter provider.
LLM_LOCAL_PROVIDER = 'local'
LLM_LOCAL_PURPOSE_TRIAGE = 'job-triage'
LLM_LOCAL_PURPOSE_RATING = 'job-rating'
LLM_LOCAL_PURPOSE_REFERENCE_SUMMARY = 'reference-summary'
LLM_LOCAL_PURPOSE_SHADOW = 'shadow-compare'
LLM_LOCAL_PURPOSE_PDF_OCR = 'pdf-ocr'
LLM_LOCAL_PURPOSE_PDF_CATEGORIZE = 'pdf-categorize'
LLM_LOCAL_PURPOSE_SCRAPER = 'linkedin-scraper'
LLM_LOCAL_PURPOSE_SALARY = 'salary-parse'
LLM_LOCAL_PURPOSE_EXTRACT = 'job-extract'
# Context window (num_ctx, which tools_llm_local's generate and chat require since 2026-11-26) of every
# generate_local call: the smallest one asked for. Ollama reserves memory for the whole window at load and
# reloads a model asked for another window, so triage, rating, shadow and the scripts ask for this one window,
# and only a prompt it cannot hold asks for the next size up (utils_tools_n_agents_common.local_llm_context).
# Sized from tools_llm_local's call log, 2026-10-14 to 2026-11-20: the longest triage prompt was 16,977 chars,
# which with LOCAL_LLM_UNCAPPED_ANSWER_TOKENS fits here and not in the size below.
LOCAL_LLM_NUM_CTX_MINIMUM = 16_384
# Answer tokens the window keeps free when a local call sets no max_tokens (triage's JSON score, a rating, a
# reference summary). A longer reply than this is flagged by the server's 'notices', logged by generate_local.
LOCAL_LLM_UNCAPPED_ANSWER_TOKENS = 4096

# PDF OCR (2026-11-06). A PDF whose text layer is shorter than PDF_MIN_TEXT_CHARS is a scan or a
# photo: IMG_5568_IMG_5572.pdf had 44 chars, was sent to a paid model every run, and every run the
# model's empty quote was rejected. Each page is rendered whole and transcribed by a LOCAL vision
# model; a document like that one (an identity document) is then categorized locally too, so its
# text never reaches a remote model. MODEL_NAME_LOCAL_OCR was chosen on that file: of the installed
# vision models it transcribed most faithfully (one smaller model invented French wording).
PDF_MIN_TEXT_CHARS = 100
MODEL_NAME_LOCAL_OCR = 'qwen3.5:9b-q8_0'
# pdf_ocr.ocr_model_name uses MODEL_NAME_LOCAL_OPTION instead when that model is already loaded on the local
# server and supports vision and has passed its vision capability test (the user's rule, 2026-12-24), so a
# run that has the one local model in memory loads no second one.
PDF_OCR_RENDER_SCALE = 2          # 144 dpi: small print stays legible to the model
PDF_OCR_MAX_PAGES = 10
PDF_OCR_TEMPERATURE = 0.0
# Context window of an OCR call: one page image (a few thousand tokens at PDF_OCR_RENDER_SCALE) and its verbatim
# transcription. Categorizing the transcribed text asks the same model for at least this window, so the two calls
# share it and the model is not reloaded between them.
PDF_OCR_NUM_CTX = 16_384
# Answer tokens kept free when categorizing: a label and one quoted passage (CATEGORIZE_SCHEMA).
PDF_CATEGORIZE_ANSWER_TOKENS = 512
# Wall-clock cap for one LLM call (chat/generate) through the shared MCP client. Its own default
# (30s) is sized for quick sends like Telegram, and silently applied to every LLM call when this
# repo moved onto it: a Stage 1b scraper round resending a conversation full of 30k-char snapshots
# regularly takes longer, and 2026-09-14 lost 4 of 6 queries plus most of Stage 2 to
# "timed out after 30.0s". 300s matches the SSE read bound the previous in-repo client had.
LLM_MCP_CALL_TIMEOUT_SECONDS = 300.0
# Cap for one single-turn call (extract, rate, repost check, salary, classifiers). Those run 5-60s
# and reached ~235s at the slowest success in 2026-10; the 300s cap above was sized for Stage 1b's
# long conversations, and on 2026-10-16 four glm-5.3-flash hangs each burned the full 300s of a
# 75-minute Stage 2. Every such call has a fallback, so a slow reply cut here just falls through.
# The reference summary (a ~160k-char prompt) keeps the longer cap.
LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS = 180.0
# Machine-local Ollama tag for Stage 2c triage (one cheap 1-5 JSON score, free and fast —
# deliberately NOT sized to a 20-35B tier).
#
# Defined once in utils_tools_n_agents_common.models (OLLAMA_MODEL_NAME_TRIAGE) — the single
# place any project may define a model value, so every consumer references
# the same tag and a swap is one reviewable edit. The 2026-10-28 evaluation that picked the
# current model (and rejected LFM2.5-2.6B / qwen3.5:9b / ministral-3:3b, with probe numbers)
# is recorded on the const in that file.
#
# The tag is machine-local and can vanish without warning: `qwen3.6:latest` sat here
# until a re-pull replaced it with `qwen3.6:27b-mlx`/`35b-mlx`, and Stage 2c triage then failed open
# on every job for ten days while the run log said only "unhandled errors in a TaskGroup". That is
# what preflight_local_model() in triage.py now catches, once per run, naming what IS installed.
# Single-call OpenRouter tasks and the extract loop use MODEL_NAME_SINGLE_TURN, defined below
# (2026-10-18: a project choice, no longer the shared glm default); scraping uses the shared
# OPENROUTER_MODEL_NAME_SCRAPER from utils_tools_n_agents_common.models.

# Stage 1 (discovery) configuration
MAX_SEARCH_QUERIES = 6  # hard cap; every query costs one LinkedIn search per configured region
# Search Query Yield (search_query_yield.py, 2026-12-04): a query whose listings were new to the run
# in less than this share, over its recorded runs, is named to Stage 1a as one to replace. Over
# 2026-11-20..12-04 the seniority variants of "AI Engineer" ran at ~10-30%, the first query at 100%
# and "Principal Data Scientist" at ~85%.
SEARCH_QUERY_LOW_YIELD_SHARE = 0.3
# Runs a query needs on record before its share is judged, and runs kept per query.
SEARCH_QUERY_YIELD_MIN_RUNS = 2
SEARCH_QUERY_YIELD_HISTORY_RUNS = 10
# Turn budget PER QUERY. Each check_and_record_job / queue_candidate call burns a turn, so a
# budget shared across all queries silently starves the later ones (see run_scraper).
#
# Sized for the post-2026-08-18 access pattern. Harvesting a page is ONE read-only evaluate, but
# every listing still costs a check_and_record_job (and possibly a queue_candidate) turn, and each
# search now sets its filters by CLICKING CHIPS like a person — location (open, clear, type, pick
# the suggestion), date posted, experience level — which is another ~10-14 turns per search with a
# randomised pause between each. At SCRAPER_MAX_LISTINGS_PER_SEARCH (25) across the usual two
# regions that is ~80 record turns plus ~28 chip turns before overhead. Starvation is silent — the
# model simply stops and the run reports "N listings inspected" with no error — so this is set with
# headroom rather than tuned tight. Turns are cheap here; account safety is not (see the Account
# safety requirement in docs/requirements.md).
SCRAPER_MAX_TURNS_PER_QUERY = 260

# Floor below which a query clearly bailed before finishing one harvest cycle (navigate, snapshot,
# scroll, evaluate, then a record call per listing). Absolute, NOT a fraction of the budget above:
# the budget is sized for the worst case, so a fraction fired on every healthy query once
# harvesting replaced click-to-reveal (a good query legitimately runs ~50 of 180 turns), and a
# warning that fires on success trains the reader to ignore it.
SCRAPER_MIN_TURNS_PER_QUERY = 12
# Times per pass the OpenRouter scraper is told to carry on after answering with text and no tool
# call before recording anything. The loop used to read that as "finished": on 2026-09-28 one
# sentence of intent ended a query after 2 iterations, and it recurred on 09-29 and 10-02. One, so
# a model that will not act still ends the pass and reaches the recovery pass and its alerts.
SCRAPER_NO_TOOL_NUDGES = 1

# Human-emulation pacing for Stage 1b.
#
# The scraper drives a REAL logged-in LinkedIn account through the shared Playwright profile.
# Getting that account flagged or banned costs incomparably more than a slow run, so discovery is
# paced rather than run at machine speed.
#
# There is still no per-LISTING delay: the id is read straight off the card's `componentkey`
# attribute, so harvesting is one read-only evaluate with no interaction burst to disguise.
#
# There IS a per-ACTION delay again, because filters are now applied by clicking chips rather than
# by crafting `geoId`/`f_TPR` URL parameters. Hand-assembling filter params is something no human
# ever does and is a cheap fingerprint for anti-automation; clicking the chips is what a person
# does, and a person does not do it instantly or at a metronome-steady rate.
#
# Ranges are (min, max) seconds; a value is drawn uniformly per pause, because a fixed interval is
# itself a robotic signature. Never replace these with constants.
SCRAPER_INTER_ACTION_DELAY_SECONDS = (0.8, 2.6)    # between individual chip/filter interactions
SCRAPER_INTER_SEARCH_DELAY_SECONDS = (2.5, 6.0)    # between searches within one query
SCRAPER_INTER_QUERY_DELAY_SECONDS = (8.0, 18.0)    # between queries (code-enforced, not prompted)
# Stage 1b writes a DEBUG step line when this long has passed since its last progress line (a
# harvest line resets it). At the default level a search that takes minutes to set up leaves the run
# log silent — accepted 2026-10-13, since at INFO this was ~60 lines a run saying a filter was being
# clicked; LOG_LEVEL=DEBUG restores it when a stuck query has to be diagnosed.
SCRAPER_PROGRESS_LOG_SECONDS = 30
# A query whose full snapshots are the same page (refs aside) this many times in a row is stuck: a
# WARNING says so, again at each doubling. Replayed over the 2026-11-27 snapshots it fires in the
# three "Past week" loops (16, 18 and 31 identical pages) and twice more, on runs of 5 and 6.
SCRAPER_STUCK_SNAPSHOT_COUNT = 5
# A local model call still unanswered after this long gets a WARNING while it waits (timeout:
# LLM_MCP_CALL_TIMEOUT_SECONDS). Of the calls of 2026-11-25, 26 and 27, 1, 3 and 13 took longer.
SCRAPER_LOCAL_SLOW_CALL_SECONDS = 60
# Longest tool-argument excerpt shown on a step line.
SCRAPER_STEP_ARG_MAX_CHARS = 60

# Listings recorded per search. Now that harvesting is a single read-only call rather than N
# clicks, taking the whole first page costs nothing extra in account exposure — the cap is just a
# sanity bound on how many check_and_record_job turns one search can burn.
SCRAPER_MAX_LISTINGS_PER_SEARCH = 25

# Read Results Page 2 (2026-12-04, the user's choice): a search whose page 1 added fewer than this
# many listings not already seen earlier in the run reads page 2 too. Over 2026-11-20..12-04 every
# query after the first mostly re-listed the first query's page 1 (typically 6-15 of 50 new to the
# run), because LinkedIn ranks the same cards first for "Staff/Senior/Principal AI Engineer".
SCRAPER_PAGE_2_MIN_NEW_LISTINGS = 10
# Pages read per search at most. Each extra page is one more click on the account.
SCRAPER_MAX_PAGES_PER_SEARCH = 2
# Seconds to wait after the page-2 click before the harvest reads the page, drawn from the range.
SCRAPER_PAGE_TURN_WAIT_SECONDS = (2.5, 4.5)
# A page-2 harvest sharing more than this share of its cards with page 1 did not turn the page.
SCRAPER_PAGE_2_MAX_SHARED_SHARE = 0.5

# Below this many listings, a query is retried rather than recorded as a real result.
#
# Counted in DISTINCT listings (see run_scraper): call counts double-count a job surfaced by two
# regions, which is what let a collapsed region axis look like healthy coverage.
#
# Sized against what a working query actually yields. One region alone returns ~25 cards, so a
# healthy two-region query lands somewhere between ~17 (heavy legitimate cross-region overlap) and
# 50. The old floor of 5 was calibrated for the pre-chip regime and was far too low: on the first
# live chip run a query that searched only ONE of its two regions returned 6 distinct listings and
# sailed straight through. Must be >= 1 or recovery is disabled.
#
# 12 -> 6 (2026-09-19): at 12, niche queries (e.g. "Agentic AI Engineer") that legitimately return
# 5-11 fell below it and paid for a recovery pass most runs. A half-run is still caught by the
# per-region report_search check below, which does not depend on a count at all — this is a
# backstop, not the primary detector.
SCRAPER_MIN_LISTINGS_PER_QUERY = 6

# Below this many distinct listings AFTER the recovery pass, the query raises a `low_listings`
# ui_alert (Telegram NEEDS ATTENTION). Checked after recovery so the alert means the retry did not
# fix it: checking the first pass fired on 7 of 8 runs, mostly for queries the retry had already
# rescued, and an alert that fires on success trains the reader to ignore it.
SCRAPER_ALERT_MIN_LISTINGS_PER_QUERY = SCRAPER_MIN_LISTINGS_PER_QUERY // 2

# A warning is replayed inside the narration as a pointer to the line already in the log (time,
# origin, first line cut to this), not in full: on 2026-10-14 a browser_find error was logged twice,
# Page URL, console path and all, eight lines each time.
NARRATION_WARNING_REPLAY_MAX_CHARS = 160
# Lines of one model message shown in a written narration. The rest of a long message is withheld,
# with a count: the end-of-query recaps restated in ~20 Markdown lines what code had already logged.
NARRATION_MESSAGE_MAX_LINES = 3
# The ui_alert kinds about how the MODEL ran the search: the only trouble its narration can
# explain, and so the only alerts that write it to the log (with a query that did not finish).
# Warnings, UI drift and infrastructure alerts do not: on 2026-10-14 a stale-ref click, an
# "Under 10 applicants" chip LinkedIn added and removed, and a company-match fallback each wrote
# 6-50 lines of the model replaying its clicks, none of them bearing on the cause. Before that
# (2026-10-10/11) a warning released its NARRATION context lines, and before that the whole thing.
NARRATION_CONDUCT_ALERT_KINDS = frozenset({
    'model_reported', 'blocked_click', 'blocked', 'unverified_search', 'stopped_early',
    'low_listings', 'empty_harvest', 'filters',
})

# Date-posted filter applied via the "Date posted" chip. LinkedIn expresses the choice as
# f_TPR=r<seconds>; we never navigate to that parameter ourselves (see the chip rationale above),
# but we DO read it back off the URL to confirm the click actually applied. r604800 = past week,
# which suits a daily run and sits well inside the 21-day staleness gate.
SCRAPER_DATE_POSTED_SECONDS = 604800
SCRAPER_DATE_POSTED_LABEL = 'Past week'

# Experience-level chip option. LinkedIn files most Engineering Lead and Engineering Manager roles
# (in the queries since 2026-12-16) as Mid-Senior too; Director / Executive hold the Head of /
# Director / VP titles the query generator still excludes by title.
SCRAPER_EXPERIENCE_LABEL = 'Senior'

# --- UI contract -----------------------------------------------------------------------------
#
# LinkedIn restructures this page without notice and keeps adding anti-automation measures. A
# hard-coded reader fails SILENTLY against that: it returns zero listings, which is indistinguish-
# able from "no new jobs today". That is exactly how the 2026-08-11 regression and the dead EU
# region survived for days. So every search asserts the page's structure and says so out loud.
#
# Each entry is a named structural expectation checked against the report returned by
# SCRAPER_UI_CONTRACT_JS. `required` elements failing is a contract VIOLATION (the query stops and
# the user is alerted); non-required ones only feed fingerprint drift.
UI_CONTRACT_ELEMENTS = (
    {'name': 'search_box', 'required': True, 'description': 'the "Describe the job you want" textbox'},
    {'name': 'results_container', 'required': True, 'description': 'div[componentkey="SearchResultsMainContent"]'},
    {'name': 'job_cards', 'required': True, 'description': 'div[componentkey^="job-card-component-ref-"] cards'},
    {'name': 'chip_row', 'required': True, 'description': 'the filter chip row'},
    {'name': 'location_pin', 'required': True, 'description': 'the location chip / pin'},
    {'name': 'pagination', 'required': False, 'description': 'the 1 / 2 / 3 / Next footer'},
)

# Substrings that mean LinkedIn is challenging us rather than that the markup moved. Checked FIRST
# and handled oppositely: a changed selector may be retried, a challenge must NEVER be — pushing
# through a block converts a soft signal into a confirmed evasion pattern.
UI_BLOCK_SIGNATURES = (
    'captcha',
    'unusual activity',
    'verify your identity',
    "let's do a quick security check",
    'security verification',
    'sign in to continue',
    'please sign in',
    'you have been blocked',
    'access to this page has been denied',
)

# Only these chips are STRUCTURAL -- part of the page's shape. The rest of the row is LinkedIn's
# per-query topical suggestions (Gen AI, LLM, AWS, Computer Vision, AI/ML, Analytics...), which
# legitimately change with every query. Fingerprinting the whole row made drift fire on ordinary
# query-to-query variation, and a warning that fires on success trains the reader to ignore it.
#
# A chip is also matched by its CHOSEN value, since choosing one relabels it ("Date posted" ->
# "Past week", "Experience level" -> "Senior").
#
# 'In my network' is deliberately absent: LinkedIn shows it on some searches and not others, even
# within one run (gone on one query, back on the next, 2026-09-28), and it flapped in 5 of the 12
# logged runs 2026-09-21..28. Each flap raised a drift alert about nothing. 'Under 10 applicants'
# is absent for the same reason: shown only when the result set has such jobs, it went on one
# region and came back on the next in the runs of 2026-10-14, 10-18 and 10-19.
#
# The fingerprint stores the chip, never its chosen value: UI_CHIP_CHOSEN_VALUES folds "Past week"
# back to "Date posted". Stored as displayed, a page whose filters had not been set (2026-10-02)
# rewrote the fingerprint to the unchosen labels, and the next healthy run (2026-10-05) reported
# "new chips ['Past week', 'Senior']; chips gone ['Date posted', 'Experience level']" -- a filter
# state, which check_filters_applied already judges, read as a change to the page.
UI_CHIP_CHOSEN_VALUES: dict[str, tuple[str, ...]] = {
    'Date posted': ('Past month', 'Past week', 'Past 24 hours'),
    'Experience level': ('Entry-level', 'Senior', 'Manager', 'Director', 'Executive'),
}
UI_STRUCTURAL_CHIPS = (
    'Jobs', 'Date posted', 'Experience level', 'Employment type', 'Company',
    'Easy Apply',
    *(value for values in UI_CHIP_CHOSEN_VALUES.values() for value in values),
)

# Where the last-known-good page shape is remembered, so a change is noticed the run it happens
# rather than months later. Lives in run_dir (gitignored, machine-local run state).
UI_FINGERPRINT_FILENAME = 'ui_fingerprint.yaml'

# --- Yield alerting --------------------------------------------------------------------------
#
# A saturated run and a healthy run looked identical to the user: silence. Aug 15-18 produced 4, 4,
# 2 and 1 new jobs from ~300 listings each with no signal that anything was wrong. These thresholds
# would have fired on all four and stayed quiet on Aug 14 (26 new).
SATURATION_MIN_NEW_RATIO = 0.05   # share of DISTINCT listings never seen before
SATURATION_MIN_NEW_JOBS = 3       # ...or this many new jobs outright, whichever is kinder
# Two regions returning near-identical id sets means the region axis is dead (Aug 18 scored ~1.0).
REGION_OVERLAP_ALERT_THRESHOLD = 0.5


# Playwright MCP tools removed from the scraper's context.
#
# `allowed_tools` does NOT do this: it only auto-grants permission, and under
# permission_mode='bypassPermissions' permission is already granted, so it is inert (measured:
# with allowed_tools set to 4 tools the model still saw all 24). `disallowed_tools` is the only
# option that removes a tool from the model's context.
#
# This list is deliberately conservative. Scraping is NOT a deterministic problem — see the
# "Scrape Job Postings" use case in docs/requirements.md — so anything the model might need to get past a
# changing page, a consent dialog, a login wall, or a bot check stays available. Measured on a
# live LinkedIn search-results page:
#   - browser_evaluate is REQUIRED: scrolling the inner results container lazy-loads more
#     listings (7 -> 10, +43%). Body-level PageDown reveals nothing, so evaluate is the only
#     working scroll. Removing it silently cuts discovery.
#   - browser_click is REQUIRED: the filter chips (location, date posted, experience level) are
#     clicked to apply a search's filters. Nothing in the RESULTS LIST is ever clicked — the only
#     real <button> in a result card is Dismiss (see docs/requirements.md, Account safety).
#   - Kept for obstacle handling even though unused in the happy path: fill_form, type, hover,
#     select_option, handle_dialog, console_messages.
#   - Kept for diagnosing and working around a changed or hostile page: take_screenshot (the
#     only way to SEE a block page, CAPTCHA, or consent overlay that the a11y tree renders
#     uninformatively), find, press_key. These cost turns when the model over-uses them, but
#     the cost of not having them is a silent zero-listing run.
# Removed below: tools with no role in reading a results list, plus run_code_unsafe, which is
# fully covered by browser_evaluate.
SCRAPER_DISALLOWED_BROWSER_TOOLS = [
    'mcp__playwright__browser_file_upload',
    'mcp__playwright__browser_drag',
    'mcp__playwright__browser_drop',
    'mcp__playwright__browser_resize',
    'mcp__playwright__browser_tabs',
    'mcp__playwright__browser_network_request',
    'mcp__playwright__browser_network_requests',
    'mcp__playwright__browser_navigate_back',
    'mcp__playwright__browser_close',
    'mcp__playwright__browser_run_code_unsafe',
    # 2026-11-06, @playwright/mcp 0.0.84: every one of 16 calls in a run sent maxResults and a
    # filename but neither `text` nor `regex`, and failed (0-3 correct calls per run on 0.0.83).
    # Discovery never needed it: the harvest is one browser_evaluate.
    'mcp__playwright__browser_find',
]
# Never remove these — measured as load-bearing for discovery (guarded by a unit test).
SCRAPER_REQUIRED_BROWSER_TOOLS = [
    'mcp__playwright__browser_navigate',
    'mcp__playwright__browser_snapshot',
    'mcp__playwright__browser_click',
    'mcp__playwright__browser_wait_for',
    'mcp__playwright__browser_evaluate',
]

# Stage model + route selection.
#
# One const per pipeline stage, following the shared naming pattern
# [<provider_prefix>_]MODEL_NAME_<desc>. The family prefix of the const this points at
# IS the route selector — there is deliberately no separate *_PROVIDER-style string
# knob any more (two encodings of one decision drift apart; the family prefix already
# carries the routing, and models.route_for() dispatches on it):
#   OPENROUTER_*  -> OpenRouter chat API via the MCP server (:8006), then Anthropic fallback
#   ANTHROPIC_*   -> the Anthropic SDK directly
#   OLLAMA_*      -> the local Ollama MCP server (:8002)
# Repoint a const at a different family to change the route; repoint it within a family
# to change only the model.

# The dated snapshot published 2026-12-14 (was -1017 until 2026-12-15); the undated id is the earlier 2026-09 release.
OPENROUTER_MODEL_NAME_DEEPSEEK_V41_FLASH = 'deepseek/deepseek-v4.1-flash-1214'
# Every single-turn OpenRouter call (and the extract loop) runs on this model, served on the
# endpoint endpoint_pin.py chooses per run. It replaced the shared glm-5.3-flash default on
# 2026-10-18, after four glm hangs each burned a full call timeout on 2026-10-16.
MODEL_NAME_SINGLE_TURN = OPENROUTER_MODEL_NAME_DEEPSEEK_V41_FLASH
# Endpoint choice for MODEL_NAME_SINGLE_TURN (user's rule, 2026-10-18): over the usable endpoints,
# drop this share with the lowest measured tok/s and this share with the highest price at the
# single-turn token mix, then pin the cheapest left. The mix is this many completion tokens per
# prompt token, measured on Stage 2 extraction 2026-10-16 (126,243 prompt / 51,981 completion).
SINGLE_TURN_DROP_SLOWEST_SHARE = 1 / 3
SINGLE_TURN_DROP_PRICIEST_SHARE = 1 / 3
# Endpoints named after the chosen one on the run's `Single-turn pin` log line.
SINGLE_TURN_LOG_RUNNERS_UP = 2
SINGLE_TURN_COMPLETION_TOKENS_PER_PROMPT_TOKEN = 0.4
# A single-turn call (and the short extract loop) opens with no prior conversation, so none of its
# prompt tokens are cache reads: the ranking prices it on the prompt rate alone. Named rather than
# passed as a bare 0.0 so the mix the pin ranks by sits visibly next to the scraper's 0.94.
SINGLE_TURN_CACHED_PROMPT_SHARE = 0.0
# Same floor and reasoning as SCRAPER_MIN_BITS_PER_WEIGHT: never a 4-bit quantization nobody chose.
SINGLE_TURN_MIN_BITS_PER_WEIGHT = 8
MODEL_NAME_QUERY = MODEL_NAME_SINGLE_TURN
MODEL_NAME_COMPANY_MATCH = MODEL_NAME_SINGLE_TURN
# Applied Organization records and Search Organization (2026-11-19): the related organizations a
# web search names, and the Stage 2 org-database search, each one forced function call.
MODEL_NAME_RELATED_ORGANIZATIONS = MODEL_NAME_SINGLE_TURN
MODEL_NAME_ORGANIZATION_SEARCH = MODEL_NAME_SINGLE_TURN
# Decide Company Overlap (Stage 1): is a card's company, whose name only overlaps a listed one, that
# organization? Chosen from scripts/compare_company_overlap_models.py.
MODEL_NAME_COMPANY_OVERLAP = MODEL_NAME_SINGLE_TURN
MODEL_NAME_WEB_SEARCH = MODEL_NAME_SINGLE_TURN   # only issues the tool server's web_search call
MODEL_NAME_COMPANY_IDENTITY = MODEL_NAME_SINGLE_TURN
MODEL_NAME_RATING = MODEL_NAME_SINGLE_TURN
# Asked in order when the MODEL_NAME_RATING call fails or its reply is not a usable rating: a
# different model rather than the same one again, which is why every entry must differ from
# MODEL_NAME_RATING (a test enforces that, along with distinctness and the route). Flash-tier
# OpenRouter models, so a fallback rating costs about what a normal one does — and an OpenRouter
# outage fails all of them. Empty turns the fallback off.
# This list lost its DeepSeek entry on 2026-10-19: it used to point at
# OPENROUTER_MODEL_NAME_SCRAPER, and when that const moved to the same snapshot the rating tier
# already runs on, the entry stopped being a different model at all. Since 2026-12-27 the shared
# OpenRouter default is also that DeepSeek snapshot, so the fallback is pinned to the GLM id below
# rather than imported from utils — a genuinely different vendor/model when the primary fails.
# Rating models that answer as JSON in the reply text (RATING_JSON_INSTRUCTIONS) instead of a forced
# submit_rating call. A GLM-only problem (2026-11-12, scripts/replay_forced_tool_ab.py): asked as a
# function call, glm-5.3-flash timed out at LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS on 3 of 10 saved rater
# inputs, and on none in text; DeepSeek answered all 240 of its asks in either form. Why is not yet
# known (docs/requirements.md, Known open issues). Named by its own id; it was the default until 2026-12-27.
OPENROUTER_MODEL_NAME_GLM_53_FLASH = 'z-ai/glm-5.3-flash'
MODEL_NAME_RATING_FALLBACKS = (OPENROUTER_MODEL_NAME_GLM_53_FLASH,)
MODEL_NAME_RATING_TEXT_REPLY = (OPENROUTER_MODEL_NAME_GLM_53_FLASH,)
# Run-scoped override for the PRIMARY rating model (CLI --rating-model, agent.py). None
# keeps MODEL_NAME_RATING. The fallback chain is deliberately unchanged: a test run of a
# new rater still falls back to the proven chain, and `rated_by` in the trace names which
# model actually answered, so the test is auditable per job. The override value routes
# like any model value (models.route_for) — an `mlx-lm-server:<org>/<repo>` name rides
# the local Ollama MCP server (:8002) to the mlx-lm sidecar; see docs/architecture.md.
RATING_MODEL_OVERRIDE: str | None = None
# Run-scoped local model asked every single-turn remote question too (CLI --shadow-model, shadow.py).
# None = off. Its answers are recorded and never read by the pipeline.
SHADOW_MODEL: str | None = None
# Reading amounts out of a compensation phrase is a PARSE, not a judgement — the deterministic
# tiers in salary.py answer all but a few strings, and this only sees what they could not read.
# Flash tier for that reason, and cached per string so a phrase is parsed once, ever.
MODEL_NAME_SALARY = MODEL_NAME_SINGLE_TURN
# Estimating a pay range for a posting that states none is a JUDGEMENT about the job, so the
# intelligence tier. Reached only for a job about to be notified whose salary reading is `absent`,
# once per job, then cached. It gates nothing: the answer is shown as a labelled estimate.
MODEL_NAME_SALARY_ESTIMATE = MODEL_NAME_SINGLE_TURN
MODEL_NAME_PAGE_FETCH = MODEL_NAME_SINGLE_TURN   # issues the web_fetch call (linkedin_exa)
# Applied-job PDF metadata and Downloads PDF categorization, both text only (a scan is OCRed locally
# first). On the single-turn model since 2026-12-16 (the user: Haiku is no longer a primary);
# ANTHROPIC_MODEL_NAME_LOW answers only when this call fails.
MODEL_NAME_APPLIED_JOB_METADATA = MODEL_NAME_SINGLE_TURN
MODEL_NAME_PDF_CATEGORIZE = MODEL_NAME_SINGLE_TURN
# Judges a LinkedIn job-page section nobody has classified yet: keep or remove. A judgement, so the
# intelligence tier; called only for a section signature never seen before, then cached for good.
MODEL_NAME_PAGE_SECTIONS = MODEL_NAME_SINGLE_TURN
# Stage 1b scraping is the one place DeepSeek wins (implicit caching, no cache-write fee;
# measured 9.3x cheaper than Haiku 4.5 on one live search — $0.0283 vs $0.4330 — because
# OPENROUTER_MODEL_NAME_SCRAPER caches implicitly at ~88% and cache writes were 42% of
# the Haiku bill). 2026-10-19: replaying 26 DeepSeek-era runs' token counts at Haiku 5.5 prices
# ($0.10/$0.50 per M, 5x above 100K-token prompts) gives $0.38-1.90 a run vs $0.34 actual
# (typical run ~$0.14), so DeepSeek still wins on a typical run; Haiku 5.5 only beats the bad-endpoint
# outliers. Do NOT repoint it at the intelligence default. The reason is NOT the old glm-5.2
# measurement ($0.1932/M cache-read, ~2x Haiku's rate) — that model is no longer the default.
# The scraper is ~95-98% cache reads and ranks its endpoints at an 8-bpw floor, and at that
# floor the cheapest glm-5.3-flash endpoint costs MORE than the DeepSeek pin (2026-10-19:
# $0.194 vs $0.068 a run on the median run's mix). deepseek-v4-pro and qwen3.8-max are out
# for the same price reason. The win is specific to the flash tier. Pointing it at
# an ANTHROPIC_MODEL_NAME_* const instead routes Stage 1b through the original
# ClaudeSDKClient scraper, kept intact as the rollback path.
# 2026-11-25, the user's choice: Stage 1b runs on a local model, qwen3.6:35b-mlx (Ollama MLX,
# nvfp4, 35B total / 3B active), at $0. Offline it made a valid, safe call on 6 of 6 turns on saved
# search pages once snapshots were pruned to 'cards' (scripts/compare_scraper_models_offline.py;
# unpruned it timed out on the page turn). Not yet measured on a live query. What the local model
# cannot do falls to SCRAPER_REMOTE_MODEL below, not to the Anthropic scraper.
MODEL_NAME_SCRAPER_LOCAL_QWEN3_6 = 'qwen3.6:35b-mlx'
MODEL_NAME_SCRAPER_LOCAL_QWEN4 = 'qwen4:35b-a3b-nvfp4'
MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH = 'deepseek/deepseek-v4.1-flash-1214'
# The user's decision (2026-12-21, after the comparison in docs/requirements.md, Scrape Job Postings): Stage 1b
# stays on the remote DeepSeek, about 20 min against qwen4's 43-50, for about $0.08 a run. Do not switch it back
# to the local model without the user asking.
MODEL_NAME_SCRAPER = MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH
# The OpenRouter scraper a local MODEL_NAME_SCRAPER hands over to: for the whole run when the local
# model is not available at run start (Preflight Local Model), and for each query the local loop
# failed. Its reasons are the DeepSeek paragraph above (~$0.06 per query, against Haiku's fallback).
SCRAPER_REMOTE_MODEL = MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH
# The local model a salary string goes to when MODEL_NAME_SALARY's call fails (the user's choice,
# 2026-12-04: remote first, local fallback). The run uses one local model (the user's rule,
# 2026-12-11): the Stage 1b model, which Stage 2 finds still loaded. A fallback is always a different
# model from its primary (the user's rule, 2026-12-11). A local --scraper-model
# (SCRAPER_MODEL_OVERRIDE) replaces it for that run (salary.salary_local_fallback_model).
# Pinned to the local model itself, not MODEL_NAME_SCRAPER, so a remote scraper never makes the fallback
# equal to MODEL_NAME_SALARY.
MODEL_NAME_SALARY_LOCAL_FALLBACK = MODEL_NAME_SCRAPER_LOCAL_QWEN4
# Choose Model Per Task (the user, 2026-12-16): every task has a remote option and a local option, and
# --local / --remote pick one per task for a run (model_roles.py). The local option of every text task is
# the run's one local model (the user's rule, 2026-12-11); the remote option is the task's own constant.
MODEL_NAME_LOCAL_OPTION = MODEL_NAME_SCRAPER_LOCAL_QWEN4
MODEL_NAME_REMOTE_OPTION = MODEL_NAME_SINGLE_TURN
# The extraction loop is a short tool-calling conversation. On the local qwen4 for the next run (the user,
# 2026-12-26); before that it was MODEL_NAME_SINGLE_TURN.
MODEL_NAME_EXTRACTOR = MODEL_NAME_LOCAL_OPTION
# Tasks that used to ride chat_openrouter's default model, named so each can be switched on its own.
MODEL_NAME_LOCATION_CLASSIFY = MODEL_NAME_SINGLE_TURN   # location.py: geography of a location string
MODEL_NAME_LOCATION_GUESS = MODEL_NAME_SINGLE_TURN      # agent.py: would the user live in a country not listed
MODEL_NAME_REFERENCE_SUMMARY = MODEL_NAME_SINGLE_TURN   # agent.py: the ideal-role profile, first in its chain
# How the startup log (Log Models In Use) describes a local model: runtime, parameters and quantization.
# A tag not listed here is logged as such, never guessed.
LOCAL_MODEL_DESCRIPTIONS = {
    'qwen4:35b-a3b-nvfp4': 'Ollama, 35B total / 3B active MoE, nvfp4',
    'qwen3.6:35b-mlx': 'Ollama MLX, 35B total / 3B active MoE, nvfp4',
    'qwen3.5:9b-q8_0': 'Ollama, 9B, q8_0, vision',
    'granite4.1:3b': 'Ollama, 3B',
}
# Run-scoped override for MODEL_NAME_SCRAPER (CLI --scraper-model, scripts/compare_scraper_models.py).
# None keeps MODEL_NAME_SCRAPER. A local Ollama tag runs the same function-calling loop through
# tools_llm_local instead of OpenRouter (2026-11-24, to compare local models on Stage 1b, the
# costliest stage at ~$0.23 of a run). The mlx sidecar has no tool calling, so those names are refused.
SCRAPER_MODEL_OVERRIDE: str | None = None
# Context window asked of Ollama for a local scraper model. Ollama's default window is a few
# thousand tokens, and it drops the oldest messages of a longer prompt without an error: on
# 2026-11-24 Nex-N2.5-mini's 336K-char conversation lost its user message that way and failed in the
# chat template ("No user query found"). It must not exceed tools_llm_local's cap for the model
# (context_cap_tokens_by_model in its config.yaml), which cuts the window without an error: on
# 2026-11-27 131,072 was asked, 32,768 was given, and the guard below checked against the former.
# The user's choice 2026-11-30, with a cap override for MODEL_NAME_SCRAPER there. The page-result
# window below keeps a conversation far inside it; one that outgrows it still stops with an error.
SCRAPER_LOCAL_NUM_CTX = 65_536
# Characters per token assumed when checking a local scraper prompt against SCRAPER_LOCAL_NUM_CTX
# before sending it. Measured 2026-11-24/25: ~2.6 chars/token on a late Nex conversation, ~3.2 on
# snapshot-like rows with gpt-oss:20b; set below both so the check stops early, never late.
SCRAPER_LOCAL_CHARS_PER_TOKEN = 2.4
# After a local turn, a prompt that filled this share of SCRAPER_LOCAL_NUM_CTX (Ollama's own
# prompt_eval_count, the whole prompt including its reused prefix) may already have been cut: stop.
SCRAPER_LOCAL_CONTEXT_FULL_SHARE = 0.95
# Page results kept whole in a scraper conversation: the newest N browser-tool results of at least
# SCRAPER_PAGE_RESULT_MIN_CHARS; each older one is replaced by a short stub saying what it was and
# that its refs are stale (elide_superseded_page_results). Without it every snapshot stays: the
# baseline query of 2026-11-24 averaged ~93K prompt tokens per turn (8.4M over 90). Every harvest is
# read by code from the live page, so an old snapshot is only the model's memory of a page that has
# since changed. Eliding the result just before the newest costs the local route almost nothing:
# Ollama reuses the prompt up to the first changed message, which is near the end (measured
# 2026-11-25: a repeated 31K-token prompt re-evaluated in 0.0 s on gpt-oss:20b). None keeps every
# result: the OpenRouter route, whose history is ~97% cheap cache reads, is unchanged until measured.
SCRAPER_LOCAL_PAGE_RESULTS_KEPT: int | None = 1
SCRAPER_OPENROUTER_PAGE_RESULTS_KEPT: int | None = None
# A browser-tool result at least this long is a page read (a snapshot, or a navigate/click that
# returns the page) and falls under the window above; shorter results (errors, a click's "done")
# stay, since they are the model's record of what it tried.
SCRAPER_PAGE_RESULT_MIN_CHARS = 2_000
# The start of an elided page result kept in its stub (the URL and page title lead it), so the
# model still knows which page it was on at that step.
SCRAPER_ELIDED_RESULT_HEAD_CHARS = 300
# Ollama answers HTTP 500 "error parsing tool call" when a model writes text into a tool call
# (gpt-oss:20b, 2026-11-24, turn 6). The turn is asked again this many times, with a note on what
# went wrong appended to that one request only, so the conversation and its cached prefix stay as they were.
SCRAPER_LOCAL_TOOL_CALL_PARSE_RETRIES = 2
# Replaces max_turns for the OpenRouter loop. A healthy search measured 26 iterations; this is sized
# for two regions plus recovery, with headroom, because starvation is silent (see Search coverage).
SCRAPER_OPENROUTER_MAX_ITERATIONS = 90
# One OpenRouter endpoint serves every scraper call of a run (2026-09-24). Within the server's bpw
# pin, OpenRouter otherwise spreads a conversation across ~16 fp8 providers weighted by price, and
# their CACHE-READ prices for this model spanned 0.0017-0.07 $/M: identical runs cost $0.05 or
# $1.59 on the luck of the draw. Endpoints are ranked by the effective price of the scraper's own
# token mix, measured over the runs of 2026-09-11..24: this share of prompt tokens were cache
# reads, and this many completion tokens were generated per prompt token.
SCRAPER_CACHED_PROMPT_SHARE = 0.94
SCRAPER_COMPLETION_TOKENS_PER_PROMPT_TOKEN = 0.002
# Moves to the next-cheapest endpoint after a provider-side failure, per run, before the scraper
# gives up on OpenRouter and falls back to the Anthropic scraper. Raised from 2 (2026-09-29) once
# the candidate list stopped being one endpoint long: a 429 now walks down the ranked list.
SCRAPER_PROVIDER_MAX_SWITCHES = 4
# An endpoint that answers but cannot do the job is dropped like one that refuses. On 2026-10-02 a
# 429 moved the run to open-inference/fp8, where the model re-announced "let me examine the current
# page state" turn after turn, wrote ~1,600 completion tokens per turn (StreamLake ~125, Morph ~230
# over 2026-09-21..10-05), took minutes per turn and timed out three times. Nothing counted that as
# a failure, so the run stayed there 6.5 hours: three queries hit the iteration cap with 0 listings.
# Once an endpoint has served the first number of turns in a pass, averaging more than the second in
# completion tokens per turn switches the run off it.
SCRAPER_VERBOSE_MIN_ITERATIONS = 8
SCRAPER_MAX_COMPLETION_TOKENS_PER_ITERATION = 800
# The scraper's endpoint ranking also demotes the slowest share by measured throughput, so the pin
# cannot land on an endpoint that is cheap only because it is slow. Added 2026-10-19, when the
# cheapest >=8-bpw endpoints for the candidate models ran at 13 and 23 tok/s (5.8 s and 15.1 s
# latency) — rank_endpoints had no speed filter at all, and switch() only fires on FAILURE, never on
# slowness, so such a pin would have been served for a whole run. A quarter is enough to move the
# head off the outliers while leaving the rest of the ranked list as fallbacks; the cut is taken over
# the endpoints with measured throughput only, and those demoted stay on the list, last.
SCRAPER_DROP_SLOWEST_SHARE = 1 / 4
# Spend ceiling for the Anthropic scraper fallback, per run. The fallback bills Haiku prices on the
# same ~13M-token scrape the OpenRouter path runs for cents: on 2026-09-28, at Haiku 4.5 prices, it
# cost ~$4.96 of a $5.30 run (roughly two queries' worth at the cap). Haiku 5.5 would replay that
# run at ~$0.57-2.84 (2026-10-19), so the cap now covers more of a run; kept as the guard against a
# silent multi-dollar one. Past this, the remaining queries are skipped and reported (a
# `scrape_budget` alert) — a thinner run is preferable.
SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD = 1.50
# Lowest bits-per-weight an endpoint may serve the scraper model at. The scraper used to accept only
# the tool server's DEFAULT precision; when that default became bf16 (~2026-09-27) exactly one
# endpoint (morph/bf16) qualified, so one 429 on 2026-09-27 and 2026-09-28 left nowhere to switch and
# dropped Stage 1b to the Anthropic scraper, while 10+ fp8 endpoints were up. Deliberately no
# default: a scraper model without an entry here fails fast, before any LinkedIn traffic, rather
# than silently accepting 4-bit quality.
SCRAPER_MIN_BITS_PER_WEIGHT: dict[str, int] = {
    'deepseek/deepseek-v4.1-flash-1214': 8,
}
# A query whose effective $/M prompt tokens exceeds the chosen endpoint's estimate by this factor
# raises a run alert: the week this pin fixes cost ~$5-7 extra with nothing flagging it.
SCRAPER_COST_ALERT_FACTOR = 3
# Per tool result. A LinkedIn a11y snapshot is far larger than anything the scraper needs to reason
# about, and uncached every byte is re-billed on every later iteration.
SCRAPER_TOOL_RESULT_MAX_CHARS = 30_000
# browser_find, split out from the cap above (2026-09-24). Unlike a full snapshot it returns only
# the matches the model asked for, so what it cut was signal: it went over the shared cap 13 times
# across all logged runs, by a few hundred chars up to ~26K. Sized above the largest one measured
# (70,129 on 2026-10-12, the first find after the location chip opens; the job detail pane is
# dropped from it as from a snapshot).
SCRAPER_FIND_RESULT_MAX_CHARS = 75_000
# TEMPORARY diagnostic (2026-10-12): a browser_find result over SCRAPER_TOOL_RESULT_MAX_CHARS is
# saved raw to run_dir/find_captures/ so we can see what fills a 70K result. Stops after this many
# files. Remove it, and the directory, once the bulk is identified and pruned.
FIND_CAPTURE_MAX_FILES = 4
# browser_snapshot, split out from the shared cap (2026-09-30). A search-page snapshot is sent with
# the job detail pane removed (snapshot_prune.drop_job_detail_pane); what is left is the chip row
# and the full result-card list. Across 351 saved snapshots that measured ~51K median and ~56K max,
# so every card fits; exceeding this means the page's shape changed, which the WARNING should say.
SCRAPER_SNAPSHOT_RESULT_MAX_CHARS = 60_000
# The heading that anchors the job detail pane (the right-hand side of the search page: "About the
# job", "About the company", the company's posts feed) in an a11y snapshot. Stage 1b never reads a
# posting -- Stage 2 opens each job itself -- yet this pane was 184K of one 238K snapshot, and
# every one of 662 logged snapshot truncations (2026-09-21..30) came from snapshots it inflated.
SNAPSHOT_DETAIL_PANE_HEADING = 'heading "About the job"'
# A result card's top line in a snapshot: its accessible name concatenates the row text around the
# Dismiss control (see the scraper prompt). The pane removal must never take one of these with it.
SNAPSHOT_RESULT_CARD_RE = r'^- button ".* Dismiss .* job\b.*\[cursor=pointer\]'
# The results count ("99+ results") above the card list; also never inside the detail pane.
SNAPSHOT_RESULT_COUNT_RE = r'\b\d+\+? results?\b'
# Prune Search Snapshot levels (snapshot_prune.prune_search_snapshot; POC 2026-11-25, not wired in).
SNAPSHOT_PRUNE_LEVEL_CHROME = 'chrome'
SNAPSHOT_PRUNE_LEVEL_CARDS = 'cards'
SNAPSHOT_PRUNE_LEVEL_NO_CARDS = 'no_cards'
# What the scraper model is shown of every browser_snapshot, after the job detail pane is dropped
# (Prune Search Snapshot; None shows it whole). 'cards' (2026-11-25, the user's choice): navigation
# chrome dropped and each job card one line with no ref. Offline on saved search pages it cut a
# snapshot from ~43K to ~7K chars (~12.9K -> ~2.9K tokens) with every turn still valid, and no card
# can be clicked because none has a ref. Code harvests the cards from the live page either way.
# Applies to both routes; --scraper-snapshot-prune overrides it for one run.
SCRAPER_SNAPSHOT_PRUNE_LEVEL: str | None = SNAPSHOT_PRUNE_LEVEL_CARDS

# Audit configuration
AUDIT_OPUS_SAMPLE_SIZE = 2  # jobs sampled per un-surfaced pool for --audit-opus
# --job-ids replay: what a replay directory under run_dir/replays/ holds besides the saved postings.
REPLAY_NOTIFICATIONS_FILENAME = 'notifications.md'  # the messages a real run would have sent
REPLAY_SUMMARY_FILENAME = 'summary.tsv'               # one row per requested job: outcome and rating

# Measure Search Coverage (scripts/measure_search_coverage.py, run weekly by agent_meta1). LinkedIn's
# own job emails are the yardstick: a job LinkedIn emailed in a searched region that no run ever
# listed is a Stage 1 miss. The 2026-10-22 check, done once by hand, found 76 such jobs in two
# months; a replay that late mostly met closed postings, so the check runs on fresh emails.
# Harvest Alert Emails: a headless `claude -p` session holding only the Gmail read tools fetches
# the emails; code parses the job links out of the raw tool results. The model only fetches.
MODEL_NAME_COVERAGE_HARVEST = ANTHROPIC_MODEL_NAME_LOW
COVERAGE_HARVEST_MAX_BUDGET_USD = 1.0       # passed to `claude -p --max-budget-usd`; 16 emails cost $0.14 on 2026-11-25
COVERAGE_HARVEST_TIMEOUT_SECONDS = 900
# The claude.ai connectors load only from the user setting source, and in -p mode they can still be
# missing from a session's tool list when it starts (measured 2026-11-25: one of four sessions). A
# session whose init event lacks the Gmail tools is started again after a pause, this many times.
COVERAGE_HARVEST_ATTEMPTS = 3
COVERAGE_HARVEST_RETRY_WAIT_SECONDS = 15
COVERAGE_ALERT_SENDERS = ('jobs-noreply@linkedin.com', 'jobalerts-noreply@linkedin.com')
COVERAGE_GMAIL_SEARCH_PAGE_SIZE = 50        # the Gmail tool's maximum
COVERAGE_WINDOW_DAYS = 8                    # emails measured: received within this many days
# An email younger than this is left for the next check: the pipeline may simply not have run since.
COVERAGE_EMAIL_SETTLE_DAYS = 1
COVERAGE_INTERVAL_DAYS = 7                  # --if-due: skip when a check completed this recently
COVERAGE_REPLAY_MAX_JOBS = 25               # never-seen jobs replayed per check (~cents each)
COVERAGE_REPLAY_TIMEOUT_SECONDS = 3600
COVERAGE_NOTIFY_MIN_RATING = 4              # a replayed miss at or above this is one the User should have had
COVERAGE_EXIT_DEFERRED = 75                 # EX_TEMPFAIL: a job search run holds the lock; try again later

# Stage 2 (evaluation) configuration
EXTRACTOR_OPENROUTER_MAX_ITERATIONS = 10
# Send a submit_job_extract back to the model once when a cited field's <field>_quote is missing or
# not found in the page by regex, asking for the page's words or an empty field. Without it a
# missing quote costs a separate passage-finding call (evidence._find_missing_cited_passages; Hyra,
# 2026-10-28: 4,759 output tokens, 32 s) or a false rejection; with it the extract is verified by
# regex only (2026-10-29), as the conversation already holds the page. The first submit is kept if
# the second never arrives.
EXTRACT_RESUBMIT_UNGROUNDED = True
# Budget for the a11y snapshot on the FALLBACK path only (linkedin_page._read_snapshot, used when
# the DOM capture fails or the description is missing). The normal path sends de-cluttered text,
# measured 3-9K chars, and never needs a cut. One LinkedIn snapshot once lost 34,797 chars from
# its END, where a JD keeps compensation and work-authorization statements (2026-09-22), so the
# overflow is cut from the MIDDLE by truncate_reported_middle rather than from the tail.
EXTRACTOR_SNAPSHOT_MAX_CHARS = 80_000
# Share of a middle-truncated text kept as the head; the rest is the tail. Above half because a
# page's own structure is front-loaded and only the trailing facts need rescuing.
SNAPSHOT_HEAD_SHARE = 0.6
# The `salary` field's contract, defined ONCE and imported by both extract schemas
# (agent.EXTRACT_OUTPUT_SCHEMA and extract_openrouter's tool spec; the Anthropic agentic extractor
# and its tools_generic.submit_job_extract were removed on 2026-10-19).
# Two of those carried a "must stay in sync" comment and no test; the field itself carried no
# description at all, and a model handed back a rounded, one-ended range that reached the user
# (2026-09-22). Asking for the text verbatim is the courier-argument exception the Anti-fabrication
# NFR allows for submit_job_extract — which is why raw postings are now retained, so it is
# checkable rather than merely requested.
SALARY_FIELD_DESCRIPTION = (
    'Compensation exactly as the posting states it. Copy BOTH ends of a range, the currency and '
    'the period, e.g. "CA$208,580 - CA$273,770 per year" or "€700-€900/day". Never round a figure, '
    'never give only one end of a range the posting states in full, and never convert a currency. '
    'Put bonus/equity wording after the amounts. Leave empty ONLY when the page states no pay at all.'
)
# Shared by every extract schema, like SALARY_FIELD_DESCRIPTION. A language the posting SAYS the
# work is done in beats the one the location implies (Detect Likely Spoken Languages).
STATED_WORKING_LANGUAGE_FIELD_DESCRIPTION = (
    'The language(s) the posting SAYS the team or company works in, lowercase, e.g. "english" for '
    '"our working language is English" or "international English-speaking team". Leave empty '
    'unless the posting states it; never infer it from the location.'
)
# Off since 2026-10-29. Triage could only skip the rater at a score <= TRIAGE_THRESHOLD, and in 288
# ratings from 2026-10-20 to -29 it skipped none; skipping saves about $0.001 of rating per job,
# while the triage model (OLLAMA_MODEL_NAME_TRIAGE, a 3B model) broke its JSON on 2 of 10 jobs on
# 2026-10-28. To be turned back on with a stronger model, and then TRIAGE_THRESHOLD raised to 2.
TRIAGE_ENABLED = False
TRIAGE_THRESHOLD = 1  # skip the rating call when local triage scores <= this (clear low fits)
# A job whose Stage 2 evaluation errored is released for a later run at most this many times;
# past it the error is terminal, so one posting that always fails cannot be re-read every run.
EVAL_ERROR_MAX_RELEASES = 2
# Wait Out Tool Server Outage (2026-11-02): a failure to reach a local LLM tool server pauses the
# work and polls the server every TOOL_SERVER_WAIT_POLL_SECONDS, up to TOOL_SERVER_WAIT_MAX_SECONDS,
# before retrying it. The agent_meta1 daemon restarted :8006 2.3 minutes after it went down that day,
# so the cap allows for one health-check cycle and a restart. Each probe is a tools/list capped at
# TOOL_SERVER_PROBE_TIMEOUT_SECONDS.
TOOL_SERVER_WAIT_MAX_SECONDS = 600
TOOL_SERVER_WAIT_POLL_SECONDS = 15
TOOL_SERVER_PROBE_TIMEOUT_SECONDS = 10
# The Rating log line carries triage's reason only when the two scores differ by at least this.
TRIAGE_DISAGREEMENT_LOG_MIN = 2
# That reason on the job's Rating line, cut (with the cut reported) past this; a 360-char reason
# made the line the longest of a job's (2026-10-14). The saved job file keeps all of it.
TRIAGE_REASON_LOG_MAX_CHARS = 140
# What the reference-summary prompt ASKS the model for. A model given a length instruction
# routinely ignores it — ask for n and ~1.5n comes back — so this is the ask, not the enforcement.
REFERENCE_SUMMARY_MAX_CHARS = 2500
# The result is accepted as written up to here — 2n, the observed overshoot ceiling. Nothing is
# ever CUT: see build_reference_summary(). A silently shortened profile calibrates every rating in
# the run against a profile that lost its last section (2026-10-13: the tail cut took out the
# location and compensation sections the prompt had explicitly asked for).
REFERENCE_SUMMARY_LIMIT_CHARS = 2 * REFERENCE_SUMMARY_MAX_CHARS
# Share of an over-long response the model is asked to re-summarize itself down to.
REFERENCE_SUMMARY_RETRY_SHARE = 0.4
# No output-token cap is set anywhere, deliberately. There used to be LLM_JSON_MAX_TOKENS = 3000,
# which no call site ever chose — all eight inherited it as a default argument — against models
# that allow 131,072 completion tokens (glm-5.3-flash) with no server-side clamp. Every one of the
# 13 truncations across 2026-09-01..03 was `completion_tokens: 3000` exactly and survived a model
# change, and each cost double: the wasted reasoning tokens plus the Anthropic fallback that ran
# after them. If a ceiling is ever genuinely needed, pass `max_tokens` at the call site that needs
# it rather than reinstating a global default nobody reads.

# Browser toolchain (@playwright/mcp) — PINNED, never '@latest'.
#
# Both launch sites used `npx @playwright/mcp@latest`, re-resolved by npm on every run. npx had
# cached `@playwright/mcp: "^0.0.79"` under the key `@playwright/mcp@latest`, and `^0.0.79` on a
# 0.0.x version means EXACTLY 0.0.79 — so when upstream published 0.0.80 the cached tree stopped
# satisfying `latest` and npx halted the run at an interactive `Ok to proceed? (y)`. That is the
# startup path cron uses, where nothing can answer.
#
# The prompt was the symptom; the silent upgrade is the defect. This package is the tool surface
# the Stage 1b scraper drives a REAL logged-in LinkedIn account through, and the --snapshot-mode
# analysis in docs/requirements.md (Cost efficiency) is verified against one specific bundle. `@latest` could invalidate that
# with no commit — the same shape as the `mcp>=1.29` -> 2.0.0 re-resolution under Dependency pinning there.
#
# Upgrading is therefore a reviewable edit to this constant, prompted for by
# check_playwright_mcp_version() rather than taken automatically.
PLAYWRIGHT_MCP_VERSION = '0.0.88'
PLAYWRIGHT_MCP_PACKAGE = f'@playwright/mcp@{PLAYWRIGHT_MCP_VERSION}'
# Queried directly over HTTPS rather than via `npm view`, which shells out through the npm cache
# and can fail for reasons unrelated to the registry (a root-owned cache file, for one).
PLAYWRIGHT_MCP_REGISTRY_URL = 'https://registry.npmjs.org/@playwright/mcp/latest'
# Applied by requests to the connect AND the read separately, so this is a ~6s ceiling, not
# a 3s one; DNS resolution is bounded by neither. The measured cost against a healthy
# registry is ~0.25s. The call fails open, so a slow registry delays a run, never fails it.
PLAYWRIGHT_MCP_VERSION_CHECK_TIMEOUT_SECONDS = 3

# Exchange rates for the converted figure on the 💰 line. Frankfurter is free and keyless; `base`
# is passed as a query parameter and every row is `quote` units per one `base`. Fetched at most
# once a day and once per run, and it fails open: no rate means no conversion is shown.
FX_RATES_URL = 'https://api.frankfurter.dev/v2/rates'
FX_RATES_FETCH_TIMEOUT_SECONDS = 5
# How old a cached rate table may be and still be served when today's fetch fails. A week-old
# rate is still a fair "≈"; older than this, showing nothing is more honest.
FX_RATES_STALE_MAX_DAYS = 7

# Text budgets. A cap on text is a decision, so each one is named here, and every cut goes through
# text_budget.truncate_reported() so it is logged and marked rather than silent (2026-09-21: the
# PDF categorizer read only the first 3000 raw chars, whitespace included, and said nothing).
# Deterministic checks (regex gates) are never truncated at all: scanning the full text is free.
#
# Model-derived cap for PDF text sent to ANTHROPIC_MODEL_NAME_LOW, which since 2026-12-16 is the fallback behind
# MODEL_NAME_PDF_CATEGORIZE / MODEL_NAME_APPLIED_JOB_METADATA: a prompt too long for the primary fails there and
# reaches this window. Kept at the 200K-token window of
# the previous Haiku (4.5) on purpose, though Haiku 5.5's window is 1M tokens (2026-10-19): its
# price rises 5x per token once a prompt passes 100K tokens, and no PDF needs more. The
# chars-per-token figure is a deliberately low estimate for English prose, so the char cap errs
# toward fitting; the share leaves the rest of the window for the prompt scaffolding and output.
ANTHROPIC_MODEL_LOW_CONTEXT_TOKENS = 200_000
CHARS_PER_TOKEN_ESTIMATE = 3
PDF_PROMPT_CONTEXT_SHARE = 0.5
PDF_PROMPT_MAX_CHARS = int(ANTHROPIC_MODEL_LOW_CONTEXT_TOKENS * CHARS_PER_TOKEN_ESTIMATE * PDF_PROMPT_CONTEXT_SHARE)
# Per reference job, in the full reference block and the summarization prompt. Up to
# MAX_REFERENCE_JOBS of these are concatenated, so this budget is per job, not per prompt.
# Sized to keep a saved posting WHOLE: the largest of 153 applied-job PDFs is 18,858 chars once
# LinkedIn's furniture lines are stripped (2026-09-29). The old 3,000 kept page 1 (half of it
# Premium upsells and apply buttons) plus the description's opening, and cut responsibilities and
# requirements from all 20 references. The summary is cached by md5, so a bigger budget costs one
# summarization call per change to the reference set, not one per run. Nothing is cut at the
# sidebar's start: a saved page's text is two-column and interleaved, and in 11 of the newest 107
# PDFs posting text (one a salary range) sits AFTER the sidebar's first line.
REFERENCE_JOB_PROMPT_MAX_CHARS = 20_000
# Whole lines of LinkedIn UI in a saved job page, matched against a stripped line in full. Each
# recurred across the applied-job PDFs (2026-09-29) and says nothing about the job itself.
LINKEDIN_PDF_FURNITURE_LINE_PATTERNS = (
    # Premium upsells and account chrome
    r'CA\$0', r'for CA\$0', r'Start hiring for', r'Try Premium for', r'Unlock Premium', r'of Premium Page',
    r'Claim 1 free month', r'Get AI-powered advice on this job and more exclusive features with Premium\..*',
    r'Activate Premium for CA\$0', r'Job search smarter with Premium', r'.* and millions of other members use Premium',
    r'1-month free trial with 24/7 support\..*', r'Plus! Get insider access to live talks with industry leaders\.',
    r'Get personalized cover letter and resume tips', r'Message hiring managers with InMail',
    r'See jobs where you.d be a top applicant', r'Use AI to assess how you fit', r'Practice an interview',
    r'Show match details Tailor my resume Help me stand out',
    # Apply / tracker buttons and states
    r'(?:Easy )?Apply(?: Save)?', r'Save', r'Message', r'Follow', r'now', r'Application status',
    r'Application submitted', r'Take the next step in your job search', r'Did you finish applying\?',
    r'You.ll find this job under.*', r'Job moved toIn progressunderClicked', r'apply\.',
    r'Your profile was shared with the job poster\.Undo', r'People you can reach out to',
    r'No response insights available yet', r'Go to company site',
    r'Show all', r'Show more', r'Show less', r'Set alert for similar jobs', r'See more jobs like this',
    # Site footer
    r'Looking for talent\?', r'Post a job', r'About Accessibility Talent ?Solutions',
    r'Community Guidelines Careers Marketing Solutions', r'Privacy & Terms Ad Choices Advertising',
    r'Sales Solutions Mobile Small Business', r'Safety Center', r'LinkedIn Corporation © \d{4}',
    r'Questions\?', r'Visit our Help Center\.', r'Manage your account and privacy', r'Go to your Settings\.',
    r'Recommendation transparency', r'Learn more about Recommended Content\.', r'Select language',
    r'English \(English\)',
)
# The description shown to the blacklist confirmation call alongside company/location/title. Sized
# above the longest description measured, so in practice it is whole: the call runs only on an
# exact name hit, and more of the posting is what tells "Kohera" the AI lab from Kohera Health.
# Raised from 8,000 when the description became the posting's own text (2026-10-28): the longest of
# 252 retained postings is 24,803 chars.
BLACKLIST_CONTEXT_DESCRIPTION_MAX_CHARS = 32_000
# OpenAI-compatible function-calling APIs reject a tool description longer than this.
OPENROUTER_TOOL_DESCRIPTION_MAX_CHARS = 1024
# The scraper's report_blocked `what_happened` argument, echoed into logs and the audit.
SCRAPER_WHAT_HAPPENED_MAX_CHARS = 500
# Diagnostic excerpts of a response, error or command in log lines and exception messages.
LOG_SNIPPET_MAX_CHARS = 300
# A server reply or model content quoted in an exception (text_budget.quote_for_error). Over it the
# full text is logged once and the exception keeps the head and tail, the cut named.
ERROR_QUOTE_MAX_CHARS = 4000
# A job's title appears once per job in the run log, on its Extract line, cut to this; later lines
# for the job name it by id. LinkedIn titles run to 150+ chars of keyword stuffing.
LOG_TITLE_MAX_CHARS = 80
# The salary text shown on the 💰 line of a Telegram job-match message.
NOTIFICATION_SALARY_MAX_CHARS = 200
# An unparseable posting date shown verbatim on the 🗓 line of a Telegram job-match message.
NOTIFICATION_POSTED_MAX_CHARS = 80
# Leads the company in a job-match header when a recruiting agency posted it (2026-10-19). The
# header also names the hiring company when the posting does; no ⚠️ bullet repeats it (2026-10-28).
NOTIFICATION_RECRUITER_MARKER = '🧑‍💼 Recruiter:'
# Compensation sentences of the description handed to the salary classifier, and ONLY when the
# deterministic tiers found no figure in the salary field itself.
SALARY_CONTEXT_MAX_CHARS = 1500
# A converted amount is an approximation at a daily rate, so it is rounded to this many significant
# figures rather than to a fixed step: 148,312 a year and 112.9 an hour both stay readable.
SALARY_CONVERSION_SIGNIFICANT_FIGURES = 3
# The posting text handed to the pay estimator. Cut from the MIDDLE when it bites, since seniority
# and benefits wording sits at both ends of a job page.
SALARY_ESTIMATE_TEXT_MAX_CHARS = 12_000
# The estimator's one-line reason, kept in the saved job file (never in the Telegram message).
SALARY_ESTIMATE_BASIS_MAX_CHARS = 300
# An estimate whose top is more than this many times its bottom says nothing, and is dropped.
SALARY_ESTIMATE_MAX_SPREAD_RATIO = 3.0
# Off switch for the pay estimate. The currency conversion is switched by a preference instead.
SALARY_ESTIMATE_ENABLED = True
# A retained raw posting. Generous: the whole point is to be able to check an extracted figure
# against what the page said, and a capture that drops the compensation block answers nothing.
RAW_POSTING_MAX_CHARS = 200_000

# An annual figure whose top is under this is a typo in any currency a posting here uses, not a
# salary: LinkedIn's pill read '100 CAD/yr' on 2026-10-14. It is warned about, never altered.
SALARY_IMPLAUSIBLE_ANNUAL_FLOOR = 1_000
# Multipliers for the amount suffixes a posting writes instead of zeros ('60-75K', '€1.2M').
SALARY_THOUSAND_MULTIPLIER = 1_000
SALARY_MILLION_MULTIPLIER = 1_000_000
# A run of exactly this many digits after a '.' or ',' is a thousands separator, not a decimal:
# '208,580' and '392.000' are both whole amounts, '46.50' is not.
THOUSANDS_GROUP_DIGITS = 3

# run_dir/raw_postings/ retention. Long enough to investigate the current run and the one before
# it, short enough that a daily run does not accumulate. Read by nothing in the pipeline — the
# directory exists so an extracted figure can be checked against the page it came from.
RAW_POSTINGS_RETENTION_DAYS = 7
# The minimal archive written beside the full one (<site>-<job_id>.min.html and .min.pdf): the
# de-cluttered page with only these attributes kept, no icons and no buttons, readable without
# LinkedIn's stylesheet. ~23x smaller than the full archive (20 pages, 2026-10-29).
MINIMAL_ARCHIVE_KEEP_ATTRS = ('href', 'src', 'alt', 'colspan', 'rowspan')
# The PDF is printed by the Chromium headless shell Playwright installs (newest build matching the
# glob under PLAYWRIGHT_BROWSERS_PATH, else Playwright's default cache); none found skips the PDF.
PLAYWRIGHT_HEADLESS_SHELL_GLOB = 'chromium_headless_shell-*/*/chrome-headless-shell'
MINIMAL_ARCHIVE_PDF_TIMEOUT_SECONDS = 60

SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
# Waiting for a freshly launched @playwright/mcp to answer: this many polls, this far apart. A
# server that never answers raises rather than being handed back to fail later with no context.
PLAYWRIGHT_MCP_READY_POLL_ATTEMPTS = 30
PLAYWRIGHT_MCP_READY_POLL_INTERVAL_SECONDS = 1
# Stage 2 restarts a dead @playwright/mcp this many times per run, then stops and hands the
# unevaluated jobs back to the next run. On 2026-09-21 its node process died of a V8 heap OOM
# 1h38m in, and the 23 remaining jobs each failed in milliseconds and were lost to dedup.
PLAYWRIGHT_MAX_RESTARTS_PER_RUN = 1
# After a failed extract, Stage 2 probes the server's port this long to tell "the browser died"
# from "this page failed". The process exit alone is not enough: on 2026-09-28 the server dropped
# and the last 3 jobs all failed within 43 ms, before the exit was reaped, so each was written off
# as a bad page and lost to dedup.
PLAYWRIGHT_LIVENESS_PROBE_TIMEOUT_SECONDS = 2
# How long a server that stopped answering gets to exit on SIGTERM before it is killed.
PLAYWRIGHT_STOP_TIMEOUT_SECONDS = 10
# A live @playwright/mcp older than this is replaced at the next safe point: between two Stage 1b
# queries, between Stage 1b and 2, or between two Stage 2 jobs. It leaks V8 heap with age: 4 of the
# 6 runs of 2026-10-13..16 died of a node OOM 84-115 minutes into the process's life, and Stage 1b
# alone has run 90 minutes (2026-10-14), so one fixed recycle before Stage 2 does not cover it.
PLAYWRIGHT_RECYCLE_AGE_SECONDS = 45 * SECONDS_PER_MINUTE
# Timeout for the `ps` call that measures the server's process-tree memory, logged at each recycle.
PROCESS_RSS_PROBE_TIMEOUT_SECONDS = 5

# Run reporting
YIELD_HISTORY_RUNS_SHOWN = 5          # recent runs listed in the yield-history section of alerts
LISTING_ESTIMATE_HISTORY_RUNS = 10    # past runs whose per-query listing counts feed the median estimate
FAILED_QUERIES_NAMED_MAX = 3          # failed queries named in a partial-failure alert before "+N more"
CONSOLE_BANNER_WIDTH = 40
# Two cost figures closer than this are the same number printed twice; only a real gap is shown.
COST_DELTA_DISPLAY_TOLERANCE_USD = 1e-9
# --audit: a gate-killed job the strong rater scores at or above this is reported as a false negative.
AUDIT_FALSE_NEGATIVE_MIN_RATING = 3
# Guess Unbucketed Location: the model's reason, cut at a word boundary for a YAML comment and Telegram.
LOCATION_GUESS_REASON_MAX_CHARS = 150

# Stage 2 page read (linkedin_page.read_job_page)
EXTRACT_PAGE_RENDER_WAIT_SECONDS = 3  # the job description renders after navigation

# Stage 2 reading pace (2026-11-04): how long a page stays open, how often it is scrolled, and the
# pause between jobs are preferences (`pacing.*`, read through preferences.stage2_*), not
# constants here; see preferences.DEFAULT_PREFERENCES for the defaults and the reasoning.
# One scroll step, a little under one screen, of whichever element scrolls the most: the window, or a
# scrollable pane inside <main>. It only scrolls: no click, no event dispatch, no DOM write.
LINKEDIN_PAGE_SCROLL_JS = r'''() => {
  const root = document.scrollingElement || document.documentElement;
  let target = root;
  let room = root.scrollHeight - root.clientHeight;
  for (const el of document.querySelectorAll('main, main *')) {
    const extra = el.scrollHeight - el.clientHeight;
    if (extra > room && /(auto|scroll)/.test(getComputedStyle(el).overflowY)) { target = el; room = extra; }
  }
  const step = Math.round(window.innerHeight * (0.45 + Math.random() * 0.4));
  target.scrollBy({top: step, behavior: 'smooth'});
  return JSON.stringify({target: target === root ? 'page' : target.tagName.toLowerCase(), room: room,
                         top: Math.round(target.scrollTop)});
}'''

# Company identity (company_domain.py, 2026-10-19). Already-applied matching keys a company by its
# website domain and its parent organization, not its name alone: "NTT DATA Europe & Latam" was
# skipped as already applied on one query and queued on the next in the same run, because each
# listing asked a model afresh. The LinkedIn About page is read first (its Website field and its
# "Affiliated pages" Parent entry); a model is asked only for what that page does not state.
LINKEDIN_COMPANY_ABOUT_URL = 'https://www.linkedin.com/company/{slug}/about/'
LINKEDIN_COMPANY_URL = 'https://www.linkedin.com/company/{slug}/'
# The job page's header card badges, matched on their exact text (Read Job Page Header). Seen on
# 252 saved pages (2026-10-28): every one carried a workplace badge or an employment type.
LINKEDIN_WORKPLACE_BADGES = {'Remote': 'remote', 'Hybrid': 'hybrid', 'On-site': 'onsite'}
LINKEDIN_EMPLOYMENT_TYPES = ('Full-time', 'Part-time', 'Contract', 'Temporary', 'Internship', 'Volunteer', 'Other')
# A closed posting says one of these. Until 2026-10-28 only the first was checked: 13 of 252 saved
# pages said the second.
LINKEDIN_CLOSED_PHRASES = ('No longer accepting applications', 'Not currently accepting applications')
# The posting's own text is the page text between these two heading lines (linkedin_page.job_description).
# Both were on every one of 252 saved pages (2026-10-28). The company blurb after the second one
# ("we work across Europe") is not the job's, so no regex or rater reads it as the job's terms.
LINKEDIN_JOB_DESCRIPTION_HEADING = 'About the job'
LINKEDIN_COMPANY_SECTION_HEADING = 'About the company'
# The description's expand button, hidden from screen readers and left as two junk lines ("…",
# "more") at the end of 210 of 252 saved postings (2026-10-28). Matched on this text with
# aria-hidden, and only ever removed from code's copy of the page, never clicked.
LINKEDIN_EXPAND_BUTTON_TEXT = '… more'
# Before each About-page visit: a (min, max) range for the same reason as the scraper's delays.
# Visited once per company slug, ever, and only for a job headed for the paid rating call.
COMPANY_ABOUT_PAGE_DELAY_SECONDS = (3.0, 8.0)
COMPANY_ABOUT_PAGE_RENDER_WAIT_SECONDS = 3
# This many pages in a row that are not About pages means LinkedIn changed the page or the session
# is wrong, not that these companies are odd: stop visiting for the run and raise a health alert.
COMPANY_ABOUT_MAX_CONSECUTIVE_FAILURES = 3
# The About page is no longer read through the logged-in browser (2026-11-06): the runs of 11-04 and
# 11-05 both stopped within two minutes of Stage 2 on a Cloudflare block served on an About page.
# By default the public company page is read signed out instead (linkedin_signed_out); with
# `--job-and-company-pages-via signed-in-browser`, the company is identified by name. True restores the logged-in About
# page read on that setting.
COMPANY_ABOUT_PAGE_VIA_SIGNED_IN_BROWSER = False

# How Stage 2 reads a job page and a company page (--job-and-company-pages-via). Since 2026-11-07 the
# default is OpenRouter's web fetch tool with the Exa engine (linkedin_exa): our own signed-out GETs
# (linkedin_signed_out) were refused with a 429 after about 27 and then about 53 requests on 2026-11-06,
# however paced. Exa fetches from its own infrastructure, so nothing reaches LinkedIn from this machine.
LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER = 'exa-via-openrouter'
LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET = 'signed-out-http-get'
LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER = 'signed-in-browser'
LINKEDIN_PAGE_READERS = (LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER, LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET,
                         LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER)
LINKEDIN_PAGE_READER_DEFAULT = LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER
# The OpenRouter tool server's web_fetch (linkedin_exa). The model only issues the fetch call (OpenRouter has
# no fetch-only call); its reply is discarded. About $0.0012 a job page and $0.0015 a company page (2026-11-07).
PAGE_FETCH_ENGINE = 'exa'
PAGE_FETCH_ALLOWED_DOMAINS = ('linkedin.com',)
PAGE_FETCH_TIMEOUT_SECONDS = 180
# Exa answers "no content" (status 'incomplete') for a page now and then and serves it on a later try: 4 of
# 10 fetches on 2026-11-07, every one served within two retries 20 s apart. Only that answer is retried.
PAGE_FETCH_ATTEMPTS = 3
PAGE_FETCH_RETRY_DELAY_SECONDS = 20
PAGE_FETCH_RETRYABLE_MARKER = "status='incomplete'"
# Stage 2 reads a job page this many times before the job's extract fails (read_page_for_extract). The
# second read used to happen inside the extract fallback, out of sight of the extractor and the gates.
STAGE2_PAGE_READS = 2
LINKEDIN_SIGNED_OUT_FETCH_TIMEOUT_SECONDS = 30
# A desktop browser's ordinary request headers; without a browser User-Agent LinkedIn serves a stub.
LINKEDIN_SIGNED_OUT_HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) '
                   'Chrome/130.0 Safari/537.36'),
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
}
# LinkedIn refuses a visitor it is rate-limiting with 429, or with its own non-standard 999.
LINKEDIN_HTTP_STATUS_REFUSED = 999
LINKEDIN_SIGNED_OUT_BLOCK_STATUSES = frozenset({HTTPStatus.TOO_MANY_REQUESTS, LINKEDIN_HTTP_STATUS_REFUSED})
# Company pages are looked up in the Wayback Machine first (2026-11-06, the user's choice: read
# LinkedIn itself only when no archive has the page). archive.today, the user's first pick, did
# not answer this program: TCP connected and the TLS handshake never completed, on both archive.is
# and archive.ph, from Python and from curl, while the same site loads in Firefox and Chrome on the
# same machine (the user, 2026-11-06). So it refuses non-browser clients, not this network; using
# it would need a client it accepts. A copy older than COMPANY_PAGE_ARCHIVE_MAX_AGE_DAYS is not used: a
# Website or an affiliated page can change.
WAYBACK_AVAILABILITY_URL = 'https://archive.org/wayback/available'
# `id_` asks for the page as captured, without the Wayback toolbar or rewritten links.
WAYBACK_RAW_SNAPSHOT_URL = 'https://web.archive.org/web/{timestamp}id_/{url}'
WAYBACK_TIMESTAMP_FORMAT = '%Y%m%d%H%M%S'
WAYBACK_FETCH_TIMEOUT_SECONDS = 60
COMPANY_PAGE_ARCHIVE_MAX_AGE_DAYS = 365
# The archive is asked as the program it is, not as a browser. It answered 429 ("suspected
# abusive bot traffic") after ~6 quick requests sent with a browser User-Agent (2026-11-06).
WAYBACK_HEADERS = {'User-Agent': 'agentic-job-search/1.0 (personal job search; about one request a minute)'}
# A refusal in this set stops archive lookups for the rest of the run; LinkedIn is read instead.
WAYBACK_REFUSAL_STATUSES = frozenset({HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.FORBIDDEN})
# The archive answered 429 after ~5 requests within a few seconds (2026-11-06): its own gap.
COMPANY_PAGE_ARCHIVE_INTERVAL_SECONDS = (5.0, 8.0)
# How often the read-ahead (job_page_prefetch) looks for a newly queued job when it has none to read.
JOB_PAGE_PREFETCH_POLL_SECONDS = 2
# Reads the read-ahead runs at once, per reader. The signed-out reader scrapes LinkedIn from this
# machine and must stay one at a time behind linkedin_signed_out's pacer: a burst risks a ban on
# the network the account also uses. Raise it only knowingly (a test pins it).
JOB_PAGE_PREFETCH_SIGNED_OUT_CONCURRENCY = 1
# Exa fetches from its own servers, so LinkedIn sees no burst from here. One Stage 1b batch (up to
# 8 jobs per record_listings) goes out at once; the bound only keeps OpenRouter's rate limits away.
JOB_PAGE_PREFETCH_EXA_CONCURRENCY = 8
# A read-ahead Exa fetch with no content yet ("incomplete") is parked and asked again after these
# waits, one per retry, while other pages are read; after the last one the failure goes to Stage 2.
# Logs 2026-11-30..12-09: 62 of 345 first fetches had no content, and every one was served in the
# same run. The misses stick to a page (after one, the retry 20 s later missed again ~40% of the
# time, against 18% for a first try); all 7 pages that missed three tries within a minute were
# served 10-35 min later. So time, not repetition, gets the page.
JOB_PAGE_PREFETCH_RETRY_DELAYS_SECONDS = (60, 180, 600)
# A redirect to one of these means the page wants a signed-in member.
LINKEDIN_SIGNED_OUT_LOGIN_PATH_PREFIXES = ('/uas/login', '/login', '/authwall', '/checkpoint', '/signup')
# Check LinkedIn Session (2026-11-23): opened once per run before any search. A signed-in member
# stays on it, and a signed-out profile is redirected to one of the paths above.
LINKEDIN_SESSION_CHECK_URL = 'https://www.linkedin.com/feed/'
# Sign In to LinkedIn (scripts/sign_in_linkedin.py): the profile is opened only through Playwright, never a
# Chromium started by hand. Playwright's browser keeps cookies under a mock keychain, so a login saved by a
# hand-started browser is unreadable to the agent (2026-11-23).
LINKEDIN_SIGN_IN_COMMAND = 'uv run python scripts/sign_in_linkedin.py'
LINKEDIN_SIGN_IN_URL = 'https://www.linkedin.com/login'
LINKEDIN_SIGN_IN_POLL_SECONDS = 5
LINKEDIN_SIGN_IN_WAIT_MAX_SECONDS = 20 * SECONDS_PER_MINUTE
# Time left after the feed appears for the browser to write its cookies before it is closed.
LINKEDIN_SIGN_IN_SETTLE_SECONDS = 10
# Telegram's sendMessage limit. A longer message is sent in numbered parts (Send Pipeline Notification).
TELEGRAM_MESSAGE_MAX_CHARS = 4096
# Room kept in each part for its "(i/n) " label.
TELEGRAM_PART_LABEL_RESERVE_CHARS = 16
# NEEDS ATTENTION block (health_alert_block): the example detail shown for a group of alerts of one
# kind, and any other single alert. The full alerts are in the run and audit logs.
HEALTH_ALERT_DETAIL_MAX_CHARS = 200
HEALTH_ALERT_LINE_MAX_CHARS = 600
# Model lookups for the applied-job companies run together at load; one cheap call each, once ever.
COMPANY_IDENTITY_LOOKUP_CONCURRENCY = 8
# Applied Organization records (2026-11-19): bumped when a record's fields change; an older record
# is rebuilt (its `manual` entries kept). 2: slugs carry their source and how the page was found.
APPLIED_ORGANIZATION_SCHEMA_VERSION = 2
# Job pages read, per applied company no other way links to a LinkedIn page, to find its page from the
# jobs recommended there (Build Applied Organization Record).
APPLIED_RECOMMENDATION_PAGE_READS = 2
# Company pages read, from the results of one web search for an applied company's name, when neither its
# records nor its recommended jobs link it to a LinkedIn page (Build Applied Organization Record).
APPLIED_WEB_SEARCH_PAGE_CANDIDATES = 3
# A relative's name the model misspelled is taken from its cited result when the result spells it with at
# most this many letters changed, added or dropped (2026-11-20: "Maraavir S.A." for the filing's "Maravir
# S.A."), and only for a name at least APPLIED_RELATIVE_RESPELLING_MIN_CHARS long: a short name one
# letter away ("XO" / "XY") is another name, not a typo.
APPLIED_RELATIVE_RESPELLING_MAX_EDITS = 1
APPLIED_RELATIVE_RESPELLING_MIN_CHARS = 8
# The tool server's web_search (Search the Web): engine, results per search, and the wait for one.
WEB_SEARCH_ENGINE = 'exa'
WEB_SEARCH_MAX_RESULTS = 5
WEB_SEARCH_TIMEOUT_SECONDS = 180
# Search Organization: an option at or above this confidence (of 1..5) is "high"; exactly one
# high option decides, and "no match" is always one of the options.
ORGANIZATION_CONFIDENCE_MIN = 1
ORGANIZATION_CONFIDENCE_MAX = 5
ORGANIZATION_MATCH_HIGH_CONFIDENCE = 4
# Decide Company Overlap: an organization's names shown to the model (its own and the overlapping ones
# first), and the overlapping organizations asked about per card (complete overlaps first).
COMPANY_OVERLAP_MAX_LISTED_NAMES = 40
COMPANY_OVERLAP_MAX_RECORDS_PER_CARD = 3
# Hosts that serve many unrelated organizations' pages, so their domain identifies nobody and is
# never a company domain. GE Vernova's About page gave https://linktree.com/gevernova (2026-10-23);
# kept as its domain, any other company on a Linktree page would have "matched" it.
NON_COMPANY_DOMAINS = frozenset({
    'linktree.com', 'linktr.ee', 'beacons.ai', 'bio.link', 'carrd.co', 'wixsite.com',
    'bit.ly', 'lnkd.in', 't.co', 'tinyurl.com',
})

# LinkedIn job pages are read by CODE, not by the extractor model (2026-09-24). One read-only
# browser_evaluate serializes the DOM after LinkedIn's own scripts have run; code then removes the
# clutter and hands the model the text. Measured on three pages, the a11y snapshot the model used
# to read was 58K-171K chars, of which the description was ~15%; the rest was nav, upsells, the
# company's social posts and "More jobs" — other companies' listings WITH their salaries.
#
# Read-only: no DOM writes, no .click(), no dispatchEvent. Built without string or regex literals
# that could be escaped in transit (a `'<!'` literal came back as a SyntaxError in the POC).
# `chars` is the JS length, in UTF-16 units, so read_job_page can tell a capture cut in transit.
LINKEDIN_PAGE_CAPTURE_JS = r'''() => {
  const lt = String.fromCharCode(60), nl = String.fromCharCode(10);
  const doctype = document.doctype ? lt + '!DOCTYPE ' + document.doctype.name + '>' + nl : '';
  const html = doctype + document.documentElement.outerHTML;
  return {url: location.href, title: document.title, chars: html.length, html};
}'''
# Sections removed wherever they appear, matched against an element's OWN text from its start.
# Never by class name: LinkedIn's classes are hashed build output and change between deploys.
LINKEDIN_REMOVE_SECTION_PHRASES = (
    'Job search smarter with Premium',
    'Take the next step in your job search',
    'Looking for talent?',
    'People you can reach out to',
    'Set alert for similar jobs',
    'Unlock hiring insights',
    'More jobs',
    'Use AI to assess how you fit',
    'Interested in working with us in the future?',
    'Trending employee content',
)
# Single elements removed by their exact aria-label.
LINKEDIN_REMOVE_ARIA_LABELS = ('Show more about the company',)
# Links removed by their href (a regex search): upsells, never the posting. 'Activate Premium for
# CA$0' sat in the extractor's text and reads like pay (2026-10-29).
LINKEDIN_REMOVE_LINK_HREF_PATTERNS = (r'linkedin\.com/premium/', r'^/premium/')
# Page chrome removed whole.
LINKEDIN_REMOVE_TAGS = ('header', 'footer', 'nav')
# Retries of the capture when the description has not rendered yet, each after the render wait.
LINKEDIN_PAGE_CAPTURE_RETRIES = 1
# Timeout for fetching the posting company's logo and the page stylesheet. Fetched with plain
# requests — no cookies — from LinkedIn's public CDN, never through the logged-in browser.
JOB_PAGE_ASSET_FETCH_TIMEOUT_SECONDS = 15
# An unknown page section is shown to MODEL_NAME_PAGE_SECTIONS as its text, up to this many chars
# each (a cut is reported), and is cached under a signature of up to this many words of its first line.
PAGE_SECTION_SAMPLE_MAX_CHARS = 1500
PAGE_SECTION_SIGNATURE_MAX_WORDS = 8

# Local LLM sampling: low for the 1-5 triage score and JSON answers, which should be repeatable.
LOCAL_LLM_TEMPERATURE = 0.2
# OpenRouter rating calls. Unset, the provider's default applied, and the same job given twice
# changed its rating on 17 of 60 jobs and its notify decision on 8 (2026-10-28).
RATING_TEMPERATURE = 0.0
# The page extractor's sampling temperature; None sends none, so the provider's default applies.
# Over 243 pages run twice (2026-10-30), 200 field values differed between the two runs unset and
# 157 at 0. The model reasons first, so 0 does not make it deterministic.
EXTRACT_TEMPERATURE: float | None = 0.0

# The run's sleep watcher (system_sleep.py) ticks this often and reports a wall-clock step longer
# than the tick by at least SLEEP_GAP_MIN_SECONDS: on 2026-10-14 a closed lid stopped the run for
# 45 minutes and the log only showed a hole.
SLEEP_WATCH_INTERVAL_SECONDS = 30
SLEEP_GAP_MIN_SECONDS = 120

# Verify Source Reference (evidence.py). A prediction is accepted only when the text it cites is
# found in its input; otherwise it is rejected as a hallucination (2026-10-16: a 17-hour-old
# posting rated 1 as stale on a year the extractor invented). A cited quote shorter than this many
# chars, after normalisation, is too common to prove anything unless it IS the predicted value.
EVIDENCE_MIN_QUOTE_CHARS = 4
# The model that relocates a citation regex search could not find. It only points at a span;
# acceptance still needs that span to be found in the source by code.
MODEL_NAME_EVIDENCE = MODEL_NAME_SINGLE_TURN
# Ask Gate Fields (gate_fields.py): relocation, residency_scope, language_requirement and workplace_type
# (since 2026-12-26) asked one at a time after the extract. In one extract call they changed between two runs of the same page on 7-25
# of 243 pages; asked one at a time, on 0-5% (2026-10-30, scripts/local_field_probe.py).
MODEL_NAME_GATE_FIELDS = MODEL_NAME_SINGLE_TURN
GATE_FIELDS_TEMPERATURE = 0.0
# A malformed or failed reply is asked again: such replies came right on the next try 9 of 9 times.
GATE_FIELDS_ATTEMPTS = 2
# Estimate Role Languages (role_languages_estimate.py): the languages the team works in, judged from the
# whole posting with cited passages. Warns, and decides one branch of the location gate (a remote job,
# silent on residence, in a place on would_not_live_here; 2026-12-07).
MODEL_NAME_ROLE_LANGUAGES_ESTIMATE = MODEL_NAME_SINGLE_TURN
ROLE_LANGUAGES_ESTIMATE_TEMPERATURE = 0.0
ROLE_LANGUAGES_ESTIMATE_ATTEMPTS = 2
# The page text sent; a longer page is cut from the middle with a warning. The longest of 179 retained
# pages was 15,112 chars (2026-12-07).
ROLE_LANGUAGES_ESTIMATE_TEXT_MAX_CHARS = 16_000
# Read Posting Age (posting_age.py): when the strict regex finds no age on the page but the header
# mentions one, this model quotes the page's words for it; code verifies the quote and parses it.
MODEL_NAME_POSTING_AGE = MODEL_NAME_SINGLE_TURN
POSTING_AGE_TEMPERATURE = 0.0
# How far into the page text the header can reach. The age was within the first 191 chars on every
# one of 341 retained pages (2026-12-07); the margin keeps a longer header in reach.
POSTING_AGE_HEADER_MAX_CHARS = 1000
# The extract fields a model predicts as facts of the page, each cited and verified. `description`
# is not here: code cuts it from the page (linkedin_page.job_description), and `date_posted` is
# read from the page by code (linkedin_page.posted_age_from_page), else by Read Posting Age.
# title, company, date_posted and closed are not here: code reads them off the page's header card
# (agent.read_header_fields) and the model is no longer asked for them (2026-10-28).
EXTRACT_CITED_FIELDS = (
    'location', 'workplace_type', 'salary',
    'language_requirement', 'posting_language', 'stated_working_language',
    'residency_scope', 'relocation', 'education_requirement', 'is_agency', 'end_client',
)
# Detect Posting Language: a description at or above this share of common English words is English
# prose, whatever language the model named. Over 36 postings rejected for their language (2026-12-15
# to 12-22), English ones under translated LinkedIn labels measured 0.17-0.25 and foreign ones,
# including bilingual French/English, at most 0.11.
ENGLISH_PROSE_MIN_WORD_SHARE = 0.15
ENGLISH_PROSE_MIN_WORDS = 50
ENGLISH_FUNCTION_WORDS = frozenset({
    'the', 'and', 'of', 'to', 'in', 'with', 'for', 'you', 'we', 'our', 'is', 'are', 'will', 'on', 'as',
    'your', 'an', 'this', 'that', 'be', 'or', 'from',
})
# Write Job Audit (job_audit.py): one job per run rendered as a PDF, on unless --no-job-audit.
JOB_AUDIT_ENABLED = True
# The render runs `uv run --with reportlab`; the first run on a machine also installs reportlab.
JOB_AUDIT_RENDER_TIMEOUT_SECONDS = 300
