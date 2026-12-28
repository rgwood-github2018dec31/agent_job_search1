from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import logging
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AsyncExitStack, aclosing
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote_plus

import requests
import yaml
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    McpSdkServerConfig,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    create_sdk_mcp_server,
    tool,
)
from claude_agent_sdk import (
    query as sdk_query,
)
from utils_tools_n_agents_common.logging_setup import setup_logging
from utils_tools_n_agents_common.mcp_client import (
    mcp_session,
    unwrap_exception,
)
from utils_tools_n_agents_common.models import (
    ANTHROPIC_MODEL_NAME_HIGH,
    ANTHROPIC_MODEL_NAME_LOW,
    ANTHROPIC_MODEL_NAME_MEDIUM,
    OLLAMA_MODEL_NAME_TRIAGE,
    route_for,
)
from utils_tools_n_agents_common.telegram_client import html_from_plain_text
from utils_tools_n_agents_common.telegram_client import send_message as telegram_send_message

import agentic_job_search.preferences as preferences
import agentic_job_search.tools_generic as tools_module
from agentic_job_search import (
    company_domain,
    company_overlap,
    endpoint_pin,
    evidence,
    fx,
    job_audit,
    job_trace,
    location,
    location_review,
    model_roles,
    organization_search,
    rating_inputs,
    scrape_openrouter,
    search_query_yield,
    shadow,
    system_sleep,
    tool_server,
)
from agentic_job_search.applied_organizations import fold_exact
from agentic_job_search.company_domain import CompanyIdentity
from agentic_job_search.config import (
    APPLIED_JOBS_HORIZON_DAYS,
    AUDIT_FALSE_NEGATIVE_MIN_RATING,
    AUDIT_OPUS_SAMPLE_SIZE,
    COMPANY_ABOUT_MAX_CONSECUTIVE_FAILURES,
    COMPANY_ABOUT_PAGE_DELAY_SECONDS,
    COMPANY_ABOUT_PAGE_VIA_SIGNED_IN_BROWSER,
    CONSOLE_BANNER_WIDTH,
    COST_DELTA_DISPLAY_TOLERANCE_USD,
    ENGLISH_FUNCTION_WORDS,
    ENGLISH_PROSE_MIN_WORD_SHARE,
    ENGLISH_PROSE_MIN_WORDS,
    EXTRACT_CITED_FIELDS,
    EXTRACT_RESUBMIT_UNGROUNDED,
    FAILED_QUERIES_NAMED_MAX,
    HEALTH_ALERT_DETAIL_MAX_CHARS,
    HEALTH_ALERT_LINE_MAX_CHARS,
    JOB_AUDIT_ENABLED,
    JOB_PAGE_PREFETCH_EXA_CONCURRENCY,
    JOB_PAGE_PREFETCH_RETRY_DELAYS_SECONDS,
    JOB_PAGE_PREFETCH_SIGNED_OUT_CONCURRENCY,
    JOB_STALE_AGE_DAYS,
    LINKEDIN_JOB_DESCRIPTION_HEADING,
    LINKEDIN_PAGE_READER_DEFAULT,
    LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER,
    LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER,
    LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET,
    LINKEDIN_PAGE_READERS,
    LINKEDIN_SIGN_IN_COMMAND,
    LISTING_ESTIMATE_HISTORY_RUNS,
    LLM_LOCAL_PURPOSE_REFERENCE_SUMMARY,
    LLM_MCP_CALL_TIMEOUT_SECONDS,
    LOCATION_GUESS_REASON_MAX_CHARS,
    MAX_REFERENCE_JOBS,
    MAX_SEARCH_QUERIES,
    MINUTES_PER_HOUR,
    MODEL_NAME_RATING_FALLBACKS,
    MODEL_NAME_SCRAPER,
    MODEL_NAME_SINGLE_TURN,
    NARRATION_CONDUCT_ALERT_KINDS,
    NARRATION_MESSAGE_MAX_LINES,
    NARRATION_WARNING_REPLAY_MAX_CHARS,
    NOTIFICATION_OUTBOX_MAX_AGE_DAYS,
    NOTIFICATION_POSTED_MAX_CHARS,
    NOTIFICATION_RECRUITER_MARKER,
    NOTIFICATION_SALARY_MAX_CHARS,
    PAGE_FETCH_RETRY_DELAY_SECONDS,
    PLAYWRIGHT_LIVENESS_PROBE_TIMEOUT_SECONDS,
    PLAYWRIGHT_MAX_RESTARTS_PER_RUN,
    PLAYWRIGHT_MCP_PACKAGE,
    PLAYWRIGHT_MCP_READY_POLL_ATTEMPTS,
    PLAYWRIGHT_MCP_READY_POLL_INTERVAL_SECONDS,
    PLAYWRIGHT_MCP_REGISTRY_URL,
    PLAYWRIGHT_MCP_VERSION,
    PLAYWRIGHT_MCP_VERSION_CHECK_TIMEOUT_SECONDS,
    PLAYWRIGHT_RECYCLE_AGE_SECONDS,
    PLAYWRIGHT_STOP_TIMEOUT_SECONDS,
    PROCESS_RSS_PROBE_TIMEOUT_SECONDS,
    RATING_AUTO_REJECT,
    RATING_MAX,
    RATING_MIN,
    RATING_TEMPERATURE,
    REFERENCE_JOB_PROMPT_MAX_CHARS,
    REFERENCE_SUMMARY_LIMIT_CHARS,
    REFERENCE_SUMMARY_MAX_CHARS,
    REFERENCE_SUMMARY_RETRY_SHARE,
    REGION_OVERLAP_ALERT_THRESHOLD,
    REPLAY_NOTIFICATIONS_FILENAME,
    REPLAY_SUMMARY_FILENAME,
    SALARY_ESTIMATE_ENABLED,
    SALARY_IMPLAUSIBLE_ANNUAL_FLOOR,
    SATURATION_MIN_NEW_JOBS,
    SATURATION_MIN_NEW_RATIO,
    SCRAPER_ALERT_MIN_LISTINGS_PER_QUERY,
    SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD,
    SCRAPER_COST_ALERT_FACTOR,
    SCRAPER_DATE_POSTED_LABEL,
    SCRAPER_DISALLOWED_BROWSER_TOOLS,
    SCRAPER_EXPERIENCE_LABEL,
    SCRAPER_INTER_ACTION_DELAY_SECONDS,
    SCRAPER_INTER_QUERY_DELAY_SECONDS,
    SCRAPER_INTER_SEARCH_DELAY_SECONDS,
    SCRAPER_MAX_LISTINGS_PER_SEARCH,
    SCRAPER_MAX_TURNS_PER_QUERY,
    SCRAPER_MIN_LISTINGS_PER_QUERY,
    SCRAPER_MIN_TURNS_PER_QUERY,
    SCRAPER_REMOTE_MODEL,
    SCRAPER_SNAPSHOT_PRUNE_LEVEL,
    SECONDS_PER_MINUTE,
    STAGE2_PAGE_READS,
    TELEGRAM_MESSAGE_MAX_CHARS,
    TELEGRAM_PART_LABEL_RESERVE_CHARS,
    THINKING_MAX_CHARS,
    TOOL_SERVER_WAIT_MAX_SECONDS,
    TRIAGE_DISAGREEMENT_LOG_MIN,
    TRIAGE_ENABLED,
    TRIAGE_REASON_LOG_MAX_CHARS,
    WORKING_LANGUAGE_MIN_KNOWN_MASS,
    YIELD_HISTORY_RUNS_SHOWN,
    should_notify_based_on_rating,
)
from agentic_job_search.evidence import CITATION_INSTRUCTION, Claim
from agentic_job_search.extract_openrouter import (
    EXTRACT_PROPERTIES,
    EXTRACT_REQUIRED_FIELDS,
    extract_from_args,
    extract_job_page_openrouter,
)
from agentic_job_search.gate_fields import Answer, ask_gate_fields
from agentic_job_search.job_page_prefetch import JobPagePrefetcher
from agentic_job_search.job_reference import (
    JOB_REFERENCE_DEFAULT_SITE,
    candidate_reference,
    job_reference,
    site_job_references,
)
from agentic_job_search.linkedin_exa import (
    SOURCE_EXA,
    ExaPageNotReadyError,
    fetch_job_page,
    job_company_slug,
    read_company_page_exa,
    read_job_page_exa,
)
from agentic_job_search.linkedin_page import (
    HeaderCard,
    JobPage,
    LinkedInBlockedError,
    NotAnAboutPageError,
    company_page_url,
    is_closed_text,
    job_description,
    posted_age_from_page,
    posting_age_uncertain,
    read_company_about,
    read_job_page,
    strip_saved_page_furniture,
)
from agentic_job_search.linkedin_session import check_linkedin_session
from agentic_job_search.linkedin_signed_out import (
    SOURCE_SIGNED_OUT,
    card_place,
    card_workplace,
    read_company_page_signed_out,
    read_job_company_slug_signed_out,
    read_job_page_signed_out,
)
from agentic_job_search.location import EUROPEAN_UNION_NAMES, classify_location, is_eu_member, location_token_matches
from agentic_job_search.model_roles import model_for
from agentic_job_search.posting_age import ask_posting_age
from agentic_job_search.role_languages_estimate import estimate_role_languages
from agentic_job_search.salary import (
    CURRENCY_SOURCE_CONVERTED,
    CURRENCY_SOURCE_LLM,
    CURRENCY_SOURCE_LOCATION,
    SALARY_KIND_ABSENT,
    bounds_cover_the_text,
    range_currencies,
    resolve_salary,
    salary_digits_are_in_the_source,
    salary_facts_of,
)
from agentic_job_search.salary_estimate import estimate_salary
from agentic_job_search.snapshot_prune import SNAPSHOT_PRUNE_LEVELS
from agentic_job_search.text_budget import (
    format_compact_count,
    pages_to_prompt,
    snippet,
)
from agentic_job_search.tools_generic import (
    JOB_REQUIREMENTS_PATH,
    PROJECT_DIR,
    RUN_DIR,
    _names_us,
    _requires_current_us_auth,
    _states_no_sponsorship,
    company_matches_applied,
    console,
    job_url,
    load_processed_jobs,
    log_run_cost,
    make_job_search_server,
    parse_posting_date,
    relative_posting_age,
    title_rejection_reason,
)
from agentic_job_search.triage import (
    RATING_OUTPUT_SCHEMA,
    MalformedRatingReplyError,
    ProviderUnavailableError,
    UnusableToolCallError,
    chat_openrouter,
    chat_openrouter_tool,
    generate_local,
    preflight_local_model,
    rate_with_ollama,
    rate_with_openrouter,
    tool_call_health,
    triage_job_fit,
    triage_rejects,
)


def load_env() -> None:
    env_path = PROJECT_DIR / '.env'
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, _, value = line.partition('=')
            os.environ.setdefault(key.strip(), value.strip())


load_env()

logger = logging.getLogger(__name__)

BROWSER_PROFILE_DIR = Path.home() / '.linkedin-agent-profile'
# Playwright MCP snapshot/screenshot output — kept out of the repo tree
PLAYWRIGHT_OUTPUT_DIR = Path(tempfile.gettempdir()) / 'linkedin-agent-playwright-output'
REFERENCE_SUMMARY_CACHE_PATH = RUN_DIR / 'reference_summary_cache.yaml'
# Every input of the rating call, saved once per version for the Job Trace to link (rating_inputs.py).
RATING_INPUTS_DIR = RUN_DIR / 'rating_inputs'
# Job-match messages whose Telegram send failed, kept for the next run to send (Resend Failed Notification).
NOTIFICATION_OUTBOX_PATH = RUN_DIR / 'notification_outbox.yaml'


def split_telegram_message(text: str, max_chars: int = TELEGRAM_MESSAGE_MAX_CHARS) -> list[str]:
    '''The message as one or more parts, each within max_chars, with nothing dropped.

    A message within the limit comes back unchanged. A longer one is cut at line breaks into parts
    labelled "(i/n) "; a single line longer than a part is cut inside the line. On 2026-11-23 a
    5799-char run-failure alert was refused outright, so the run failed without anyone hearing.
    '''
    if len(text) <= max_chars:
        return [text]
    body_max = max_chars - TELEGRAM_PART_LABEL_RESERVE_CHARS
    if body_max <= 0:
        raise ValueError(f'max_chars {max_chars} leaves no room after TELEGRAM_PART_LABEL_RESERVE_CHARS')
    parts: list[str] = []
    current = ''
    for line in text.split('\n'):
        pieces = [line[start:start + body_max] for start in range(0, len(line), body_max)] or ['']
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= body_max:
                current = f'{current}\n{piece}'
            else:
                parts.append(current)
                current = piece
    parts.append(current)
    return [f'({index}/{len(parts)}) {part}' for index, part in enumerate(parts, 1)]


# Body lines of a pipeline message shown in bold: the section headings of a job-match message.
_TELEGRAM_BOLD_LINE = re.compile(r'^(?:✅ Good:|⚠️ Warnings:|📍 Locations \(\d+\):)$')
_JOB_MATCH_HEADER_PREFIX = '⭐ '
_TITLE_SEPARATOR = ' — '


def telegram_html_message(text: str) -> str:
    '''The Telegram HTML for a pipeline message built as plain text, every piece of it escaped
    (the shared html_from_plain_text, plus the job-match link below).

    Every message follows the workspace pattern '<project>: <icon> <description>' then its body, so
    each builder's first line is '<icon> <description>'; here the prefix is added and the line bolded.
    In the body, the job-match section headings (_TELEGRAM_BOLD_LINE) are bolded too. A single job
    match ('⭐ ' header, last line its bare URL) links the title in the header to that URL instead
    of ending in the URL line (2026-12-10, the user's choice). The builders stay plain text, so the
    Saved Job and a replay's notifications.md read the same words.
    '''
    header_prefix = f'{PROJECT_DIR.name}: '
    header, _, body = text.partition('\n')
    lines = body.split('\n') if body else []
    last = lines[-1].strip() if lines else ''
    if not (header.startswith(_JOB_MATCH_HEADER_PREFIX) and _TITLE_SEPARATOR in header
            and last.startswith(('https://', 'http://')) and ' ' not in last):
        return html_from_plain_text(text, header_prefix, _TELEGRAM_BOLD_LINE)
    lead, _, title = header.rpartition(_TITLE_SEPARATOR)
    lines = lines[:-1]
    while lines and not lines[-1].strip():
        lines.pop()
    message = html_from_plain_text('\n'.join([f'{lead}{_TITLE_SEPARATOR}', *lines]), header_prefix, _TELEGRAM_BOLD_LINE)
    header_html, newline, body_html = message.partition('\n')
    link = f'<a href="{html.escape(last)}">{html.escape(title, quote=False)}</a>'
    return f'{header_html.removesuffix("</b>")}{link}</b>{newline}{body_html}'


async def _send_pipeline_notification(text: str) -> bool:
    '''Send one Telegram message (plain text in, sent as HTML via telegram_html_message). False (after a
    WARNING) when the send failed; never raises.

    In a --job-ids replay nothing is sent: the message is appended to the replay's notifications.md,
    which is the record of what a real run would have sent (as plain text, with its project prefix).
    '''
    if (replay_dir := tools_module._replay_dir) is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)
        with (replay_dir / REPLAY_NOTIFICATIONS_FILENAME).open('a', encoding='utf-8') as handle:
            handle.write(f'{PROJECT_DIR.name}: {text}\n\n---\n\n')
        logger.info(f'Replay: notification written to {replay_dir / REPLAY_NOTIFICATIONS_FILENAME}, not sent')
        return True
    # Every HTML tag opens and closes on one line, and the split cuts at line breaks, so no part
    # carries a cut tag (only a single line longer than a part is cut inside). A refused markup still arrives, as plain text (the shared client's fallback).
    parts = split_telegram_message(telegram_html_message(text))
    if len(parts) > 1:
        logger.info(f'Telegram pipeline notification is {len(text)} chars, over TELEGRAM_MESSAGE_MAX_CHARS '
                    f'({TELEGRAM_MESSAGE_MAX_CHARS}): sending it in {len(parts)} parts')
    for index, part in enumerate(parts, 1):
        try:
            await telegram_send_message(part, parse_mode='HTML')
        except Exception as ex:
            logger.warning(
                f'Telegram pipeline notification failed (part {index} of {len(parts)}, {len(part)} chars, '
                f'of a {len(text)}-char message {snippet(text)!r}): {unwrap_exception(ex)}'
            )
            console.print(f'[yellow]Warning: Telegram notification failed: {ex}[/yellow]')
            return False
    return True


def _load_notification_outbox() -> list[dict]:
    '''The messages waiting in the outbox. Raises when the file is not a YAML list of mappings.'''
    if not NOTIFICATION_OUTBOX_PATH.exists():
        return []
    loaded = yaml.safe_load(NOTIFICATION_OUTBOX_PATH.read_text(encoding='utf-8')) or []
    if not isinstance(loaded, list) or not all(isinstance(entry, dict) and entry.get('text') for entry in loaded):
        raise ValueError(f'{NOTIFICATION_OUTBOX_PATH} must hold a YAML list of messages with a text, '
                         f'got {snippet(str(loaded))!r}')
    return loaded


def _save_notification_outbox(entries: list[dict]) -> None:
    if not entries:
        NOTIFICATION_OUTBOX_PATH.unlink(missing_ok=True)
        return
    NOTIFICATION_OUTBOX_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTIFICATION_OUTBOX_PATH.write_text(yaml.safe_dump(entries, sort_keys=False, allow_unicode=True),
                                        encoding='utf-8')


def add_to_notification_outbox(text: str, job_ids: str, kind: str) -> None:
    '''Keep a message whose send failed, for the next run. Logs an ERROR, never raises: the
    message is then lost, and the log line is its only copy.'''
    try:
        entries = _load_notification_outbox()
        entries.append({'text': text, 'job_ids': job_ids, 'kind': kind, 'queued_on': date.today().isoformat()})
        _save_notification_outbox(entries)
    except Exception as ex:
        logger.error(f'Notification outbox: could not keep the {kind} for {job_ids}, so it is lost '
                     f'({type(ex).__name__}: {ex}); its text: {text!r}')
        return
    logger.warning(f'Notification outbox: kept the {kind} for {job_ids} for the next run')


async def resend_notification_outbox() -> None:
    '''Resend Failed Notification: send every message an earlier run could not, oldest first.

    One still failing stays for the next run; one older than NOTIFICATION_OUTBOX_MAX_AGE_DAYS is
    dropped with an ERROR. Never raises. A --job-ids replay leaves the outbox alone.
    '''
    if tools_module._replay_dir is not None:
        return
    try:
        entries = _load_notification_outbox()
    except Exception as ex:
        logger.error(f'Notification outbox unreadable, nothing resent and the file left as it is: '
                     f'{type(ex).__name__}: {ex}')
        return
    if not entries:
        return
    kept: list[dict] = []
    for entry in entries:
        queued_on = date.fromisoformat(str(entry.get('queued_on') or date.today().isoformat()))
        age_days = (date.today() - queued_on).days
        job_ids = entry.get('job_ids', '?')
        if age_days > NOTIFICATION_OUTBOX_MAX_AGE_DAYS:
            logger.error(f'Notification outbox: dropped the {entry.get("kind")} for {job_ids}, unsent for '
                         f'{age_days} days (NOTIFICATION_OUTBOX_MAX_AGE_DAYS); its text: {entry["text"]!r}')
            continue
        # The message's own header stays first (the '<project>: <icon> <description>' pattern).
        header, _, body = entry['text'].partition('\n')
        text = f'{header}\n⏳ Delayed from {queued_on.isoformat()} (Telegram send failed then)\n{body}'
        if await _send_pipeline_notification(text):
            logger.info(f'Notification outbox: sent the delayed {entry.get("kind")} for {job_ids}')
        else:
            kept.append(entry)
    try:
        _save_notification_outbox(kept)
    except Exception as ex:
        logger.error(f'Notification outbox: could not rewrite {NOTIFICATION_OUTBOX_PATH} after resending '
                     f'({type(ex).__name__}: {ex}); messages already sent may be sent again')
    if kept:
        logger.warning(f'Notification outbox: {len(kept)} message(s) still unsent, kept for the next run')


# --- Prompt construction ---

AGENT_INSTRUCTIONS_COMMON_TEMPLATE = '''You are a personal job search agent.

Do not write files directly to disk. Use the save_job_posting tool to persist job data — it is the only way you should store anything.

When browsing LinkedIn:
- Navigate to https://www.linkedin.com/jobs/ to search for jobs
- Extract: job title, company, location, remote/in-person/hybrid (if shown), salary (if shown), and key requirements
- **Before evaluating any job, call `check_and_record_job` with the site, job ID, posting date (YYYY-MM-DD), company, and job title. If it returns
`already_processed`, `too_old`, `already_applied`, or `auth_required`, skip the job entirely. Only proceed with jobs that return `new`.**

The user's LinkedIn session is persisted so they should already be logged in. If not, ask them to log in via the browser.

{sponsorship_section}
## Rating jobs

Rate every job you evaluate on a 1–5 scale:
- 1 — Poor fit (missing key requirements or deal-breakers)
- 2 — Weak fit (some relevant aspects but significant gaps)
- 3 — Decent fit (meets most requirements, worth considering)
- 4 — Good fit (strong match on most criteria)
- 5 — Excellent fit (matches nearly everything)
'''

AGENT_INSTRUCTIONS_INTERACTIVE_TEMPLATE = AGENT_INSTRUCTIONS_COMMON_TEMPLATE + '''
## Interactive mode

Your job is to:
1. Search LinkedIn for relevant job postings based on the user's resume and job requirements
2. Present job listings to the user one at a time and ask if they're interested
3. Learn from feedback (yes/no + reason) to refine future searches and build a picture of the ideal role
4. Eventually help draft cover letters and apply to approved jobs (email, web forms, or LinkedIn)

Present each job clearly, then ask the user if it's a good fit and why.
'''


def _sponsorship_prompt_section() -> str:
    """The visa-sponsorship hard rule, or '' when no sponsorship-required location is configured.

    Where the user needs sponsorship is personal (see preferences.py), so it is injected rather
    than written into the prompt text.
    """
    locations = preferences.sponsorship_required_in()
    if not locations:
        return ''
    # As written, never `.title()`d: these are proper names already, and `.title()` makes 'USA' 'Usa'.
    joined = ', '.join(locations)
    return (
        '\n## Hard rule — jobs requiring visa sponsorship\n'
        f'If the job is located in {joined} and the posting does NOT explicitly state that visa '
        'sponsorship is available (e.g., "we sponsor visas", "H-1B sponsorship available", '
        '"willing to sponsor"), rate it **1**.\n'
        + _sponsorship_exception_text()
    )


def _sponsorship_exception_text() -> str:
    '''The exception to the sponsorship rule for a job also open to a place the user may work in, or ''.'''
    if not (places := preferences.right_to_live_and_work_in()):
        return ''
    return (f'This rule does not apply when the job is also open to people in {" or ".join(places)}, e.g. '
            '"anywhere in Canada or the United States": the candidate needs no sponsorship there.\n')


def _work_rights_prompt_section() -> str:
    """Where the user may already live and work without a visa, or '' when none is configured.

    The rater never sees the resume, and the only residence fact it otherwise gets is the tax
    residence, and only when a posting names it. So "candidates must be based in the UK or Europe"
    read as a person in Canada being shut out, and it warned "Residency restricted to UK/Europe —
    Canada-based candidates not listed" to an EU citizen (job 4482482676, 2026-10-22).
    """
    places = preferences.right_to_live_and_work_in()
    if not places:
        return ''
    joined = ', '.join(places)
    return (
        '\n## Work rights\n'
        f'The candidate already has the right to live and work in: {joined} — no visa, permit or '
        'sponsorship needed there. A requirement to reside in, be based in, or work the time zones '
        'of any of these is NOT an eligibility problem and NOT a reason to lower the rating: do not '
        'write a warning bullet about it. A residence requirement pinned to one specific country is '
        'detected for you as a `Relocation required:` line; do not restate it either.\n'
    )


def build_interactive_instructions() -> str:
    '''Interactive-mode system prompt with the configured sponsorship rule injected.'''
    return AGENT_INSTRUCTIONS_INTERACTIVE_TEMPLATE.format(
        sponsorship_section=_sponsorship_prompt_section()
    )

# Read-only harvest of every job card on a LinkedIn AI-powered results page.
#
# Kept out of SCRAPER_INSTRUCTIONS_TEMPLATE and injected as {harvest_js}: the JS is full of braces,
# which str.format() would read as placeholders. Raw string so the regex escapes survive.
#
# The job id is the `componentkey` suffix, which is why the scraper never has to click a card —
# and must not, since the only real <button> in a row is Dismiss. Cards appear twice in the DOM,
# hence the dedupe; each label is rendered twice (a visually-hidden copy carrying "(Verified job)"
# plus the visible one), hence `clean`.
SCRAPER_HARVEST_JS = r'''() => {
  const box = document.querySelector('div[componentkey="SearchResultsMainContent"]');
  if (!box) return {error: 'results container not found'};
  const seen = new Set(), out = [];
  const clean = el => {
    const parts = [...new Set([...el.childNodes]
      .map(n => (n.textContent || '').trim().replace(/\s+/g, ' ')).filter(Boolean))];
    return (parts.length ? parts[parts.length - 1] : (el.textContent || ''))
      .replace(/\s*\(Verified job\)\s*/i, '').replace(/\s+/g, ' ').trim();
  };
  for (const card of box.querySelectorAll('div[componentkey^="job-card-component-ref-"]')) {
    const id = (card.getAttribute('componentkey') || '').replace('job-card-component-ref-', '');
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const ps = [...card.querySelectorAll('p')].map(clean).filter(Boolean);
    const meta = ps.slice(3);
    out.push({id, title: ps[0] || '', company: ps[1] || '', location: ps[2] || '',
      posted: (meta.find(t => /ago|Posted|Reposted/i.test(t)) || '')
        .replace(/^Posted\s*/i, '').replace(/(.+?)\1$/, '$1')});
  }
  return {count: out.length, jobs: out};
}'''

# Structural report on the search page, run once per search and handed to `report_search`, which
# does the JUDGING in code. The model is not asked whether the page "looks right": that is exactly
# the discretion that let a dead EU region and a silently-restructured results list run for days.
#
# Read-only, like SCRAPER_HARVEST_JS. It reports what exists, never acts on it.
SCRAPER_UI_CONTRACT_JS = r'''() => {
  const box = document.querySelector('div[componentkey="SearchResultsMainContent"]');
  const txt = el => ((el && el.textContent) || '').replace(/\s+/g, ' ').trim();

  // The search box is a plain <input> carrying a PLACEHOLDER, not an aria-label — verified
  // against the live page. Matching on aria-label alone reported it missing on every search.
  const searchBox = [...document.querySelectorAll('input[type="text"], input:not([type]), textarea')]
    .some(el => /describe the job|search by title|job title|keyword/i.test(
      (el.getAttribute('placeholder') || '') + ' ' + (el.getAttribute('aria-label') || '')));

  // Cards and chips are each rendered TWICE in the DOM (the harvest JS dedupes cards for the
  // same reason), so a raw count reads 50 cards and 44 chips on a 25-job, 22-chip page.
  const cardIds = new Set();
  for (const card of document.querySelectorAll('div[componentkey^="job-card-component-ref-"]')) {
    const id = (card.getAttribute('componentkey') || '').replace('job-card-component-ref-', '');
    if (id) cardIds.add(id);
  }

  // Chips carry an accessible name "Filter by <label>"; once a value is chosen the label BECOMES
  // the value ("Past week", "Senior"), which is how a click is confirmed without ever crafting
  // the filter URL ourselves.
  const chips = [...new Set([...document.querySelectorAll('[aria-label^="Filter by "], [title^="Filter by "]')]
    .map(el => (el.getAttribute('aria-label') || el.getAttribute('title') || '')
      .replace(/^Filter by\s*/, '').trim())
    .filter(Boolean))];

  // The location pin sits beside the result count, labelled "Location <region>".
  const locEl = document.querySelector('[aria-label^="Location "], [title^="Location "]');
  const locationPin = locEl
    ? (locEl.getAttribute('aria-label') || locEl.getAttribute('title') || '')
        .replace(/^Location\s*/, '').trim()
    : '';

  const resultCountEl = [...document.querySelectorAll('p, span, h2')]
    .find(el => /^\d[\d,+]*\s+results?$/i.test(txt(el)));

  // Pagination footer: a "Next" control alongside numbered pages.
  const pagination = [...document.querySelectorAll('a, button')]
    .some(el => /^next\b/i.test(txt(el)));

  return {
    url: location.href,
    search_box: searchBox,
    results_container: !!box,
    job_cards: cardIds.size,
    chip_row: chips.length,
    chips: chips,
    location_pin: locationPin,
    pagination: pagination,
    result_count_text: resultCountEl ? txt(resultCountEl) : '',
    body_sample: txt(document.body).slice(0, 1500).toLowerCase(),
  };
}'''

SCRAPER_INSTRUCTIONS_TEMPLATE = '''You are a job listing scraper. Your job is to find new job postings on LinkedIn and add them to the internal evaluation
queue.

You are fully authorized to call all available tools. Call them directly — do not ask for permission.

## MOST IMPORTANT RULE: you are driving a real person's real LinkedIn account

Every action you take happens in a logged-in session belonging to an actual job seeker. If that
account gets rate-limited, flagged, or banned, the entire job search ends — permanently, and with
consequences well beyond this run. **A slow, incomplete run is always better than an aggressive
one.** When in doubt, do less and pause longer.

This means, without exception:

- **NEVER click anything in the job results list.** Not a card, not a title, not a logo. The only
  real button in each row is **Dismiss**, and the accessibility tree disguises it as the card
  itself (see below). A single stray click permanently removes a job from the user's feed. You do
  not need to click: everything you need is read out of the DOM in Step 3.
- **Do not apply to anything, ever**, and do not save, follow, or dismiss.
- **Pause between searches.** Wait {search_delay_min}–{search_delay_max} seconds between one
  search and the next, using browser_wait_for. Vary it — never the same interval twice.
- **JavaScript may read the page, never drive it.** Use browser_evaluate to extract data and to
  scroll. Never write JavaScript that clicks, submits, or dispatches events.
- **Read before you act**, as a person would: take a snapshot, look at what is there, then act.
- **Stop immediately** if you see a CAPTCHA, "unusual activity", a verification challenge, or a
  forced re-login. Do not attempt to solve or work around it. Say clearly what you saw and stop
  the whole query. Being blocked once is recoverable; pushing through it is not.
- **Cap your effort**: at most {max_listings} listings per search. The tail of a results page is
  mostly already-seen or off-target, and is not worth the extra account exposure.

Take as long as you need and use as many words as you like reasoning about the page — verbosity
costs nothing here. Speed is the only thing that is expensive.

## How LinkedIn's job search works now (this changed on 2026-08-11)

This account is on LinkedIn's **AI-powered job search**. The page says so: *"You're now using
AI-powered job search. Some filters may no longer be available, but you can type them into search
to refine your results."* Two consequences drive everything below.

**1. Filters live in the chip row, not in the URL you type.** The search box is a
natural-language field labelled "Describe the job you want", and LinkedIn rewrites whatever you put
in it. Above the results is a row of filter chips — Date posted, Experience level, Employment type,
Company — plus a location chip beside the result count. **That chip row is how filters get set.**

Typing the region into the query text does NOT work: it is silently ignored, and for several days
every "European Union" search quietly returned the account's home metro instead. Crafting
`geoId=`/`f_TPR=` URLs *does* work, and is forbidden anyway — see Step 1.

**2. The accessibility tree is a trap on this page — read job ids from the DOM instead.** Result
cards have no `<a href>`, and the only real `<button>` in each row is its **Dismiss** control,
whose `aria-label` is "Dismiss <job title> job". Because accessible names concatenate row text,
each card appears in a snapshot as one button labelled like
`button "Staff ML Engineer ... Samsara ... Dismiss ... job"`. **Clicking that ref clicks Dismiss**
— it removes the job from the user's feed and teaches LinkedIn to stop recommending similar roles.
An earlier version of this scraper destroyed three real jobs that way in under two minutes.

**So: never click anything in the results list.** You do not need to. The job id is already in
the DOM.

### Step 1 — open the results page

Navigate to:

   https://www.linkedin.com/jobs/search-results/?keywords=<QUERY+TEXT>&f_SAL=

Put ONLY the query text in `keywords` — the job title plus the word `remote`. A bare keyword URL
like this is what a bookmarked or shared LinkedIn search looks like, so arriving this way is
ordinary. The empty `f_SAL=` clears a leftover salary filter that persists between sessions and
otherwise silently narrows every search.

**Never put `geoId`, `f_TPR`, `f_E`, `f_WT` or any other filter parameter in a URL you navigate
to.** They do work — that is not the point. No human assembles filter parameters by hand, and
doing so is a cheap signal that this is not a person. Filters get clicked, in Step 2.

### Step 2 — set the filters by clicking the chips, like a person

Above the results is a row of filter chips. Take a snapshot, then work through the filters listed
for this search under "Search coverage" below, **pausing {action_delay_min}–{action_delay_max}
seconds between each interaction** (use browser_wait_for, and vary it — never the same gap twice).

For the **location**: click the location chip (it shows the current region next to the result
count), clear it, type the region name, then pick the matching suggestion from the autocomplete.
For **Date posted** and **Experience level**: click the chip, click the option, then click
"Show results".

**How to click an option in a chip's panel.** Each option is a radio button drawn as a row with
its name as text. The radio `input` itself is hidden, so a click on `input[aria-label="…"]` always
times out with "element is not visible". Every row also shares the same scrambled class names, so
a CSS class selector matches all of them, and text selectors have matched nothing. Click the option by
**the bare ref the fresh snapshot gives its line** (for example the ref of `paragraph: Past week`).
Click it **once**, then click "Show results". The panel may not show which option is selected:
an enabled "Reset" button in the panel means one is. Never click the same option again to make sure.

`target` takes the **bare ref exactly as the snapshot shows it**, e.g. `target: "e1202"` — not
`[ref=e1202]`, not the snapshot's display text like `button "Location"`, and there is no `ref`
parameter. A unique CSS selector also works. If a click fails, re-read the snapshot and use the
bare ref rather than reformatting the same guess.

**Refs go stale after every action.** A click, typing or a selection re-renders the page, and the
refs you saw before it no longer exist. After each action, take a fresh full snapshot and use only
its refs; do not narrow a snapshot to a ref you saw earlier. The chips appear in that snapshot as
buttons named "Date posted", "Experience level" and so on: click them by the refs that snapshot
shows.

Two things to keep straight:

- These chips are ABOVE the results list. Clicking them is fine and expected. The **results list
  itself is still never clicked** — see the Dismiss warning above. If you cannot find a chip,
  say so and stop; do not go hunting through the result cards for it.
- After choosing a value, a chip's label changes from "Date posted" to "Past week", and from
  "Experience level" to "Senior". That relabelling is how you know the click landed.

Two things that look wrong and are not:

- After "Show results", LinkedIn puts a salary value back into the URL
  (`f_SAL=f_SA_id_…`). That is LinkedIn's own account setting re-attaching itself. It is
  expected. **Do not navigate again to remove it.**
- **Once you have clicked any filter, do not navigate again during this search.** Navigating
  throws away every filter you clicked, but the location chip keeps *showing* the old region, so
  the page looks filtered when it is not. If you truly must start the search over, click every
  chip again — the location chip included, even when it already shows the right region.

### Step 3 — confirm what you are actually looking at

Call **run_ui_contract** with the region name for this search.

It runs the exact contract JavaScript for you, reads the result, and judges it in code — that
judgement is deliberately not yours to make. You do not write the JavaScript and you never handle
the report. Do what its answer tells you.

Also state in your reply the result count and the location the page is showing. If it says the
search is unusable, follow what it says and stop.

If you see a CAPTCHA, "unusual activity", a verification challenge, or a forced re-login: call
**report_problem** and stop the whole query. Do not retry it and do not try to work around it.

### Step 4 — harvest every listing

Call **harvest_listings** — it takes no arguments.

The system runs the exact harvest JavaScript against the results container and keeps the listings
itself; you get back a count. Job ids come from each card's `componentkey` attribute, so nothing in
the results list is ever clicked.

### Step 5 — record what was harvested

Call **record_listings** — it takes no arguments.

The system records from its own copy of the harvest. Deduplication, the age check, the
already-applied blocklist, title screening and queueing all happen in code, and it returns the
totals. Do not loop over listings, and do not describe, list, or retype job data.

If a harvest reports an error or zero jobs while the page visibly shows results, LinkedIn has
changed the markup: **call report_problem and stop**. Do not fall back to clicking the list. Do not
navigate to individual job pages — a separate evaluation agent visits them later.

### Step 6 — page 2, only when record_listings asks for it

When page 1 added few listings this run has not already seen, record_listings says so and asks for
page 2 of the same search. Then call **open_next_results_page** (no arguments: the system clicks the
"Page 2" button below the results for you), then **harvest_listings**, then **record_listings**.
Change no filter and do not navigate. Never click the page buttons yourself, and never open page 2
unless record_listings asked for it.

### If you do not have real data, say so — that is a success, not a failure

You are never required to produce data you did not actually see. If a call fails, a result is
missing or unreadable, or the page is not what you expected, call **report_problem** and stop.
Reconstructing or filling in a plausible-looking result is the worst thing you can do here, because
downstream it is indistinguishable from a real one.

## Search coverage

You are given ONE search query per session. Run it as {search_count} searches — one per target
region below — then stop. Do not invent additional queries. For each search, set these filters by
clicking, in this order:

{search_list}

Between searches, wait {search_delay_min}–{search_delay_max} seconds.

Expect many `already_processed` results, especially on later searches. **That is expected and
correct — it is not a failure, and not a reason to skip the rest of a search.** The few new jobs
that come back are usually the best-matching ones you will find.

**But if two searches return the IDENTICAL list of jobs, the location filter did not take effect.**
That is a failure, not a sign the query is exhausted. Say so explicitly rather than stopping early.
Code checks this too, so do not be tempted to smooth it over.

If a search returns zero results, wait, then re-run it once before concluding there are none.

Only pass information directly visible on the card. Do not infer or fabricate missing fields —
Stage 2 will fill in the details from the job page.
'''

# What to capture and how, shared by both extractor prompts below.
# The default path: code has already read the page (linkedin_page.read_job_page), so the model
# has the text and one tool, and no browser. What goes in each field is said once, in that field's
# description (extract_openrouter.EXTRACT_PROPERTIES), not repeated here.
PAGE_EXTRACTOR_INSTRUCTIONS = '''You are a job page extractor. The user message holds the text of ONE job posting page, already read and cleaned by code; you
have no browser and need none.

Call submit_job_extract exactly once with what the page text says. Each field's description says what goes in it. Never invent a field the text does not
support; leave it empty instead.

Do not rate the job.
'''

EVALUATOR_INSTRUCTIONS_TEMPLATE = '''You are evaluating a single job posting. The user message holds facts read from the posting page, then the posting's
own text as written — you do not need to browse anywhere.
{sponsorship_section}{work_rights_section}{relocation_section}
## Workplace type
Check the `Workplace:` and `Location:` lines. Any requirement to be in an office some days a week is **hybrid**, even if the listing is badged "Remote".

- **Remote** — the expectation. No penalty.
- **Hybrid or on-site** — always a negative. Rate **4 or 5 only if BOTH**: (a) the location is one of the acceptable hybrid locations listed below; **and**
(b) the role is strong in other respects, notably compensation well above target. If either fails, rate **3 at most**.
{hybrid_locations_section}
Rate the job 1–5 based on the requirements below:
- 1 — Poor fit (missing key requirements or deal-breakers)
- 2 — Weak fit (some relevant aspects but significant gaps)
- 3 — Decent fit (meets most requirements, worth considering)
- 4 — Good fit (strong match on most criteria)
- 5 — Excellent fit (matches nearly everything)

Also produce:
- reasoning: 2–3 sentences on the fit
- summary: a short label summarising the job (used in the saved filename)
- pros: 2–4 short bullet phrases (~100 chars each) naming the concrete strengths — matching tech, seniority, compensation, domain
- warnings: 0–4 short bullet phrases naming anything that conflicts with the requirements above — salary below target, stack mismatch. Every conflict you
notice MUST appear here, even when you still rate the job highly.

## Language
Check the `Posting written in:`, `Stated working language:` and `Likely spoken languages:` lines. A posting written in another language, and a workplace whose
working language is not English, are both real frictions — factor them into the rating even when the extract you are reading has been translated into English.
A `Stated working language:` is what the posting itself says and decides the working language; a `Likely spoken languages:` line marked `local` is then only
the language of daily life where the job is anchored — a minor friction at most. A `Likely spoken languages:` line marked marginal is a remote role across a
multi-country area — also a minor friction at most.
A `LinkedIn-listed location:` line means LinkedIn's header names a different place from the posting's own `Location:`; when they name different countries,
assume neither is right.
Do not write a warning bullet for any of these: they are detected deterministically and added for you.

Do NOT write a warning about the poster being a recruiting agency or the hiring company being undisclosed — that is detected deterministically and shown in
the notification header, so a bullet would only repeat it. Being posted by an agency is **not** a reason to lower the rating; judge the role itself.

## Detected for you
Three more facts are detected deterministically and added for you. Factor each into the rating, but do not write a warning bullet that only restates it —
repeating it just duplicates the bullet in different words:
- **Workplace:** do not write a bullet stating that the role is hybrid or on-site, or whether its location is one you would commute to. Travel, or occasional
on-site customer work, is a different concern: do warn about that, unless the bullet would only restate
meetings already quoted on the `Workplace evidence:` line.
- **Contract:** do not write a bullet that only restates that the role is a contract, freelance, temporary or fixed-term position. You may still warn about
contractor-style terms the posting does not label as a contract.
- **Salary:** the structure of the pay figure is added for you — "No salary listed" when there is none, and a "Partial salary" line when the posting states
only a lower bound, only an upper bound, or a single figure. The `Salary structure:` line in the extract tells you which.
Do not write a bullet that only says the salary is missing, that the range has one end, or that the target can't be verified.
Judging the pay itself is still yours: if the figure (or its absence)
makes you think the pay is likely below target, say that in one bullet. A range whose upper bound reaches the target is on target, because the band is
negotiable: never warn about its midpoint, its lower half or its floor. Warn only when the whole range, converted if it is in another currency, sits below the
target. When a `Salary vs target:` line is present, that comparison has already been made for you: do not write a bullet about it.
'''


def build_scraper_instructions() -> str:
    """Scraper prompt with the configured search regions injected as CHIP sequences.

    Regions are a personal preference (see preferences.py), so the search list is generated
    rather than hardcoded. With no regions configured, the query runs once with no location
    filter (whatever the account defaults to).

    Filters are applied by CLICKING the chip row, never by putting `geoId`/`f_TPR` in a URL.
    Both work; only one is something a person does. Hand-assembled filter parameters are a cheap
    fingerprint for anti-automation, and this drives a real logged-in account (see the Account
    safety requirement in docs/requirements.md).

    The region must NOT go into the query text. That was the pre-2026-08-18 design and LinkedIn
    silently ignored it: every "European Union" search returned the account's home metro for days,
    which is why `geo_id` now exists purely to verify that the click landed.

    Sort order is not a coverage axis — the UI exposes no sort control. Region is.
    """
    regions = preferences.search_regions()
    date_label = SCRAPER_DATE_POSTED_LABEL
    exp_label = SCRAPER_EXPERIENCE_LABEL

    def filters_for(location: str) -> str:
        steps = []
        if location:
            steps.append(f'set **Location** to `{location}` (click the location chip, clear it, '
                         f'type it, pick the suggestion)')
        steps.append(f'set **Date posted** to `{date_label}`')
        steps.append(f'set **Experience level** to `{exp_label}`')
        return '; then '.join(steps)

    entries: list[str] = []
    if regions:
        for region in regions:
            name = region.get('name') or region.get('linkedin_location', '')
            location = str(region.get('linkedin_location', ''))
            entries.append(f'**{name}** — search `<QUERY>, remote`, then {filters_for(location)}.')
    else:
        entries.append(f'**Unfiltered** — search `<QUERY>, remote`, then {filters_for("")}.')

    search_list = '\n'.join(f'{i}. {entry}' for i, entry in enumerate(entries, start=1))
    search_min, search_max = SCRAPER_INTER_SEARCH_DELAY_SECONDS
    action_min, action_max = SCRAPER_INTER_ACTION_DELAY_SECONDS
    return SCRAPER_INSTRUCTIONS_TEMPLATE.format(
        search_count=len(entries),
        search_list=search_list,
        search_delay_min=search_min,
        search_delay_max=search_max,
        action_delay_min=action_min,
        action_delay_max=action_max,
        max_listings=SCRAPER_MAX_LISTINGS_PER_SEARCH,
        harvest_js=SCRAPER_HARVEST_JS,
        contract_js=SCRAPER_UI_CONTRACT_JS,
    )


def build_evaluator_instructions() -> str:
    '''Evaluator prompt with the configured sponsorship, relocation, and hybrid rules injected.'''
    sponsorship_section = _sponsorship_prompt_section()
    note = preferences.relocation_note()
    relocation_section = f'\n## Relocation (applies to REMOTE roles only)\n{note}\n' if note else ''

    locations = preferences.would_commute_here()
    commute_cost = (
        '- An office — hybrid, on-site, on location, in-person — means a daily commute whose '
        'travel time is NOT compensated, and it means permanently living close enough to that '
        'office. It constrains where the candidate can live AND costs them hours. Treat that as a '
        'real, substantial drawback in its own right, not a formatting detail.\n'
    )
    if locations:
        joined = ', '.join(locations)
        hybrid_locations_section = commute_cost + (
            f'- The only places worth commuting to are: {joined}.\n'
            '- Hybrid or on-site anywhere else is **not a fit** however well the role itself '
            'matches. Never rate those 4 or 5.\n'
        )
    else:
        hybrid_locations_section = commute_cost + (
            '- There is nowhere the candidate would commute to: rate every hybrid or on-site role '
            '**3 at most**.\n'
        )

    return EVALUATOR_INSTRUCTIONS_TEMPLATE.format(
        sponsorship_section=sponsorship_section,
        work_rights_section=_work_rights_prompt_section(),
        relocation_section=relocation_section,
        hybrid_locations_section=hybrid_locations_section,
    )

EXTRACT_OUTPUT_SCHEMA = {'type': 'object', 'properties': EXTRACT_PROPERTIES, 'required': list(EXTRACT_REQUIRED_FIELDS)}



# Resume discovery. Both directories are searched, but with different patterns. The save directory
# (preferences `save_dir`, default ~/Downloads) is where a new resume is actually dropped, and
# categorize_save_dir_pdfs() labels it `cat-resume-` at startup, before load_resume() runs — so only
# that precise label is trusted there, where a looser match would risk a downloaded article or a job
# posting with "resume" in its title. run_dir is where a resume is kept deliberately, either under
# the same label or hand-named `*-resume-*`. Either directory may hold a `.pdf` or a `.md`.
RESUME_SAVE_DIR_GLOBS = ('*cat-resume-*',)
RESUME_RUN_DIR_GLOBS = ('*cat-resume-*', '*-resume-*', '*-Resume-*')
RESUME_READABLE_SUFFIXES = ('.pdf', '.md')


def _read_resume(path: Path) -> str:
    '''Text of a resume: a PDF through pypdf, markdown as written.

    A docx->PDF export writes every word in its own text-showing operation, so pypdf hands back
    `word\\n word\\n word` rather than lines. Whitespace is collapsed per page and pages are joined
    by a blank line: that restores readable prose without inventing structure the PDF does not
    carry. Measured 2026-10-13 on a 3-page resume: 8190 raw chars -> 6322 collapsed, against 6606
    for the equivalent markdown conversion, with every section and keyword intact.
    '''
    if path.suffix.lower() != '.pdf':
        return path.read_text(encoding='utf-8')
    pages = [' '.join(page.split()) for page in tools_module.read_pdf_pages(path)]
    return '\n\n'.join(page for page in pages if page)


def _resume_files() -> list[Path]:
    '''Every resume-named file in the save directory and run_dir, deduplicated.

    One file can match several patterns — `cat-resume-R_Garth_Wood_Resume-2026oct8v2.docx.pdf`
    matches two of them — and a duplicate would double-count in the "N found" line.
    '''
    found: dict[Path, None] = {}
    for directory, patterns in (
        (preferences.save_dir(), RESUME_SAVE_DIR_GLOBS),
        (RUN_DIR, RESUME_RUN_DIR_GLOBS),
    ):
        for pattern in patterns:
            for path in directory.glob(pattern):
                found[path] = None
    return list(found)


def load_resume() -> str | None:
    '''Newest resume in the save directory or run_dir, or None.

    Newest by mtime ACROSS both directories, so dropping a fresh resume in Downloads supersedes one
    kept in run_dir. A `.pdf` or a `.md` is read; any other format is reported at WARNING rather
    than skipped silently, because a resume the loader cannot read is indistinguishable from there
    being no resume at all. Until 2026-10-13 only run_dir was searched and only markdown was read,
    so a resume revised in Downloads was invisible: the agent rated against a four-month-old copy
    while the current one sat unread.
    '''
    files = _resume_files()
    candidates = [p for p in files if p.suffix.lower() in RESUME_READABLE_SUFFIXES]
    unreadable = [p for p in files if p.suffix.lower() not in RESUME_READABLE_SUFFIXES]
    if unreadable:
        logger.warning(
            f'Ignoring {len(unreadable)} resume file(s) in a format this loader cannot read '
            f'(only {" or ".join(RESUME_READABLE_SUFFIXES)}): '
            + ', '.join(sorted(str(p) for p in unreadable))
        )
    if not candidates:
        return None
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    mtime = datetime.fromtimestamp(latest.stat().st_mtime).strftime('%Y-%m-%d')
    logger.info(
        f'Loaded resume ({len(candidates)} found): {latest.parent.name}/{latest.name} '
        f'(modified {mtime})'
    )
    return _read_resume(latest)


def build_system_prompt(interactive: bool) -> str:
    # Static content first (maximises cache-prefix hits across runs).
    parts = []

    if interactive:
        # Resume only needed in interactive mode; non-interactive uses JOB_REQUIREMENTS.md criteria.
        resume = load_resume()
        if resume:
            parts.append(f'--- RESUME ---\n{resume}\n--- END RESUME ---')
        else:
            message = (
                f'no resume found in {preferences.save_dir()} ({" or ".join(RESUME_SAVE_DIR_GLOBS)}) '
                f'or {RUN_DIR} ({" or ".join(RESUME_RUN_DIR_GLOBS)})'
            )
            logger.warning(f'No resume loaded: {message}')
            console.print(f'[yellow]Warning: {message}[/yellow]')

    if JOB_REQUIREMENTS_PATH.exists():
        requirements = JOB_REQUIREMENTS_PATH.read_text(encoding='utf-8')
        parts.append(f'--- JOB_REQUIREMENTS.md ---\n{requirements}\n--- END JOB_REQUIREMENTS.md ---')

    parts.append(build_interactive_instructions())

    return '\n\n'.join(parts)


def build_scraper_prompt() -> str:
    # No date needed — check_and_record_job enforces age filtering via tool.
    parts = []
    if JOB_REQUIREMENTS_PATH.exists():
        requirements = JOB_REQUIREMENTS_PATH.read_text(encoding='utf-8')
        parts.append(f'--- JOB_REQUIREMENTS.md ---\n{requirements}\n--- END JOB_REQUIREMENTS.md ---')
    parts.append(build_scraper_instructions())
    return '\n\n'.join(parts)


def build_query_generation_instructions() -> str:
    '''Query-generation prompt with the configured title preferences injected.'''
    lines = [
        'Generate short LinkedIn job search queries (2–6 words each, like a job title).',
        f'Return AT MOST {MAX_SEARCH_QUERIES} queries — each one costs two live LinkedIn searches, '
        'so they must be the highest-yield titles, not an exhaustive list of variations.',
        'The jobs I have applied to are the strongest signal of what I want: cover the title space '
        'they occupy, and include adjacent titles likely to surface similar roles I have not seen yet.',
        'Make every query a DIFFERENT role family (for example LLM / generative AI, agentic systems, '
        'applied ML, ML platform, data science), never the same title at another seniority level: '
        'LinkedIn ranks the same jobs first for "Staff AI Engineer", "Senior AI Engineer" and '
        '"Principal AI Engineer", so those searches return the same results.',
    ]
    if low := search_query_yield.low_yield_queries():
        lines.append(
            'These recent queries mostly returned jobs another query had already returned (share of '
            'their results that were new): ' + ', '.join(f'"{q}" {share:.0%}' for q, share in low.items())
            + '. Do not use them or close variants of them; choose different role families instead.')
    preferred = preferences.preferred_titles_note()
    if preferred:
        lines.append(preferred)
    excluded = preferences.excluded_title_words()
    if excluded:
        joined = ', '.join(f'"{word}"' for word in excluded)
        lines.append(
            f'Do NOT generate titles containing any of these — {joined}, or similar; those are not '
            'the roles I want.'
        )
    lines.append(
        'Prefer broad, common titles that LinkedIn actually returns results for over narrow or '
        'invented ones. Queries are job titles, not company names — never search for a company.'
    )
    return '\n'.join(lines)

QUERY_TOOL_NAME = 'submit_search_queries'
QUERY_TOOL_DESCRIPTION = 'Submit the generated list of LinkedIn job search queries.'
QUERY_TOOL_PARAMETERS = {
    'type': 'object', 'required': ['queries'], 'additionalProperties': False,
    'properties': {'queries': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'minLength': 1},
                               'description': 'LinkedIn search queries, each a job title of 2-6 words'}},
}


# Verify Source Reference: exempt — a search query is a generated choice of what to look for, not a fact about the input.
async def _generate_queries_openrouter(prompt: str, stage_stats: dict | None) -> list[str]:
    '''Query generation via the OpenRouter MCP server, as a forced function call. Raises on any failure.'''
    try:
        arguments, reply = await chat_openrouter_tool(prompt, QUERY_TOOL_NAME, QUERY_TOOL_DESCRIPTION,
                                                      QUERY_TOOL_PARAMETERS, model=model_for('query'))
    except UnusableToolCallError as ex:
        if stage_stats is not None:
            stage_stats['cost'] += ex.cost_usd
        raise
    if stage_stats is not None:
        stage_stats['cost'] += reply.cost_usd
    queries = [q.strip() for q in arguments['queries'] if q.strip()]
    if not queries:
        raise ValueError(f'query generation: every query is blank — {reply.describe()}; arguments: {arguments!r}')
    return queries


async def generate_search_queries(stage_stats: dict | None = None) -> list[str]:
    '''Derive LinkedIn search queries from resume + requirements + applied jobs.

    Provider chain: OpenRouter (glm) -> Anthropic tool-call. Capped at MAX_SEARCH_QUERIES.
    '''
    parts = []
    resume = load_resume()
    if resume:
        parts.append(f'--- RESUME ---\n{resume}\n--- END RESUME ---')
    if JOB_REQUIREMENTS_PATH.exists():
        requirements = JOB_REQUIREMENTS_PATH.read_text(encoding='utf-8')
        parts.append(f'--- JOB_REQUIREMENTS.md ---\n{requirements}\n--- END JOB_REQUIREMENTS.md ---')
    applied = tools_module.applied_jobs_summary()
    if applied:
        parts.append(
            f'--- JOBS I HAVE APPLIED TO (last {APPLIED_JOBS_HORIZON_DAYS} days) ---\n{applied}\n'
            '--- END JOBS I HAVE APPLIED TO ---'
        )
    context = '\n\n'.join(parts)

    captured: list[str] = []

    @tool(
        'submit_search_queries',
        'Submit the generated list of job search queries.',
        {
            'type': 'object',
            'properties': {
                'queries': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': (
                        f'At most {MAX_SEARCH_QUERIES} LinkedIn search queries of 2–6 words '
                        'each, e.g. ["Staff ML Engineer", "Principal AI Engineer"]'
                    ),
                },
            },
            'required': ['queries'],
        },
    )
    async def _submit(args: dict[str, Any]) -> dict:
        captured.extend(args['queries'])
        return {'content': [{'type': 'text', 'text': 'Queries submitted.'}]}

    query_server = create_sdk_mcp_server(name='query_generator', version='1.0.0', tools=[_submit])

    prompt = f'{context}\n\n{build_query_generation_instructions()}'

    provider = ''
    if route_for(model_for('query')) != 'anthropic':
        try:
            captured = await _generate_queries_openrouter(prompt, stage_stats)
            provider = route_for(model_for('query'))
        except Exception as ex:
            logger.warning(f'Stage 1a via {model_for("query")} failed, falling back to {ANTHROPIC_MODEL_NAME_MEDIUM}: {ex}')

    if not captured:
        # SDK isolation. These three default to "load whatever the interactive CLI would": the
        # docstring is explicit that setting_sources=None loads ALL sources and that "project"
        # pulls in CLAUDE.md files, strict_mcp_config=False adds every user/global MCP server, and
        # skills=None is NOT "skills off". Measured 2026-08-21: that put this repo's 67KB CLAUDE.md
        # (~17K tokens) plus nine unrelated MCP servers into a Haiku scraping session, re-read on
        # every turn. Nothing here reads project settings at runtime.

        options = ClaudeAgentOptions(
            setting_sources=[],
            strict_mcp_config=True,
            skills=[],
            tools=[],
            model=ANTHROPIC_MODEL_NAME_MEDIUM,
            system_prompt='You are a tool-calling assistant. Always respond by calling the provided tool — never respond with text.',
            mcp_servers={'query_generator': query_server},
            allowed_tools=['mcp__query_generator__submit_search_queries'],
            permission_mode='bypassPermissions',
            cwd=str(PROJECT_DIR),
        )
        try:
            full_prompt = f'{prompt}\n\nCall the submit_search_queries tool with your list.'
            async with aclosing(sdk_query(prompt=full_prompt, options=options)) as stream:
                async for msg in stream:
                    if isinstance(msg, ResultMessage):
                        cost_delta = accumulate_stage_stats(stage_stats, msg) if stage_stats is not None else None
                        print_result_stats(msg, cost_delta)
            provider = 'anthropic'
        except Exception as ex:
            raise RuntimeError(f'Stage 1a (query generation) failed: {ex}') from ex

    if not captured:
        raise ValueError('Query generation produced no queries on any provider')

    if len(captured) > MAX_SEARCH_QUERIES:
        logger.info(f'Stage 1a: trimming {len(captured)} queries to the {MAX_SEARCH_QUERIES} cap: dropped {captured[MAX_SEARCH_QUERIES:]}')
        captured = captured[:MAX_SEARCH_QUERIES]
    used_model = model_for('query') if provider else ANTHROPIC_MODEL_NAME_MEDIUM
    logger.info(
        f'Stage 1a: generated {len(captured)} search queries via {provider}/{used_model}:\n  {captured}'
    )
    return captured


def build_profile_block(reference_block: str = '') -> str:
    '''Requirements + reference profile, without rating instructions (shared by triage and rating).'''
    parts = []
    if JOB_REQUIREMENTS_PATH.exists():
        requirements = JOB_REQUIREMENTS_PATH.read_text(encoding='utf-8')
        parts.append(f'--- JOB_REQUIREMENTS.md ---\n{requirements}\n--- END JOB_REQUIREMENTS.md ---')
    if reference_block:
        parts.append(reference_block)
    return '\n\n'.join(parts)


def build_evaluator_prompt(reference_block: str = '') -> str:
    # Fully static within a run — identical for every job evaluation → maximum prompt caching.
    # No date needed — check_and_record_job enforces age filtering via tool.
    parts = []
    profile = build_profile_block(reference_block)
    if profile:
        parts.append(profile)
    parts.append(build_evaluator_instructions())
    # The system prompt is passed to the CLI as a subprocess argument; a stray
    # null byte anywhere in it makes every session fail to spawn.
    return '\n\n'.join(parts).replace('\x00', '')


def _reference_job_texts() -> list[str]:
    '''The newest MAX_REFERENCE_JOBS applied jobs, LinkedIn UI stripped, each within REFERENCE_JOB_PROMPT_MAX_CHARS.'''
    return [
        pages_to_prompt(strip_saved_page_furniture(pages), f'reference job {i}', REFERENCE_JOB_PROMPT_MAX_CHARS)
        for i, pages in enumerate(tools_module._reference_job_pages[:MAX_REFERENCE_JOBS], 1)
    ]


def reference_job_files() -> list[str]:
    '''The applied-jobs file names behind _reference_job_texts(), in the same order.'''
    return tools_module._reference_job_files[:MAX_REFERENCE_JOBS]


def build_reference_block() -> str:
    texts = _reference_job_texts()
    if not texts:
        return ''
    parts = ['--- REFERENCE JOBS (jobs I have applied to — treat as 5/5 calibration examples) ---']
    for i, text in enumerate(texts, 1):
        parts.append(f'[Reference Job {i}]\n{text}')
    parts.append('--- END REFERENCE JOBS ---')
    return '\n\n'.join(parts)


async def _summarize_references_anthropic(prompt: str, stage_stats: dict | None) -> str:
    options = ClaudeAgentOptions(
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        model=ANTHROPIC_MODEL_NAME_LOW,
        tools=[],
        permission_mode='bypassPermissions',
        output_format={
            'type': 'json_schema',
            'schema': {
                'type': 'object',
                'properties': {'summary': {'type': 'string', 'description': 'The distilled ideal-role profile'}},
                'required': ['summary'],
            },
        },
        cwd=str(PROJECT_DIR),
    )
    async with aclosing(sdk_query(prompt=prompt, options=options)) as stream:
        async for msg in stream:
            if isinstance(msg, ResultMessage):
                if stage_stats is not None:
                    accumulate_stage_stats(stage_stats, msg)
                if msg.structured_output:
                    return msg.structured_output['summary']
    raise RuntimeError('Anthropic reference summarization returned no structured output')


class ReferenceSummaryTooLongError(RuntimeError):
    '''The ideal-role profile would not fit, and cutting it is not permitted.

    Raised to STOP the run: the profile calibrates every rating in it, so rating against a
    truncated one is worse than not rating at all.
    '''


# Verify Source Reference: exempt — a summary is a condensation that feeds the rater a profile, never a gate or a figure.
async def _reference_summary_from(provider: str, prompt: str, stage_stats: dict | None) -> tuple[str, str]:
    """One provider's answer to `prompt` and the model that gave it. Raises whatever the provider raised."""
    if provider == 'openrouter':
        reply = await chat_openrouter(prompt, model=model_for('reference_summary'),
                                      timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
        if stage_stats is not None:
            stage_stats['cost'] += reply.cost_usd
        logger.debug(f'Reference summary from OpenRouter: {reply.describe()}')
        return reply.content, f'{reply.model} ({reply.provider})'
    if provider == 'ollama':
        return (await generate_local(prompt, purpose_slug=LLM_LOCAL_PURPOSE_REFERENCE_SUMMARY),
                OLLAMA_MODEL_NAME_TRIAGE)
    return await _summarize_references_anthropic(prompt, stage_stats), ANTHROPIC_MODEL_NAME_LOW


async def _ask_reference_providers(prompt: str, stage_stats: dict | None) -> tuple[str, str, str]:
    """(summary, provider, model) from the first provider that answers; ('', '', '') when all three fail.

    Provider chain: OpenRouter MCP -> local Ollama MCP -> Anthropic Haiku. Kept as a chain rather
    than a loop so the retry below can re-ask the SAME provider that produced the over-long answer.
    """
    last: Exception | None = None
    for provider in ('openrouter', 'ollama', 'anthropic'):
        try:
            summary, model = await _reference_summary_from(provider, prompt, stage_stats)
            return summary, provider, model
        except Exception as ex:
            last = ex
            logger.warning(f'Reference summary via {provider} failed: {ex}')
    logger.error(f'Reference summary failed on all providers, using full reference block: {last}')
    return '', '', ''


async def _stop_over_long_reference_summary(length: int, provider: str, reason: str) -> NoReturn:
    '''Report and abort: a profile that will not fit must not be cut down to fit.'''
    detail = (
        f'Reference summary is {length} chars, over the {REFERENCE_SUMMARY_LIMIT_CHARS}-char limit, '
        f'and re-summarizing it via {provider} {reason}'
    )
    logger.error(
        f'{detail}. STOPPING: this block calibrates every rating in the run, so a cut profile '
        f'would silently mis-rate everything after it — the sections at its end are the ones lost.'
    )
    await _send_pipeline_notification(
        f'❌ Run FAILED\n'
        f'• {detail}\n'
        f'• Nothing was truncated. The run stopped rather than rate against a cut profile.'
    )
    raise ReferenceSummaryTooLongError(detail)


async def build_reference_summary(stage_stats: dict | None = None) -> str:
    """Distill the reference jobs into a compact profile block, once per corpus (cached).

    Provider chain: OpenRouter MCP -> local Ollama MCP -> Anthropic Haiku; each failure
    logs and falls through. Falls back to the full reference block if all three fail.

    **Length is enforced by asking, never by cutting.** A model handed "at most n characters"
    routinely returns ~1.5n, so the prompt asks for `REFERENCE_SUMMARY_MAX_CHARS` and anything up to
    `REFERENCE_SUMMARY_LIMIT_CHARS` (2n) is accepted exactly as written. Over that, the SAME
    provider is asked once to re-summarize what it produced down to
    `REFERENCE_SUMMARY_RETRY_SHARE` of its length; if that call fails or still comes back over the
    limit, the run stops with a Telegram message and nothing is stored. Truncating instead is not an
    option — this block is the rater's 5/5 calibration for every job in the run, so a cut profile
    mis-rates everything after it, and the cut is always the tail: measured 2026-10-13, dropping
    806 chars removed the location/remote and compensation sections the prompt had explicitly asked
    for, leaving the profile ending mid-heading at `**Location/`.
    """
    texts = _reference_job_texts()
    if not texts:
        return ''
    combined = '\n\n'.join(f'[Reference Job {i}]\n{t}' for i, t in enumerate(texts, 1))
    corpus_hash_md5 = hashlib.md5(combined.encode('utf-8')).hexdigest()

    cache: dict = {}
    if REFERENCE_SUMMARY_CACHE_PATH.exists():
        try:
            cache = yaml.safe_load(REFERENCE_SUMMARY_CACHE_PATH.read_text(encoding='utf-8')) or {}
        except Exception as ex:
            logger.warning(f'Could not read reference summary cache {REFERENCE_SUMMARY_CACHE_PATH}: {ex}')
    cached = str(cache.get('summary') or '')
    if cache.get('hash') == corpus_hash_md5 and cached:
        if len(cached) > REFERENCE_SUMMARY_LIMIT_CHARS:
            # Written by an older build that truncated. Regenerate rather than rate against it.
            logger.warning(
                f'Reference summary cache holds {len(cached)} chars, over the '
                f'{REFERENCE_SUMMARY_LIMIT_CHARS}-char limit — regenerating it'
            )
        else:
            logger.info(f'Reference summary: cache hit ({len(combined)} chars → {len(cached)} chars, provider={cache.get("provider", "?")})')
            return _wrap_reference_summary(cached, len(texts))

    prompt = (
        f'{combined}\n\n'
        f'The postings above are jobs the candidate chose to apply to — treat them as 5/5 fit examples. '
        f'They are saved LinkedIn pages, so some also show a sidebar of OTHER jobs (titles, companies, '
        f'salaries under "More jobs") and the posting company\'s profile: ignore those listings, and take '
        f'titles, locations and pay only from each posting itself. '
        f'Distill them into ONE "ideal role profile" of at most {REFERENCE_SUMMARY_MAX_CHARS} characters: '
        f'the recurring titles/seniority, domains, tech stack, responsibilities, locations/remote patterns, '
        f'and compensation ranges. Write it as a dense reference profile for calibrating job-fit ratings, '
        f'not as prose about each individual job.'
    )

    summary, provider, model = await _ask_reference_providers(prompt, stage_stats)
    summary = summary.strip()
    if not summary:
        return build_reference_block()

    if len(summary) > REFERENCE_SUMMARY_LIMIT_CHARS:
        target = min(int(len(summary) * REFERENCE_SUMMARY_RETRY_SHARE), REFERENCE_SUMMARY_LIMIT_CHARS)
        logger.warning(
            f'Reference summary via {provider} returned {len(summary)} chars, over the '
            f'{REFERENCE_SUMMARY_LIMIT_CHARS}-char limit ({REFERENCE_SUMMARY_MAX_CHARS} was asked '
            f'for) — asking {provider} to re-summarize it to {target} chars'
        )
        retry_prompt = (
            f'{summary}\n\n'
            f'Rewrite the profile above in at most {target} characters. Keep every section and the '
            f'same density; in particular keep the recurring titles/seniority, domains, tech stack, '
            f'responsibilities, locations/remote patterns and compensation ranges. Output the '
            f'rewritten profile only, with no preamble.'
        )
        try:
            shorter, model = await _reference_summary_from(provider, retry_prompt, stage_stats)
            shorter = shorter.strip()
        except Exception as ex:
            await _stop_over_long_reference_summary(
                len(summary), provider, f'failed ({unwrap_exception(ex)})')
        if not shorter:
            await _stop_over_long_reference_summary(len(summary), provider, 'returned nothing')
        if len(shorter) > REFERENCE_SUMMARY_LIMIT_CHARS:
            await _stop_over_long_reference_summary(
                len(shorter), provider, f'returned {len(shorter)} chars, still over the limit')
        summary = shorter

    logger.info(f'Reference summary: {len(combined)} chars → {len(summary)} chars via {provider}')
    REFERENCE_SUMMARY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_SUMMARY_CACHE_PATH.write_text(
        # How it was made, for Record Rating Inputs: the cache alone said only `openrouter` until 2026-10-29.
        yaml.dump({'hash': corpus_hash_md5, 'provider': provider, 'model': model,
                   'generated_on': date.today().isoformat(), 'asked_chars': REFERENCE_SUMMARY_MAX_CHARS,
                   'sources': reference_job_files(), 'summary': summary}, default_flow_style=False, allow_unicode=True),
        encoding='utf-8',
    )
    return _wrap_reference_summary(summary, len(texts))


def _wrap_reference_summary(summary: str, num_jobs: int) -> str:
    return (
        f'--- IDEAL ROLE PROFILE (distilled from {num_jobs} jobs I applied to — treat as 5/5 calibration) ---\n'
        f'{summary}\n'
        f'--- END IDEAL ROLE PROFILE ---'
    )


# --- Runner ---

def print_thinking(text: str, *, to_console: bool = False) -> None:
    '''Show a thinking block at DEBUG; `to_console` adds the live console copy.

    Only interactive mode asks for the console copy — it is a live chat UI. On the scraping and
    Stage 2 paths the narration belongs in the run log, and a block with no text prints nothing
    either way, because a model configured to omit thinking content still emits the block and the
    bare label was ~40 empty `Thinking:` lines in one query (2026-10-13).
    '''
    if not text.strip():
        return
    display = text if len(text) <= THINKING_MAX_CHARS else text[:THINKING_MAX_CHARS] + f'\n… ({len(text) - THINKING_MAX_CHARS} more chars)'
    logger.debug(f'Thinking: {display}')
    if to_console:
        console.print(f'\n[dim italic]Thinking: {display}[/dim italic]\n')


def log_agent_text(stage: str, text: str) -> None:
    """Mirror an agent TextBlock to the run log.

    The agent loops print() their text blocks, which reaches the terminal only. That is where
    the scraper reports what it actually saw — 'these two searches returned identical
    results', 'the Remote filter did not stick', 'sign-in wall'. On 2026-08-11 a run collapsed
    from 166 listings to 7 and the model's own account of why was discarded, leaving only
    counters to diagnose from. Thinking blocks stay console-only; they are long and the
    findings live in the text blocks.
    """
    first = True
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        if stage == SCRAPER_NARRATION_STAGE and _active_narration is not None:
            _active_narration.add(line.strip(), starts_message=first)
            first = False
        else:
            logger.info(f'{stage}: {line.strip()}')


SCRAPER_NARRATION_STAGE = 'Stage 1b'
NARRATION_TIME_FORMAT = '%H:%M:%S'
_PACKAGE_LOGGER = logging.getLogger(__name__.rpartition('.')[0])


class _WarningCounter(logging.Handler):
    '''Notes each WARNING-and-above record of a query: where in its narration it fell, and whether
    any was an ERROR.'''

    def __init__(self, narration_length: Callable[[], int]) -> None:
        super().__init__(level=logging.WARNING)
        self._narration_length = narration_length
        self.positions: list[int] = []
        self.messages: list[str] = []
        self.errors = 0

    @property
    def count(self) -> int:
        return len(self.positions)

    def emit(self, record: logging.LogRecord) -> None:
        self.positions.append(self._narration_length())
        # A pointer to the line already in the log, not a second copy of it.
        first_line = record.getMessage().splitlines()[0] if record.getMessage() else ''
        stamp = datetime.fromtimestamp(record.created).strftime(NARRATION_TIME_FORMAT)
        self.messages.append(
            f'{record.levelname} at {stamp} ({record.module}.{record.funcName}): '
            f'{snippet(first_line, NARRATION_WARNING_REPLAY_MAX_CHARS)}'
        )
        if record.levelno >= logging.ERROR:
            self.errors += 1


class QueryNarration:
    """Stage 1b narration for one query, written to the run log only if the query had trouble.

    Most of it is "Let me take a snapshot" — 356 lines of a 1,125-line log on 2026-10-08. What
    the mirroring exists for (see log_agent_text) is the model's account of a query that went
    wrong, so each query's lines are held. They are written at INFO only when the query did not
    finish or raised an alert in NARRATION_CONDUCT_ALERT_KINDS, the trouble the model's own
    account can explain. A warning alone is counted on the query's summary line: on 2026-10-14
    warnings from code the model never sees released 6-50 lines a query. Every line still goes to
    DEBUG as it arrives.
    """

    def __init__(self) -> None:
        self.query: str | None = None
        self._lines: list[tuple[str, str]] = []
        # Per line: its position within the model message it came from (0 = the message's first).
        self._line_in_message: list[int] = []
        self._counter: _WarningCounter | None = None
        self._alerts_before = 0

    def begin(self, query: str) -> None:
        global _active_narration
        self.close()
        self.query = query
        self._lines = []
        self._line_in_message = []
        self._counter = _WarningCounter(lambda: len(self._lines))
        _PACKAGE_LOGGER.addHandler(self._counter)
        self._alerts_before = len(tools_module._ui_alerts)
        _active_narration = self

    def add(self, line: str, starts_message: bool = True) -> None:
        logger.debug(f'{SCRAPER_NARRATION_STAGE}: {line}')
        self._lines.append((datetime.now().strftime(NARRATION_TIME_FORMAT), line))
        self._line_in_message.append(
            0 if starts_message or not self._line_in_message else self._line_in_message[-1] + 1)

    def close(self, unfinished: bool = False) -> str | None:
        '''End the current query and write the narration its trouble calls for.

        Returns a short note when the whole narration was withheld, for the caller to fold into
        the query's summary line; None when something was written or there was nothing to write.
        '''
        global _active_narration
        if self.query is None:
            return None
        _active_narration = None
        _PACKAGE_LOGGER.removeHandler(self._counter)
        warning_positions, errors_logged = self._counter.positions, self._counter.errors
        warning_messages = self._counter.messages
        new_alerts = tools_module._ui_alerts[self._alerts_before:]
        # A resolved alert (a missing filter the model put right before the harvest) explains nothing.
        conduct = sorted({a.get('kind', '?') for a in new_alerts
                          if a.get('kind') in NARRATION_CONDUCT_ALERT_KINDS and not a.get('resolved')})
        query, lines, message_line = self.query, self._lines, self._line_in_message
        self.query, self._lines, self._line_in_message, self._counter = None, [], [], None
        if not lines:
            return None
        if not (unfinished or conduct):
            warned = (f', {len(warning_positions)} warning(s) above, {errors_logged} of them error(s)'
                      if warning_positions else '')
            return f'narration withheld ({len(lines)} line(s){warned}; DEBUG)'
        why = 'the query did not finish' if unfinished else f'alert(s): {", ".join(conduct)}'
        logger.info(f'{SCRAPER_NARRATION_STAGE}: query "{query}" narration follows ({len(lines)} line(s); {why})')
        shown = range(len(lines))
        # A warning fell after the first `position` narration lines; it is printed where it fell, so
        # the narration reads against the thing that triggered it.
        warnings_at: dict[int, list[str]] = {}
        for position, message in zip(warning_positions, warning_messages, strict=True):
            warnings_at.setdefault(position, []).append(message)
        # Past NARRATION_MESSAGE_MAX_LINES of one model message the rest is withheld and counted.
        previous = -1
        for index in shown:
            if (gap := index - previous - 1):
                logger.info(f'{SCRAPER_NARRATION_STAGE} narration: … {gap} line(s) withheld …')
            for message in warnings_at.pop(index, []):
                logger.info(f'{SCRAPER_NARRATION_STAGE} narration: ▶ {message}')
            stamp, line = lines[index]
            if message_line[index] < NARRATION_MESSAGE_MAX_LINES:
                logger.info(f'{SCRAPER_NARRATION_STAGE} narration [{stamp}]: {line}')
            elif message_line[index] == NARRATION_MESSAGE_MAX_LINES:
                rest = next((i for i in range(index + 1, len(lines)) if message_line[i] == 0), len(lines)) - index
                logger.info(f'{SCRAPER_NARRATION_STAGE} narration [{stamp}]: … {rest} more line(s) of this '
                            f'message withheld (NARRATION_MESSAGE_MAX_LINES) …')
            previous = index
        if (gap := len(lines) - previous - 1):
            logger.info(f'{SCRAPER_NARRATION_STAGE} narration: … {gap} line(s) withheld …')
        for message in warnings_at.pop(len(lines), []):
            logger.info(f'{SCRAPER_NARRATION_STAGE} narration: ▶ (after the last line) {message}')
        return None


_active_narration: QueryNarration | None = None


def print_result_stats(msg: ResultMessage, cost_delta: float | None = None, summarized_by_caller: bool = False) -> None:
    '''Console summary of one SDK result, mirrored to the log.

    `summarized_by_caller`: the caller logs this call's cost and turns on its own line, so a
    healthy result goes to DEBUG; an errored one is still logged in full at INFO.
    '''
    parts = []
    if msg.usage:
        parts.append(f"in={msg.usage.get('input_tokens', 0)} out={msg.usage.get('output_tokens', 0)}")
        cache_read = msg.usage.get('cache_read_input_tokens', 0)
        cache_write = msg.usage.get('cache_creation_input_tokens', 0)
        if cache_read or cache_write:
            parts.append(f'cache_read={cache_read} cache_write={cache_write}')
    if msg.total_cost_usd is not None:
        parts.append(f'cost=${msg.total_cost_usd:.4f}')
        if cost_delta is not None and abs(cost_delta - msg.total_cost_usd) > COST_DELTA_DISPLAY_TOLERANCE_USD:
            parts.append(f'delta=${cost_delta:.4f}')
    if parts:
        console.print(f"[dim]{' · '.join(parts)}[/dim]")
    # The console output above is rich-only and never reaches run_dir/logs/run-*.log, which is
    # why a 13x scraping cost regression went unnoticed for nine runs. Mirror it to the log,
    # with the session identity and turn count needed to tell a cumulative cost field from a
    # per-request one.
    usage = msg.usage or {}
    logger.log(
        logging.DEBUG if summarized_by_caller and not getattr(msg, 'is_error', False) else logging.INFO,
        f'Result stats: session={msg.session_id} turns={msg.num_turns} '
        f'in={usage.get("input_tokens", 0)} out={usage.get("output_tokens", 0)} '
        f'cache_read={usage.get("cache_read_input_tokens", 0)} '
        f'cache_write={usage.get("cache_creation_input_tokens", 0)} '
        f'cost_reported={msg.total_cost_usd} '
        f'cost_charged={cost_delta if cost_delta is not None else msg.total_cost_usd} '
        # is_error with subtype="success" is an HTTP-level API failure whose status lives in
        # api_error_status; without these three fields an errored result is indistinguishable
        # from a good one in the log, which is how "error result: success" stayed undiagnosable.
        f'is_error={getattr(msg, "is_error", None)} subtype={getattr(msg, "subtype", None)!r} '
        f'api_error_status={getattr(msg, "api_error_status", None)}'
    )
    if getattr(msg, 'is_error', False):
        logger.error(
            f'API error on session {msg.session_id}: status='
            f'{getattr(msg, "api_error_status", None)} subtype={getattr(msg, "subtype", None)!r} '
            f'terminal_reason={getattr(msg, "terminal_reason", None)!r} '
            f'errors={getattr(msg, "errors", None)}'
        )


# Keys that are internal bookkeeping, not reported metrics. stage_stats dicts are serialized
# straight into cost_log.jsonl, so these are stripped before logging to keep its schema stable.
# In the extraction stage's stats: reset by any read that works, never by a browser failure.
ABOUT_FAILURES_IN_A_ROW_KEY = 'about_page_failures_in_a_row'
_PRIVATE_STAGE_STAT_KEYS = (ABOUT_FAILURES_IN_A_ROW_KEY, 'session_costs',)


def new_stage_stats() -> dict:
    return {
        'cost': 0.0,
        'input_tokens': 0,
        'output_tokens': 0,
        'cache_read_input_tokens': 0,
        'cache_creation_input_tokens': 0,
        # session_id -> highest total_cost_usd seen for that session (see accumulate_stage_stats)
        'session_costs': {},
    }


def public_stage_stats(stage_stats: dict) -> dict:
    '''Strip internal bookkeeping keys so cost_log.jsonl keeps its existing stage schema.'''
    return {
        stage: {k: v for k, v in stats.items() if k not in _PRIVATE_STAGE_STAT_KEYS}
        for stage, stats in stage_stats.items()
    }


def accumulate_stage_stats(stats: dict, msg: ResultMessage) -> float:
    """Fold a ResultMessage into a stage's totals. Returns the cost actually charged."""
    if msg.usage:
        stats['input_tokens'] += msg.usage.get('input_tokens', 0)
        stats['output_tokens'] += msg.usage.get('output_tokens', 0)
        stats['cache_read_input_tokens'] += msg.usage.get('cache_read_input_tokens', 0)
        stats['cache_creation_input_tokens'] += msg.usage.get('cache_creation_input_tokens', 0)
    delta = cost_delta_for(stats, msg)
    stats['cost'] += delta
    return delta


def cost_delta_for(stats: dict, msg: ResultMessage) -> float:
    """Charge for a ResultMessage, recording it against its session.

    ``total_cost_usd`` is cumulative for the life of a session, so a stage that issues several
    requests on one shared ClaudeSDKClient (Stage 1b sends one request per search query) would
    be billed 1+2+...+N times over by naive summation. Charging only the increase over what
    that session has already reported bills each session exactly once.

    The bookkeeping is per session_id rather than a single running high-water mark because
    stages differ: Stage 1b shares one session across queries, while extraction opens a fresh
    session per job whose cumulative totals are unrelated to the previous job's.
    """
    if msg.total_cost_usd is None:
        return 0.0
    # No session id => nothing to correlate against, so treat the value as already per-request.
    if not msg.session_id:
        return msg.total_cost_usd
    session_costs = stats.setdefault('session_costs', {})
    previous = session_costs.get(msg.session_id, 0.0)
    delta = msg.total_cost_usd - previous
    if delta < 0:
        logger.warning(
            f'Session {msg.session_id} reported a lower cumulative cost '
            f'({msg.total_cost_usd}) than previously seen ({previous}); charging 0 for this '
            'request. total_cost_usd was expected to be non-decreasing within a session.'
        )
        delta = 0.0
    session_costs[msg.session_id] = max(msg.total_cost_usd, previous)
    return delta


async def run_interactive(client: ClaudeSDKClient) -> None:
    console.print('[bold cyan]Job Search Agent — Interactive Mode[/bold cyan]')
    console.print('[cyan]' + '=' * CONSOLE_BANNER_WIDTH + '[/cyan]')
    console.print('[dim]Note: On first run, you may need to log in to LinkedIn in the browser window.[/dim]')
    console.print("[dim]Type 'quit' to exit.[/dim]\n")
    console.print('[yellow]Reading your resume and job requirements - please wait ...[/yellow]')

    initial = "You have the resume and JOB_REQUIREMENTS.md in your context. Review them, then ask the user: 'Should I start the search on LinkedIn?'"
    await client.query(initial)

    while True:
        console.print('\n[bold green]Agent:[/bold green] ', end='')
        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, ThinkingBlock):
                        print_thinking(block.thinking, to_console=True)
                    elif isinstance(block, TextBlock):
                        print(block.text, flush=True)
                        log_agent_text('Interactive', block.text)
            elif isinstance(msg, ResultMessage):
                print_result_stats(msg)

        user_input = input('\n\033[1;34mYou:\033[0m ').strip()
        if user_input.lower() in ('quit', 'exit', 'q'):
            break
        if not user_input:
            continue

        await client.query(user_input)


_RATING_RE = re.compile(r'-rating_(\d+)-')


def count_new_jobs(jobs_before: set[Path]) -> tuple[int, int]:
    '''Return (num_evaluated, num_high_rated) for job files created since snapshot.'''
    jobs_after = set(RUN_DIR.glob('saved_jobs-*/job_posting-*.md'))
    new_jobs = jobs_after - jobs_before
    num_evaluated = len(new_jobs)
    num_high_rated = sum(
        1 for f in new_jobs
        if (m := _RATING_RE.search(f.name)) and should_notify_based_on_rating(int(m.group(1)))
    )
    return num_evaluated, num_high_rated


def _listings_seen() -> int:
    '''Total job listings the scraper has inspected this run (any check_and_record_job outcome).

    This counts CALLS. When two regions return the same cards it double-counts, which is exactly
    what made a collapsed region axis look like healthy coverage — see _listings_distinct.
    '''
    return sum(tools_module._check_status_counts.values())


def _listings_distinct() -> int:
    '''Distinct job listings inspected this run, regardless of how many searches surfaced them.'''
    return len(tools_module._distinct_listing_ids)


def _distinct_snapshot() -> set[str]:
    '''Copy of the distinct-id set, for before/after per-query diffing.'''
    return set(tools_module._distinct_listing_ids)


async def _human_pause(delay_range: tuple[float, float], reason: str) -> None:
    """Sleep a randomised interval to keep the scraper's access pattern human-shaped.

    Enforced in CODE, not in the prompt: within-query pacing depends on the model choosing to
    call browser_wait_for, and a model under turn pressure will skip it. Between queries there is
    no such ambiguity, so this is the one pause that always happens. The interval is drawn
    uniformly because a fixed delay is itself a robotic signature.
    """
    seconds = random.uniform(*delay_range)
    logger.debug(f'Pausing {seconds:.1f}s before {reason} (human-emulation pacing)')
    await asyncio.sleep(seconds)


def _check_status_snapshot() -> dict[str, int]:
    '''Copy of the global check_status counters, for before/after per-query diffing.'''
    return dict(tools_module._check_status_counts)


def _query_distinct_count(query: str) -> int:
    '''Distinct listings this query's own searches checked, whatever earlier queries already saw.

    The recovery pass and the low-listing alert ask "did this query harvest?", and the run-distinct
    count cannot answer that: on 2026-10-14 "Applied AI Engineer" harvested 25 cards in each region,
    all seen by earlier queries, read as 2 and was retried as "never harvested".
    '''
    return len(set().union(*(
        ids for (searched, _region), ids in tools_module._search_ids.items() if searched == query
    )))


def _check_status_delta(before: dict[str, int]) -> dict[str, int]:
    '''Per-status counts accrued since `before`; zero-delta statuses are omitted.'''
    return {
        status: count - before.get(status, 0)
        for status, count in tools_module._check_status_counts.items()
        if count - before.get(status, 0) > 0
    }


def _same_query(reported: str, base: str) -> bool:
    '''True if a report_search record belongs to this base query.

    The model reports the full search text it typed ("Principal Data Scientist, remote"), not the
    base query, so an exact match silently never fires.
    '''
    reported = (reported or '').strip().lower()
    base = (base or '').strip().lower()
    return bool(base) and (reported == base or reported.startswith(base))


def assess_run_health(funnel: dict) -> list[str]:
    """Return human-readable alerts about THIS run's discovery quality and the jobs Stage 2 could
    not rate; empty means healthy.

    A saturated run and a healthy one looked identical to the user: silence. Aug 15-18 2026
    produced 4, 4, 2 and 1 new jobs from ~300 listings each, four days in a row with no
    notification and no signal that anything had changed. The causes are separable and each is
    actionable, so the alert names which one applies rather than just saying "quiet run".
    """
    alerts: list[str] = []

    # Every switch of the run is one chain on one line: on 2026-10-14 two switches in one query
    # wrote two health lines, each restating a WARNING the log already carried.
    switches = [a for a in funnel.get('ui_alerts') or [] if a.get('kind') == 'provider_switch']
    switch_chain_reported = False
    sleeps = [a for a in funnel.get('ui_alerts') or [] if a.get('kind') == system_sleep.SYSTEM_SLEEP_ALERT_KIND]
    sleep_reported = False

    # 1. A changed page or a block. Most decisive, so it comes first.
    for alert in funnel.get('ui_alerts') or []:
        kind = alert.get('kind')
        where = f"{alert.get('query', '?')} / {alert.get('region', '?')}"
        if kind == 'blocked':
            alerts.append(f'BLOCKED by LinkedIn on {where}: "{alert.get("detail")}" — run backed off, did not retry')
        elif kind == 'contract':
            alerts.append(f'UI CHANGED on {where}: {alert.get("detail")}')
        elif kind == 'filters':
            if alert.get('resolved'):
                # Re-clicked and confirmed by a later passing report before harvest; audit §1b
                # still lists both reports, so the fail -> ok trail is not lost.
                continue
            alerts.append(f'FILTERS DID NOT APPLY on {where}: {alert.get("detail")}')
        elif kind == 'drift':
            alerts.append(f'UI drift on {where}: {alert.get("detail")}')
        elif kind == 'low_listings':
            alerts.append(f'LOW LISTING COUNT on {alert.get("query", "?")}: {alert.get("detail")}')
        elif kind == 'unverified_search':
            alerts.append(
                f'SEARCH NOT VERIFIED on "{alert.get("query", "?")}" ({alert.get("region")}): '
                f'{alert.get("detail")}'
            )
        elif kind == 'stopped_early':
            alerts.append(f'STOPPED EARLY on {alert.get("query", "?")}: {alert.get("detail")}')
        elif kind == 'local_model_missing':
            alerts.append(f'LOCAL TRIAGE DISABLED: {alert.get("detail")}')
        elif kind == 'playwright_mcp_outdated':
            alerts.append(f'BROWSER TOOLCHAIN OUTDATED: {alert.get("detail")}')
        elif kind == 'location_recommendations':
            alerts.append(f'COUNTRY LISTS: {alert.get("detail")}')
        elif kind == 'browser_restarted':
            alerts.append(f'BROWSER RESTARTED: {alert.get("detail")}')
        elif kind == 'about_pages_unreadable':
            alerts.append(f'COMPANY ABOUT PAGES UNREADABLE: {alert.get("detail")}')
        elif kind == 'browser_dead':
            alerts.append(f'BROWSER DIED, STAGE 2 STOPPED: {alert.get("detail")}')
        elif kind == 'tool_server_down':
            alerts.append(f'TOOL SERVER DOWN, STAGE 2 STOPPED: {alert.get("detail")}')
        elif kind == system_sleep.SYSTEM_SLEEP_ALERT_KIND:
            if sleep_reported:
                continue
            sleep_reported = True
            total = sum(a.get('seconds', 0) for a in sleeps) / SECONDS_PER_MINUTE
            alerts.append(
                f'MACHINE SLEPT {len(sleeps)}× ({total:.0f} min in all: '
                f'{"; ".join(a.get("detail", "") for a in sleeps)}) — calls in flight failed on resume; '
                'a lid closed on battery sleeps the machine whatever the run holds'
            )
        elif kind == 'provider_switch':
            if switch_chain_reported:
                continue
            switch_chain_reported = True
            if not all(a.get('from') and a.get('to') for a in switches):
                alerts.extend(f'SCRAPER PROVIDER SWITCHED on {a.get("query", "?")}: {a.get("detail")}'
                              for a in switches)
                continue
            chain = ' → '.join([switches[0]['from'], *(a['to'] for a in switches)])
            causes = '; '.join(dict.fromkeys(f'{a.get("query", "?")}: {a.get("reason", "")}' for a in switches))
            alerts.append(f'SCRAPER PROVIDER SWITCHED {len(switches)}× {chain} ({causes})')
        elif kind == 'provider_unpinned':
            alerts.append(f'SCRAPER PROVIDER NOT PINNED (cost is OpenRouter\'s choice): {alert.get("detail")}')
        elif kind == 'scrape_cost':
            alerts.append(f'SCRAPER COST HIGH on {alert.get("query", "?")}: {alert.get("detail")}')
        elif kind == 'local_scraper_unavailable':
            alerts.append(f'LOCAL SCRAPER MODEL UNAVAILABLE, RUN SCRAPED ON OPENROUTER: {alert.get("detail")}')
        elif kind == 'local_scraper_fallback':
            alerts.append(f'LOCAL SCRAPER FAILED QUERIES, RE-RUN ON OPENROUTER: {alert.get("detail")}')
        elif kind == 'provider_fallback':
            alerts.append(f'SCRAPER FELL BACK TO ANTHROPIC (billed at Anthropic prices): {alert.get("detail")}')
        elif kind == 'scrape_budget':
            alerts.append(f'SCRAPER FALLBACK BUDGET SPENT, QUERIES SKIPPED: {alert.get("detail")}')

    # 1b. Queries that failed outright. Deliberately ahead of saturation: saturation is measured
    #     against DISTINCT listings and is skipped entirely when there are none (`if distinct:`
    #     below), so the case where something is most obviously wrong -- every query erroring, zero
    #     listings -- produced no alert at all. On 2026-09-02 all six queries died on an OpenRouter
    #     402 and audit section 1b still read "No alerts: page structure sound, regions distinct,
    #     yield acceptable".
    failed = funnel.get('queries_failed') or {}
    if failed:
        total = funnel.get('queries_generated') or len(failed)
        first_reason = snippet(next(iter(failed.values()), ''))
        if len(failed) >= total:
            alerts.append(
                f'ALL {total} QUERIES FAILED — no search completed, so 0 listings is not "nothing '
                f'new today". First error: {first_reason}'
            )
        else:
            # A partial failure is not the 2026-09-02 shape. On 2026-09-10 one 502 cost one query
            # its second region while the other five ran normally (156 distinct listings), and the
            # all-failed wording above told the reader that no search had completed.
            names = list(failed)
            overflow = len(names) - FAILED_QUERIES_NAMED_MAX
            shown = ', '.join(names[:FAILED_QUERIES_NAMED_MAX]) + (f' +{overflow} more' if overflow > 0 else '')
            alerts.append(
                f'{len(failed)} of {total} QUERIES FAILED ({shown}) — their unfinished searches '
                f'did not run; the other {total - len(failed)} completed. First error: {first_reason}'
            )

    # 1c. Jobs Stage 2 did not rate. On 2026-11-02 a 2.3-minute tool-server outage cost 7 of 21
    #     jobs, and the summary said only "Candidates found: 21, Jobs saved: 14": the alerts above
    #     look at discovery alone, so the 7 were listed nowhere but the audit log's job table.
    errored = funnel.get('eval_error') or 0
    outage = funnel.get('tool_server_down') or 0
    # Pages never read (2026-12-21: 3 of 62, shown only in the audit log's job table).
    unread = funnel.get('extract_failed') or 0
    if not_rated := errored + outage + unread:
        total = funnel.get('candidates_queued') or not_rated
        released = funnel.get('eval_error_released') or 0
        parts = []
        if errored:
            parts.append(f'{errored} errored ({released} released for the next run, '
                         f'{errored - released} not; first error: {snippet(funnel.get("eval_error_first") or "")})')
        if outage:
            parts.append(f'{outage} kept from rating by a tool server outage (released, no release counted)')
        if unread:
            unread_released = funnel.get('extract_failed_released') or 0
            parts.append(f'{unread} whose page could not be read or extracted ({unread_released} released for the '
                         f'next run, {unread - unread_released} not): {", ".join(funnel.get("extract_failed_jobs") or [])}')
        alerts.append(f'{not_rated} of {total} JOBS NOT RATED: {"; ".join(parts)}. A released job is '
                      'rated only if a later search lists it again')

    # 1d. Jobs the primary rater failed on, rated by a fallback instead. On 2026-11-03 a
    #     --rating-model test run's primary failed all 49 ratings (an empty reply cut at the MLX
    #     sidecar's output default) and the summary did not say so: the run looked like a valid test
    #     of a model that had answered nothing.
    fallbacks = funnel.get('rating_fallback') or 0
    if fallbacks:
        rated = sum(funnel.get(f'rated_{r}', 0) for r in range(RATING_MIN, RATING_MAX + 1)) or fallbacks
        alerts.append(
            f'PRIMARY RATER FAILED {fallbacks} of {rated}: {funnel.get("rating_primary", "?")} did not '
            f'answer, a fallback rated them. First error: {snippet(funnel.get("rating_fallback_first") or "")}'
        )

    # 1e. Forced function calls that stayed unusable after an endpoint retry, per call site. On
    #     2026-12-20 26 gate-field answers and 4 role-language estimates were lost to replies whose
    #     arguments did not parse, and only the rater's share reached the summary (1d above).
    tool_calls = funnel.get('tool_call_health') or {}
    if unusable := tool_calls.get('unusable'):
        first = tool_calls.get('unusable_first') or {}
        sites = ', '.join(f'{site} {count}' for site, count in sorted(unusable.items(), key=lambda kv: -kv[1]))
        first_site = max(unusable, key=unusable.get)
        alerts.append(f'UNUSABLE TOOL CALLS {sum(unusable.values())} ({sites}): those answers were lost or went '
                      f'to a fallback. First error ({first_site}): {snippet(first.get(first_site) or "")}')
    if recovered := tool_calls.get('dsml_recoveries'):
        providers = ', '.join(f'{provider} {count}' for provider, count in sorted(recovered.items()))
        alerts.append(f'LEAKED DSML RECOVERED {sum(recovered.values())} time(s) ({providers}): the endpoint left '
                      "DeepSeek's own tool-call markup in the arguments; the answers were read from it")

    # 2. A dead region axis: two regions returning the same jobs is not "the query is exhausted".
    for query, overlap in (funnel.get('region_overlap') or {}).items():
        if overlap >= REGION_OVERLAP_ALERT_THRESHOLD:
            alerts.append(
                f'REGION OVERLAP {overlap:.0%} on "{query}" — the location filter is not '
                'separating regions, so half the searches are duplicates'
            )

    # A failed overlap question passes its card on (fail open); the user should still see it happened.
    if failed := (funnel.get('company_overlap') or {}).get('overlap_failed', 0):
        alerts.append(f'COMPANY OVERLAP FAILED {failed} time(s): those cards went on to Stage 2 unchecked against '
                      'the overlapping applied organization; see "Company overlap: could not decide" in the log')

    # 3. Saturation. Measured against DISTINCT listings; the call count double-counts a job seen
    #    in two regions and would flatter the ratio.
    distinct = funnel.get('listings_distinct') or 0
    new_jobs = (funnel.get('check_status') or {}).get('new', 0)
    if distinct:
        ratio = new_jobs / distinct
        if new_jobs < SATURATION_MIN_NEW_JOBS and ratio < SATURATION_MIN_NEW_RATIO:
            alerts.append(
                f'LOW YIELD: {new_jobs} new job(s) from {distinct} distinct listings '
                f'({ratio:.1%}) — below {SATURATION_MIN_NEW_RATIO:.0%}. The searches are '
                'returning jobs already processed; the query set or filters likely need widening'
            )
    return alerts


def attach_run_health(funnel: dict) -> list[str]:
    """Assess this run's discovery health, record it on the funnel, and log every alert.

    Called from BOTH exit paths. The zero-candidate path used to return before the main path ran
    this, so a run where every query errored reported "No alerts: page structure sound, regions
    distinct, yield acceptable" in audit section 1b and carried no NEEDS ATTENTION block in
    Telegram (2026-09-02) -- in the one branch where the alerts matter most. An alert that reaches
    neither the audit log nor the user is the most-repeated bug in this project.
    """
    funnel['tool_call_health'] = tool_call_health()
    alerts = assess_run_health(funnel)
    funnel['health_alerts'] = alerts
    for alert in alerts:
        logger.warning(f'Run health: {alert}')
    return alerts


def audit_summary_lines(funnel: dict, audit: bool) -> list[str]:
    '''Run-summary lines for the gate audit's count and a local link to the Job Audit PDF.'''
    lines = []
    if audit:
        lines.append(f"• Gate audit false negatives: {funnel.get('audit_false_negatives', 0)}")
    if funnel.get('job_audit'):
        lines.append(f"• Job Audit PDF: {Path(funnel['job_audit']).resolve().as_uri()}")
    return lines


# "KIND on SUBJECT: detail": the shape of most per-query alerts in assess_run_health.
_ALERT_ON_SUBJECT_RE = re.compile(r'^(?P<kind>[^:]+?) on (?P<subject>[^:]+?): (?P<detail>.+)$', re.DOTALL)


def health_alert_block(alerts: list[str]) -> str:
    """The Telegram/console NEEDS ATTENTION section, or '' when the run was healthy.

    Compact, because it goes to Telegram. Exact repeats are dropped. Alerts of one kind on several
    queries become one line that names every subject and shows the first one's detail as an
    example. A detail longer than HEALTH_ALERT_DETAIL_MAX_CHARS, or another alert longer than
    HEALTH_ALERT_LINE_MAX_CHARS, is cut with the cut marked. Every alert stays whole in the run log
    (attach_run_health) and the audit log. On 2026-11-23, 29 alerts made a 5799-char message: five
    kinds, each repeated per query, with the same 355-char UI-contract detail four times.
    """
    if not alerts:
        return ''
    entries: list[tuple[str, list[tuple[str, str]] | str]] = []
    groups: dict[str, list[tuple[str, str]]] = {}
    for alert in dict.fromkeys(alerts):
        match = _ALERT_ON_SUBJECT_RE.match(alert)
        if match is None:
            entries.append(('plain', alert))
            continue
        kind = match['kind']
        if kind not in groups:
            groups[kind] = []
            entries.append((kind, groups[kind]))
        groups[kind].append((match['subject'], match['detail']))
    lines = []
    for kind, value in entries:
        if isinstance(value, str):
            lines.append(snippet(value, HEALTH_ALERT_LINE_MAX_CHARS))
            continue
        subject, detail = value[0]
        if len(value) == 1:
            lines.append(f'{kind} on {subject}: {snippet(detail, HEALTH_ALERT_DETAIL_MAX_CHARS)}')
        else:
            subjects = '; '.join(dict.fromkeys(s for s, _d in value))
            lines.append(f'{kind} ×{len(value)}: {subjects} — e.g. {subject}: '
                         f'{snippet(detail, HEALTH_ALERT_DETAIL_MAX_CHARS)}')
    grouped = ' — grouped by kind, each in full in the run and audit logs' if len(lines) < len(alerts) else ''
    alert_lines = '\n'.join(f'  - {line}' for line in lines)
    return f'⚠️ NEEDS ATTENTION ({len(alerts)}{grouped}):\n{alert_lines}'


def _timestamp_date(timestamp: object) -> str:
    '''The YYYY-MM-DD date of an ISO timestamp from cost_log.jsonl. Raises ValueError if unparseable.'''
    try:
        return datetime.fromisoformat(str(timestamp)).date().isoformat()
    except ValueError as ex:
        raise ValueError(f'cost-log timestamp {timestamp!r} is not ISO 8601: {ex}') from ex


def recent_yield_history(limit: int = YIELD_HISTORY_RUNS_SHOWN) -> list[str]:
    """Last few runs' yield, read back from cost_log.jsonl, to give an alert context.

    No new state file: every run already writes its funnel there.
    """
    path = RUN_DIR / 'cost_log.jsonl'
    if not path.exists():
        return []
    rows = []
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if 'funnel' in row:
                rows.append(row)
    except Exception as ex:
        logger.warning(f'could not read yield history from {path}: {ex}')
        return []

    out = []
    for row in rows[-limit:]:
        funnel = row.get('funnel') or {}
        seen = funnel.get('listings_distinct') or funnel.get('listings_seen') or 0
        new_jobs = (funnel.get('check_status') or {}).get('new', 0)
        try:
            when = _timestamp_date(row.get('timestamp'))
        except ValueError as ex:
            logger.warning(f'Yield history row in {path} has a bad timestamp, shown raw: {ex}')
            when = str(row.get('timestamp'))
        out.append(f'{when}: {new_jobs} new / {seen}')
    return out


def _listings_distinct_per_query() -> dict[str, int]:
    """Distinct listings per completed query, for the funnel; failed queries ('error') are left out.

    Persisted so expected_listings_per_query() can estimate from distinct counts rather than from
    check_status call counts, which a recovery pass inflates.
    """
    return {q: n for q, n in tools_module._queries_searched.items() if isinstance(n, int)}


def _median(values: list[int]) -> float:
    return float(statistics.median(values))


def expected_listings_per_query(query: str, limit: int = LISTING_ESTIMATE_HISTORY_RUNS) -> tuple[float | None, str]:
    '''How many listings `query` usually yields, read back from cost_log.jsonl, plus a label.

    Median, not mean, so one bad day of zeros does not drag the expectation down. Prefers the
    distinct count (`listings_distinct_per_query`); runs before that field existed only have
    `check_status_per_query` call counts, a different unit, so the label says which one the number
    is. A query with no history falls back to the median over every query in the last `limit` runs.
    '''
    path = RUN_DIR / 'cost_log.jsonl'
    if not path.exists():
        return None, 'no history yet'
    per_run: list[tuple[dict[str, int], str]] = []
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            funnel = json.loads(line).get('funnel') or {}
            if distinct := funnel.get('listings_distinct_per_query'):
                per_run.append((distinct, 'distinct'))
            elif checked := funnel.get('check_status_per_query'):
                per_run.append(({q: sum(c.values()) for q, c in checked.items()}, 'checked'))
    except Exception as ex:
        logger.warning(f'could not read listing history from {path} for query "{query}": {ex}')
        return None, 'history unreadable'

    def label(units: set[str], where: str) -> str:
        return f"{'distinct' if units == {'distinct'} else 'listings checked'}, {where}"

    matching = [(counts[query], unit) for counts, unit in per_run if query in counts][-limit:]
    if matching:
        return (_median([n for n, _u in matching]),
                label({u for _n, u in matching}, f'median of last {len(matching)} runs'))
    recent = per_run[-limit:]
    if recent:
        return (_median([n for counts, _u in recent for n in counts.values()]),
                label({u for _c, u in recent}, 'all-query median'))
    return None, 'no history yet'


class ScraperBudgetExceededError(ProviderUnavailableError):
    '''The Anthropic scraper fallback has spent its per-run budget.

    A ProviderUnavailableError so `run_scraper` treats it the same way: abort the query loop and
    mark every unreached query as an error, rather than letting each remaining query pay for its
    own attempt.
    '''


def _anthropic_run_pass(client: ClaudeSDKClient, stage_stats: dict, max_cost_usd: float | None = None):
    """One Stage 1b request on the shared Claude Agent SDK session (the rollback path).

    With `max_cost_usd`, a request is refused once this path's own spend has reached it. Checked
    before each request, from the ResultMessage costs, so it counts only the fallback's spend and
    not the OpenRouter cost already in `stage_stats`.
    """
    spent = {'cost': 0.0}

    async def run_pass(instruction: str) -> int | None:
        if max_cost_usd is not None and spent['cost'] >= max_cost_usd:
            raise ScraperBudgetExceededError(
                f'Anthropic scraper fallback spent ${spent["cost"]:.2f}, at or over '
                f'SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD (${max_cost_usd:.2f}) — the remaining '
                'queries were not searched')
        num_turns: int | None = None
        await client.query(instruction)
        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, ThinkingBlock):
                        print_thinking(block.thinking)
                    elif isinstance(block, TextBlock):
                        log_agent_text('Stage 1b', block.text)
            elif isinstance(msg, ResultMessage):
                cost_delta = accumulate_stage_stats(stage_stats, msg)
                spent['cost'] += cost_delta
                print_result_stats(msg, cost_delta)
                num_turns = msg.num_turns
        return num_turns
    return run_pass


async def scraper_model_preflight(model: str) -> str | None:
    '''None when `model` can drive Stage 1b, otherwise why not (shape, precision floor, not installed).'''
    if problem := scrape_openrouter.scraper_model_problem(model):
        return problem
    if route_for(model) == 'openrouter':
        try:
            scrape_openrouter.min_bits_for(model)
        except KeyError as ex:
            return str(ex)
        return None
    from agentic_job_search.triage import preflight_local_model
    return await preflight_local_model(model)


async def _rerun_failed_local_queries(model: str, queries: list[str], browser_call, tool_defs: list[dict],
                                      scraping_stats: dict, before_query) -> None:
    '''Search again on SCRAPER_REMOTE_MODEL every query the local scraper `model` failed.

    run_scraper keeps a query's failure to itself (marked 'error'), so without this a local model
    that cannot finish a query loses it for the run. What the local pass recorded before failing
    stays recorded, and a listing seen twice is deduplicated by check_and_record_job.
    '''
    failed = [q for q in queries if tools_module._queries_searched.get(q) == 'error']
    if not failed:
        return
    errors = '; '.join(f'{q}: {snippet(str(tools_module._query_errors.get(q, "")))}' for q in failed)
    logger.warning(f'Stage 1b: local scraper {model} failed {len(failed)} of {len(queries)} quer(ies); '
                   f'searching them again on {SCRAPER_REMOTE_MODEL}: {errors}')
    tools_module._ui_alerts.append({
        'kind': 'local_scraper_fallback', 'query': ', '.join(failed), 'region': '(all)',
        'detail': f'{model} failed {len(failed)} of {len(queries)} quer(ies), re-run on {SCRAPER_REMOTE_MODEL}: {errors}'})
    provider_pin = await scrape_openrouter.pin_scraper_provider(SCRAPER_REMOTE_MODEL)
    await run_scraper(
        _openrouter_run_pass(browser_call, tool_defs, scraping_stats, tools_module._scrape_per_query,
                             provider_pin, model=SCRAPER_REMOTE_MODEL),
        failed, scraping_stats, before_query=before_query)


async def ensure_scraper_model_available() -> None:
    '''Hand this run's Stage 1b to SCRAPER_REMOTE_MODEL when its local scraper model cannot run.

    A down tools_llm_local or an uninstalled tag would otherwise fail every query, each after its
    pacing delay, and the run would end on the Anthropic fallback. Logged and alerted, never silent.
    '''
    import agentic_job_search.config as _config
    model = scraper_model()
    if route_for(model) != scrape_openrouter.LOCAL_ROUTE:
        return
    if (problem := await scraper_model_preflight(model)) is None:
        return
    logger.warning(f'Stage 1b: local scraper model {model} is not available ({problem}); this run '
                   f'scrapes on {SCRAPER_REMOTE_MODEL}')
    tools_module._ui_alerts.append({'kind': 'local_scraper_unavailable', 'query': '(all)', 'region': '(all)',
                                    'detail': f'{model}: {problem}; ran on {SCRAPER_REMOTE_MODEL}'})
    _config.SCRAPER_MODEL_OVERRIDE = SCRAPER_REMOTE_MODEL


def scraper_model() -> str:
    '''This run's Stage 1b model: --scraper-model when given (config.SCRAPER_MODEL_OVERRIDE), else MODEL_NAME_SCRAPER.'''
    return model_for('scraper')


def scraper_query_instruction(query: str) -> str:
    '''The user turn that opens one query's scraper conversation.'''
    return (
        f'Search LinkedIn for this ONE query only: "{query}"\n\n'
        'Run every search listed in your instructions (one per region). Search on the '
        'query text alone, then set the location, date-posted and experience-level '
        'filters by CLICKING their chips — never by putting geoId/f_TPR in the URL. Then '
        'call run_ui_contract with the region name and do what it tells you, then '
        'harvest_listings, then record_listings. Clicking filter chips is fine; never '
        'click anything in the results LIST — the card and its Dismiss button are '
        'indistinguishable to you, and a stray click destroys a real job. If anything is '
        'missing or unreadable, call report_problem and stop rather than guessing. Do not '
        'ask for permission — call the tools directly. Do not navigate to individual job '
        'pages. Stop when you have worked through the searches for this query.'
    )


def _openrouter_run_pass(browser_call, tools: list[dict], stage_stats: dict, per_query: dict,
                         provider_pin: scrape_openrouter.ProviderPin | None = None, model: str | None = None):
    '''One Stage 1b request through the function-calling loop (OpenRouter, or a local Ollama `model`).

    A FRESH conversation per request. On the Anthropic path all six queries share one transcript,
    so context per turn grew 41K -> 162K across a run and every later query paid for every earlier
    snapshot. Here the browser session persists (the page stays where it was) while the transcript
    does not, so each query starts at the floor.
    '''
    async def run_pass(instruction: str) -> int | None:
        query = tools_module._current_query or ''
        if provider_pin is not None:
            await provider_pin.start_query()   # a provider a 429 sidelined in an earlier query comes back
        session = scrape_openrouter.ScrapeSession(browser_call, query, model=model, provider_pin=provider_pin)
        try:
            await session.run(build_scraper_prompt(), instruction, tools)
        finally:
            stage_stats['cost'] += session.cost
            stage_stats['input_tokens'] += session.usage['prompt'] - session.usage['cached']
            stage_stats['output_tokens'] += session.usage['completion']
            stage_stats['cache_read_input_tokens'] += session.usage['cached']
            entry = per_query.setdefault(query, {'cost': 0.0, 'iterations': 0, 'prompt': 0, 'cached': 0,
                                                 'model_seconds': 0.0, 'elided_results': 0})
            entry['cost'] += session.cost
            entry['model_seconds'] += session.model_seconds
            entry['elided_results'] = entry.get('elided_results', 0) + session.elided_results
            entry['iterations'] += session.iterations
            entry['prompt'] += session.usage['prompt']
            entry['cached'] += session.usage['cached']
            per_million = (session.cost / session.usage['prompt'] * scrape_openrouter.PER_MILLION
                           if session.usage['prompt'] else 0.0)
            logger.info(
                f'Stage 1b: "{query}" {session.iterations} iteration(s) '
                f'prompt={format_compact_count(session.usage["prompt"])} '
                f'cached={format_compact_count(session.usage["cached"])} '
                f'out={format_compact_count(session.usage["completion"])}; '
                f'{session.cost_summary()}{session.timing_summary()}')
            estimate = provider_pin.estimate_per_million if provider_pin is not None else None
            if estimate and per_million > estimate * SCRAPER_COST_ALERT_FACTOR:
                detail = (f'${per_million:.4f}/M prompt tokens against an estimate of ${estimate:.4f}/M for '
                          f'{provider_pin.tag} (served by {", ".join(sorted(session.served_by)) or "unknown"})')
                logger.warning(f'Stage 1b: query "{query}" cost more than expected — {detail}')
                tools_module._ui_alerts.append({'kind': 'scrape_cost', 'query': query, 'region': '(all)', 'detail': detail})
        return session.iterations
    return run_pass


def make_anthropic_scraper_server(browser_call: Callable[[str, dict], Awaitable[str]]) -> McpSdkServerConfig:
    """The OpenRouter scraper's own tools (scrape_openrouter.LOCAL_TOOL_DEFS), served to the SDK.

    Both scrapers read ONE prompt, so they must expose the same tools. From 2026-08-31 the prompt
    named run_ui_contract / harvest_listings / record_listings while this path still served the old
    check_and_record_job / queue_candidate / report_search; on the 2026-09-27 and -28 fallbacks the
    model improvised, left 5-7 searches unverified and sent report_search a report it made up. Each
    tool runs the same `ScrapeSession.dispatch_local` code, over Python's own session to the shared
    browser (--shared-browser-context shares the model's current tab), so the model still never
    handles page or job data.
    """
    session = scrape_openrouter.ScrapeSession(browser_call, '')

    def wrap(definition: dict):
        function = definition['function']

        @tool(function['name'], function['description'], function['parameters'])
        async def handler(args: dict) -> dict:
            session.query = tools_module._current_query or ''
            text = await session.dispatch_local(function['name'], args)
            return {'content': [{'type': 'text', 'text': text}]}
        return handler

    return create_sdk_mcp_server(
        name='job_scraper', version='1.0.0', tools=[wrap(d) for d in scrape_openrouter.LOCAL_TOOL_DEFS])


async def _run_anthropic_scraper(playwright_mcp: dict, queries: list[str], stage_stats: dict) -> None:
    """The Claude Agent SDK scraper: the rollback path when OpenRouter is unavailable.

    It shares the OpenRouter scraper's prompt, so it serves the same tools
    (make_anthropic_scraper_server); only how one request is executed differs.
    """
    async with mcp_session(playwright_mcp['url']) as browser_call:
        await _run_anthropic_scraper_session(playwright_mcp, browser_call, queries, stage_stats)


async def _run_anthropic_scraper_session(playwright_mcp: dict, browser_call, queries: list[str],
                                         stage_stats: dict) -> None:
    options = ClaudeAgentOptions(
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        tools=[],
        system_prompt=build_scraper_prompt(),
        mcp_servers={
            'playwright': playwright_mcp,
            'job_scraper': make_anthropic_scraper_server(browser_call),
        },
        permission_mode='bypassPermissions',
        # Removes these from the model's context entirely. allowed_tools would NOT — it only
        # auto-grants permission, which bypassPermissions already does. See the constant.
        disallowed_tools=SCRAPER_DISALLOWED_BROWSER_TOOLS,
        cwd=str(PROJECT_DIR),
        model=ANTHROPIC_MODEL_NAME_LOW,
        max_turns=SCRAPER_MAX_TURNS_PER_QUERY,
        # The SDK's own ceiling stops a runaway query mid-flight; the run_pass check stops the
        # next query from starting. Both read the one constant.
        max_budget_usd=SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD,
    )
    async with ClaudeSDKClient(options) as scraper:
        try:
            await run_scraper(
                _anthropic_run_pass(scraper, stage_stats, SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD),
                queries, stage_stats)
        except ScraperBudgetExceededError as ex:
            logger.warning(f'Stage 1b: {ex}')
            tools_module._ui_alerts.append(
                {'kind': 'scrape_budget', 'query': '(all)', 'region': '(all)', 'detail': str(ex)})


async def run_scraper(run_pass: Callable[[str], Awaitable[int | None]], queries: list[str], stage_stats: dict,
                      before_query: Callable[[], Awaitable[None]] | None = None) -> None:
    """Stage 1: haiku scraper collects candidates from LinkedIn search results.

    ONE REQUEST PER QUERY, on a SINGLE shared session. Two constraints have to hold at once:

    - max_turns applies per request, not per session. Sending every query in one request
      lets the first few exhaust the budget (each check_and_record_job / queue_candidate
      call burns a turn) so the rest are never searched at all — while still being reported
      as "0 jobs", indistinguishable from "searched and found nothing". One request per
      query gives each its own turn budget.
    - The Playwright browser must not be re-attached per query. Opening a fresh
      ClaudeSDKClient for each query makes later sessions fail with "browser is in use"
      against the shared browser context, which looks exactly like an auth wall in the logs.

    Discovery resilience: if a query inspects fewer than SCRAPER_MIN_LISTINGS_PER_QUERY
    listings, retry it once; otherwise, if a configured region went unverified (no report_search),
    run one pass for that region alone. Only a query still below SCRAPER_ALERT_MIN_LISTINGS_PER_QUERY after
    that retry raises a `low_listings` alert, carrying the query's historical median. The two
    failure shapes need opposite corrections:

    - ZERO listings is the signature of an auth wall, block page, or empty results shell.
      Retry with the region text dropped.
    - A HANDFUL of listings means the page loaded but the listings were never walked. On
      2026-08-11 every query returned exactly one listing: LinkedIn's AI-powered results list
      exposes no job ids, so only the preselected card was identifiable, and the model stopped
      after 10 of 90 turns. A `seen == 0` trigger sails straight past that.

    Pacing: queries are separated by a randomised pause. This is a real logged-in account, and
    a flagged or banned account ends the whole job search — so pacing is enforced here in code
    rather than left to the model, which under turn pressure will skip a prompted wait.

    `run_pass(instruction) -> num_turns | None` is supplied by the caller, so everything in this
    function — the per-query loop, pacing, the region-verification check, the low-yield recovery
    pass — is shared between the OpenRouter and Anthropic scrapers rather than duplicated. The two
    differ only in how one request is executed.

    `before_query()`, when given, runs before every query after the first (after its pause): the
    point where the browser may be recycled, since each query starts from a fresh search page.
    """
    narration = QueryNarration()
    try:
        await _run_scraper_queries(run_pass, queries, narration, before_query)
    finally:
        # Still open here means an exception left the loop mid-query: write what the model said.
        narration.close(unfinished=True)


def _expected_regions() -> list[str]:
    '''The region names every query is searched in, in configured order.'''
    return [
        str(r.get('name') or r.get('linkedin_location', '')) for r in preferences.search_regions()
    ] or ['(unfiltered)']


def _unverified_regions(query: str) -> list[str]:
    '''The configured regions with no report_search for `query` yet, in configured order.'''
    expected_regions = _expected_regions()
    reported = {
        str(rec.get('region', '')) for rec in tools_module._search_reports
        if _same_query(rec.get('query', ''), query)
    }
    return [r for r in expected_regions if r not in reported]


async def _run_scraper_queries(run_pass: Callable[[str], Awaitable[int | None]], queries: list[str],
                               narration: QueryNarration,
                               before_query: Callable[[], Awaitable[None]] | None = None) -> None:
    """The per-query loop of `run_scraper`, which owns the narration's lifetime."""
    # A query that failed on an unreachable tool server is run again, once, when the server is
    # back; a server that stayed down past the wait is not waited for again (2026-11-02).
    outage_retried: set[str] = set()
    outage_gave_up: set[str] = set()
    i = 0
    while i < len(queries):
        query = queries[i]
        i += 1
        logger.debug(f'Stage 1b: query {i}/{len(queries)} — "{query}"')
        narration.begin(query)
        if i > 1:
            await _human_pause(SCRAPER_INTER_QUERY_DELAY_SECONDS, f'query {i}/{len(queries)}')
            if before_query is not None:
                await before_query()
        tools_module._current_query = query
        # A query re-run by the Anthropic fallback must not keep the error the aborted OpenRouter
        # loop stamped on it: on 2026-09-28 four queries that the fallback searched in full were
        # still reported as "4 of 6 QUERIES FAILED".
        tools_module._query_errors.pop(query, None)
        if tools_module._queries_searched.get(query) == 'error':
            del tools_module._queries_searched[query]
        before = _check_status_snapshot()
        before_distinct = _distinct_snapshot()
        try:
            turns = await run_pass(scraper_query_instruction(query))
        except ProviderUnavailableError as ex:
            # Systemic, not per-query: the provider is refusing every call, so the remaining
            # queries would each fail identically -- after paying their full human-emulation
            # pacing delay first. Abort the loop so the caller can fall back to the Anthropic
            # scraper, which is what the 2026-09-02 run should have done and could not, because
            # the handler below swallowed the 402 and let run_scraper return normally.
            logger.error(
                f'Stage 1b: provider unavailable on query "{query}" ({ex}) — aborting the query '
                f'loop after {i} of {len(queries)} so the caller can fall back'
            )
            # A query the loop never reached must not read as "searched, found nothing" in the
            # audit log; _queries_searched is what sections 2 and 3 report from.
            if partial := _check_status_delta(before):
                tools_module._check_status_per_query[query] = partial
            for pending in queries[i - 1:]:
                tools_module._queries_searched.setdefault(pending, 'error')
                tools_module._query_errors.setdefault(pending, str(ex))
            raise
        except Exception as ex:
            outage_url = tool_server.outage_url(ex)
            if outage_url and query not in outage_retried and outage_url not in outage_gave_up:
                if await tool_server.wait_until_up(outage_url, f'Stage 1b query "{query}"'):
                    # Searches already done are searched again; what they recorded is already
                    # queued and now dedupes as already_processed.
                    logger.warning(f'Stage 1b: query "{query}" failed on {outage_url} '
                                   f'({type(ex).__name__}: {ex}); running it again from the start')
                    outage_retried.add(query)
                    narration.close()
                    i -= 1
                    continue
                outage_gave_up.add(outage_url)
            # One failed query must not abort the remaining ones.
            logger.warning(f'Stage 1b: query "{query}" failed: {ex}')
            tools_module._queries_searched[query] = 'error'
            tools_module._query_errors[query] = str(ex)
            # What it recorded before failing is real and already queued for Stage 2. Dropping it
            # left audit §3 reading "error | 0 listings | 2 queued" on 2026-09-10.
            if partial := _check_status_delta(before):
                tools_module._check_status_per_query[query] = partial
            narration.close()
            continue

        delta = _check_status_delta(before)
        # DISTINCT, not the sum of call counts: two regions returning the same cards would
        # otherwise read as double coverage and push a collapsed query away from this retry.
        seen = len(_distinct_snapshot() - before_distinct)
        calls = sum(delta.values())
        # Harvest health is judged on what THIS query checked; `seen` (new to the run) is coverage.
        query_seen = _query_distinct_count(query)
        first_pass_seen = query_seen
        recovered = query_seen < SCRAPER_MIN_LISTINGS_PER_QUERY
        missing_after_first_pass = _unverified_regions(query)
        retry_instruction = None
        if recovered:
            if query_seen == 0:
                logger.warning(
                    f'Stage 1b: query "{query}" inspected 0 distinct listings — retrying once '
                    'without the location filter (possible auth wall, block page, or empty shell).'
                )
                retry_instruction = (
                    f'That search surfaced no job listings at all for "{query}" — the results list was '
                    'empty or you hit a sign-in / verification wall.\n\n'
                    'If it was a CAPTCHA, a verification challenge, or an "unusual activity" notice: do '
                    'NOT retry. Say what you saw and stop — pushing through a block is the one thing '
                    'that can end this account.\n\n'
                    'Otherwise retry once: load '
                    f'https://www.linkedin.com/jobs/search-results/?keywords={quote_plus(query + ", remote")}&f_SAL= '
                    'and this time apply NO location filter at all — leave the location chip on '
                    'whatever it defaults to, and set only Date posted and Experience level. State '
                    'the result count you actually see, then walk the listings as instructed. If '
                    'you STILL see a wall or genuinely zero results, say so explicitly and stop.'
                )
            else:
                logger.warning(
                    f'Stage 1b: query "{query}" inspected only {query_seen} listing(s) '
                    f'(below {SCRAPER_MIN_LISTINGS_PER_QUERY}) — retrying once; the results list was '
                    'likely never harvested.'
                )
                retry_instruction = (
                    f'The query "{query}" inspected only {query_seen} job listing(s). A real search returns '
                    'roughly 25 on the first page, so the results list was not actually harvested.\n\n'
                    'Retry now: scroll the results list to load the cards, then call '
                    'harvest_listings and then record_listings. Report the count harvest_listings '
                    'returned.\n\n'
                    'Do NOT click anything in the results list to work around this. The card and its '
                    'Dismiss button are the same element to you, and clicking destroys a real job. If '
                    'the harvest returns an error or zero jobs while results are visible on screen, '
                    'the markup has changed — say so and stop.\n\n'
                    'Stop immediately if a challenge or verification page appears. If two searches '
                    'return the identical list of jobs, the location filter is not applying — say '
                    'so explicitly rather than treating the query as exhausted.'
                )
        elif missing_after_first_pass:
            # A first pass that harvested one region and ran out of iterations setting up the next
            # left that region unsearched in 4 of 5 runs over 2026-11-17..23, and only the low-yield
            # case had a second pass. Each pass has its own iteration budget (2026-11-24).
            regions_text = ', '.join(missing_after_first_pass)
            logger.warning(
                f'Stage 1b: query "{query}" never verified {regions_text} on its first pass '
                f'({query_seen} listing(s) inspected) — one recovery pass for that region only.'
            )
            retry_instruction = (
                f'Continue the query "{query}": the search for {regions_text} was never verified '
                '(no report_search for it), so it did not count. Run ONLY that search now; the other '
                'region is done and must not be searched again.\n\n'
                'Open a fresh results page on the query text alone, then re-click EVERY filter chip, '
                'location included: the location chip keeps displaying the previous region after a '
                'navigation while the filter is gone. Set location, date posted and experience level '
                'by clicking their chips, never by putting geoId/f_TPR in the URL. Then call '
                'run_ui_contract with the region name and do what it tells you, then '
                'harvest_listings, then record_listings.\n\n'
                'Never click anything in the results LIST: the card and its Dismiss button are the '
                'same element to you, and a stray click destroys a real job. Stop immediately if a '
                'challenge or verification page appears.'
            )
        if retry_instruction is not None:
            await _human_pause(SCRAPER_INTER_SEARCH_DELAY_SECONDS, 'the recovery pass')
            try:
                await run_pass(retry_instruction)
            except Exception as ex:
                logger.warning(f'Stage 1b: recovery pass for "{query}" failed: {type(ex).__name__}: {ex}')
            delta = _check_status_delta(before)
            # Recompute BOTH the same way the first pass did (line ~1406). Reassigning `seen` to a
            # call count here produced the impossible "100 distinct listing(s) of 50 checked", and
            # fed a call count into _queries_searched -- inflating apparent coverage for exactly
            # the queries that needed rescuing, which is the "saturated run looks healthy" shape.
            seen = len(_distinct_snapshot() - before_distinct)
            calls = sum(delta.values())
            query_seen = _query_distinct_count(query)

        # Every configured region must actually be searched, and each search must have been
        # verified. Both are prompted steps, and a model skips prompted steps: on the first live
        # run report_search was called 5 times across 12 expected searches, and one query searched
        # only one of its two regions -- with turn budget to spare (49 of 260), so this is choice,
        # not starvation. An unverified search is silently unfiltered, which is the whole failure
        # this guard exists to catch, so the omission itself has to be loud.
        #
        # Judged AFTER the recovery pass: on 2026-09-28 a first pass that never started raised
        # this for both regions, the recovery pass then verified both, and the alert stayed.
        missing = _unverified_regions(query)
        if missing:
            logger.warning(
                f'Stage 1b: query "{query}" never verified {len(missing)} of '
                f'{len(_expected_regions())} region(s): {", ".join(missing)} — the search either did '
                'not run or ran without its filters confirmed.'
            )
            tools_module._ui_alerts.append({
                'kind': 'unverified_search', 'query': query, 'region': ', '.join(missing),
                'detail': f'no report_search for {", ".join(missing)} — search unrun or unverified',
            })

        if query_seen < SCRAPER_ALERT_MIN_LISTINGS_PER_QUERY:
            expected, basis = expected_listings_per_query(query)
            expected_text = f'expected ~{expected:g} ({basis})' if expected is not None else basis
            first_pass_text = (f'after recovery (first pass {first_pass_seen}' if recovered
                               else '(no recovery pass')
            tools_module._ui_alerts.append({
                'kind': 'low_listings', 'query': query, 'region': '(all)',
                'detail': f'only {query_seen} distinct listing(s) {first_pass_text}; '
                          f'below {SCRAPER_ALERT_MIN_LISTINGS_PER_QUERY}) — {expected_text}',
            })

        tools_module._queries_searched[query] = seen
        tools_module._check_status_per_query[query] = delta
        # Too few turns means the scraper bailed before completing even one harvest cycle
        # (navigate, snapshot, scroll, evaluate, then a record call per listing).
        #
        # This is an ABSOLUTE floor, not a fraction of the budget. A fraction was wrong: the
        # budget is sized for the worst case, so `budget // 3` fired on every healthy query once
        # harvesting replaced click-to-reveal and a full query legitimately took ~50 of 180 turns.
        # A warning that fires on success trains the reader to ignore it.
        #
        # A short first pass the recovery pass made good (enough listings, every region verified)
        # needs nobody's attention: logged, not alerted (2026-09-28).
        if (turns is not None and turns < SCRAPER_MIN_TURNS_PER_QUERY
                and query_seen >= SCRAPER_MIN_LISTINGS_PER_QUERY and not missing):
            logger.info(
                f'Stage 1b: query "{query}" used only {turns} turns on its first pass (expected at '
                f'least {SCRAPER_MIN_TURNS_PER_QUERY}); the recovery pass completed it '
                f'({seen} distinct listing(s), every region verified) — no alert.'
            )
        elif turns is not None and turns < SCRAPER_MIN_TURNS_PER_QUERY:
            logger.warning(
                f'Stage 1b: query "{query}" used only {turns} turns on its first pass (expected at '
                f'least {SCRAPER_MIN_TURNS_PER_QUERY}) — it stopped before completing a harvest '
                'cycle, which usually means it treated repeated or empty results as "done".'
            )
            tools_module._ui_alerts.append({
                'kind': 'stopped_early', 'query': query, 'region': '(all)',
                'detail': f'used only {turns} turns (expected >= {SCRAPER_MIN_TURNS_PER_QUERY}) '
                          '— stopped before completing a harvest cycle',
            })
        withheld = narration.close()
        logger.info(
            f'Stage 1b: "{query}": {seen} distinct of {calls} checked '
            f'[{tools_module.format_status_counts(delta)}], '
            f'{tools_module._candidates_per_query.get(query, 0)} queued'
            + (f'; {withheld}' if withheld else '')
        )

    logger.info(
        f'Stage 1b complete: {len(queries)} quer(ies) searched, {_listings_seen()} listing(s) inspected, '
        f'{len(tools_module._candidates)} candidate(s) queued'
    )


def record_query_yield(queries: list[str]) -> None:
    '''Log what each query added that no earlier query of the run had, against its earlier runs,
    and keep it in run_dir/search_query_yield.yaml for Stage 1a (Search Query Yield, 2026-12-04).'''
    per_query = {}
    for query in queries:
        seen = tools_module._queries_searched.get(query)
        counts = tools_module._check_status_per_query.get(query) or {}
        checked = sum(counts.values())
        if not isinstance(seen, int) or not checked:
            continue
        per_query[query] = (checked, seen, counts.get('new', 0))
        before = search_query_yield.previous_share(query)
        logger.info(f'Stage 1b yield: "{query}" — {seen} of {checked} listing(s) new to this run '
                    f'({seen / checked:.0%}), {counts.get("new", 0)} new to the pipeline'
                    + (f'; {before:.0%} over its earlier runs' if before is not None else '; first run on record'))
    search_query_yield.record_run(per_query)


# --job-and-company-pages-via: how Stage 2 reads job and company pages this run (LINKEDIN_PAGE_READERS), set once in main().
_job_and_company_pages_via = LINKEDIN_PAGE_READER_DEFAULT
# The read-ahead of this run's job pages (Exa fetches or signed-out pages), started before Stage 1b
# (run_non_interactive); None on the signed-in browser path and outside a scheduled run.
_prefetcher: JobPagePrefetcher | None = None


def make_job_page_prefetcher(reader_name: str, extraction_stats: dict) -> JobPagePrefetcher | None:
    '''The read-ahead for `reader_name` (LINKEDIN_PAGE_READERS) with that reader's policy; None for
    the signed-in browser, which is not read ahead.

    Signed-out scrapes LinkedIn from this machine: one page at a time, behind its own pacer, never
    parked. Exa fetches from its own servers: several at once, and a page it has no content for yet
    is parked and asked again later (single-attempt fetches, so no 20 s sleep holds a read slot).
    '''
    if reader_name == LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET:
        return JobPagePrefetcher(lambda: tools_module._candidates, read_job_page_signed_out, 'Signed-out',
                                 concurrency=JOB_PAGE_PREFETCH_SIGNED_OUT_CONCURRENCY)
    if reader_name == LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
        return JobPagePrefetcher(lambda: tools_module._candidates,
                                 lambda candidate: fetch_job_page(candidate, extraction_stats, attempts=1), 'Exa',
                                 concurrency=JOB_PAGE_PREFETCH_EXA_CONCURRENCY,
                                 not_ready=lambda ex: isinstance(ex, ExaPageNotReadyError),
                                 retry_delays=JOB_PAGE_PREFETCH_RETRY_DELAYS_SECONDS,
                                 waiting_retry_delay=PAGE_FETCH_RETRY_DELAY_SECONDS)
    return None


async def read_page(candidate: dict, playwright_mcp_url: str, stage_stats: dict) -> JobPage | None:
    """Read one posting's page in code (see linkedin_page). None — logged here — when the browser failed."""
    try:
        if _job_and_company_pages_via == LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
            # Fetched by Exa, not from this machine: no LinkedIn pacing applies. Usually fetched
            # already, while Stage 1b searched; its retries cost Stage 2 nothing then.
            prefetched = await _prefetcher.page(candidate) if _prefetcher is not None else None
            page = await read_job_page_exa(candidate, stage_stats, prefetched)
        elif _job_and_company_pages_via == LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET:
            # Paced by linkedin_signed_out.pacer, not by the inter-job pause.
            page = await (_prefetcher.page(candidate) if _prefetcher is not None
                          else read_job_page_signed_out(candidate))
        else:
            await _human_pause(preferences.stage2_inter_job_delay_seconds(),
                               f"the job page of {candidate.get('job_id')}")
            async with mcp_session(playwright_mcp_url) as call:
                page = await read_job_page(candidate, call, stage_stats)
        raw_txt = tools_module.raw_posting_path(candidate)
        raw_html = raw_txt.with_suffix('.html')
        job_trace.record('page_read', url=candidate.get('url'), source=page.source if page else None,
                         chars=len(page.model_text) if page else 0, removed=page.removed if page else [],
                         dom_chars=page.dom_chars if page else 0, removed_chars=page.removed_chars if page else 0,
                         posting_company=page.posting_company if page else '',
                         company_url=company_page_url(page.company_slug) if page else '',
                         raw_html=str(raw_html), raw_html_bytes=raw_html.stat().st_size if raw_html.exists() else None,
                         raw_posting=str(raw_txt), raw_posting_bytes=raw_txt.stat().st_size if raw_txt.exists() else None,
                         text=page.model_text if page else '')
        return page
    except LinkedInBlockedError:
        raise
    except Exception as ex:
        if tool_server.outage_url(ex):
            raise   # the OpenRouter tool server is down (Exa path): Stage 2 waits it out, the job is not failed
        job_trace.record('page_read', url=candidate.get('url'), error=unwrap_exception(ex))
        logger.warning(
            f"Reading the page failed for {candidate['company']} — {candidate['title']} "
            f"({candidate_reference(candidate)}, {candidate.get('url')}): {unwrap_exception(ex)}"
        )
        return None


async def identify_poster(
    slug: str, candidate: dict, playwright_mcp_url: str, stage_stats: dict
) -> CompanyIdentity | None:
    '''The poster's identity from its LinkedIn About page, cached per slug once, ever.

    None — logged here — when the page could not be read; the caller then identifies the company
    by name. A challenge page raises LinkedInBlockedError, which stops Stage 2.
    '''
    if cached := company_domain.cached_identity_for_slug(slug):
        return cached
    if company_domain.about_page_unreadable(slug):
        logger.debug(f"Company identity: the About page of {slug} ({candidate['company']}) was already found "
                     f'unreadable, not visiting it again')
        return None
    failures_in_a_row = stage_stats.get(ABOUT_FAILURES_IN_A_ROW_KEY, 0)
    if failures_in_a_row >= COMPANY_ABOUT_MAX_CONSECUTIVE_FAILURES:
        logger.debug(f'Company identity: About page reads are stopped for this run, skipping {slug}')
        return None
    if _job_and_company_pages_via == LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER and not COMPANY_ABOUT_PAGE_VIA_SIGNED_IN_BROWSER:
        logger.debug(f"Company identity: {slug} ({candidate['company']}) by name; the About page is not read "
                     'through the signed-in browser (COMPANY_ABOUT_PAGE_VIA_SIGNED_IN_BROWSER), and --job-and-company-pages-via is '
                     f'{_job_and_company_pages_via}')
        return None
    if _job_and_company_pages_via != LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
        await _human_pause(COMPANY_ABOUT_PAGE_DELAY_SECONDS, f'the LinkedIn company page of {slug}')
    try:
        if _job_and_company_pages_via == LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
            about = await read_company_page_exa(slug, stage_stats)
        elif _job_and_company_pages_via == LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET:
            about = await read_company_page_signed_out(slug)
        else:
            async with mcp_session(playwright_mcp_url) as call:
                about = await read_company_about(slug, call)
    except LinkedInBlockedError:
        raise
    except NotAnAboutPageError as ex:
        logger.warning(f"Company identity: {candidate['company']}: not an About page, identifying the company "
                       f'by name instead and not visiting {slug} again: {ex}')
        company_domain.record_about_page_unreadable(slug, str(ex))
        failures_in_a_row += 1
        stage_stats[ABOUT_FAILURES_IN_A_ROW_KEY] = failures_in_a_row
        if failures_in_a_row >= COMPANY_ABOUT_MAX_CONSECUTIVE_FAILURES:
            detail = (f'{failures_in_a_row} pages in a row were not About pages, so no more were visited this run '
                      f'(last: {ex}). If LinkedIn changed the page, fix parse_company_about, then remove the '
                      f'`source: {company_domain.SOURCE_ABOUT_UNREADABLE}` entries from company_identities.yaml')
            logger.error(f'Company identity: {detail}')
            tools_module._ui_alerts.append(
                {'kind': 'about_pages_unreadable', 'query': '(Stage 2)', 'region': '(all)', 'detail': detail})
        return None
    except Exception as ex:
        logger.warning(f"Company identity: the About page of {slug} ({candidate['company']}) could not be "
                       f'read, identifying the company by name instead: {unwrap_exception(ex)}')
        return None
    stage_stats[ABOUT_FAILURES_IN_A_ROW_KEY] = 0
    identity = await company_domain.record_linkedin_identity(
        slug, about.name, about.website, about.parent_name, about.parent_slug, stage_stats,
        affiliated=about.affiliated, page_url=about.page_url, source=about.source)
    logger.info(f'Company identity: LinkedIn {slug} {identity.describe_quoted()}')
    logger.debug(f"Company identity: {candidate['company']} is {identity.describe()} (LinkedIn {slug})")
    return identity


async def read_applied_company_page(slug: str, company: str, stage_stats: dict | None = None) -> None:
    '''Read an applied company's LinkedIn page into the identity cache, for its Applied Organization
    record (Build Applied Organization Record), the way Stage 2 reads a poster's page. Not through the
    signed-in browser: the records are built before the browser starts.'''
    if _job_and_company_pages_via == LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER:
        logger.debug(f'Applied organizations: {company} ({slug}): its page is not read through the signed-in '
                     f'browser; its record uses the cached pages only')
        return
    stage_stats = stage_stats if stage_stats is not None else {}
    if _job_and_company_pages_via == LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
        await identify_poster(slug, {'company': company}, '', stage_stats)
        return
    async with _applied_company_page_lock:   # our own GETs to LinkedIn: one at a time, each paced
        await identify_poster(slug, {'company': company}, '', stage_stats)


async def read_recommended_job_company_slug(url: str, job_id: str, company: str, stage_stats: dict | None = None) -> str:
    '''The company slug a recommended job's page links to, for an applied company's record when nothing
    else links it to a page; '' (logged) when the page gives none. Through Exa first (on the Exa path);
    when Exa has no page or no company link, one paced cookie-free GET of the public page. Never through
    the signed-in browser: the records are built before the browser starts. After LinkedIn refuses a
    signed-out read, no more are made for the records this run (never retry into a challenge).'''
    global _applied_signed_out_refused
    if _job_and_company_pages_via == LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER:
        logger.debug(f'Applied organizations: {company}: recommended job {url} not read ({_job_and_company_pages_via})')
        return ''
    if _job_and_company_pages_via == LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER:
        try:
            fetch = await fetch_job_page({'url': url, 'job_id': job_id, 'company': company}, stage_stats or {})
        except Exception as ex:
            logger.warning(f'Applied organizations: {company}: Exa could not read recommended job {url} for its '
                           f'company link, trying a signed-out read: {unwrap_exception(ex)}')
        else:
            if slug := job_company_slug(str(fetch.reply.get('content') or '')):
                return slug
            logger.info(f'Applied organizations: {company}: recommended job {url} shows no company link via Exa, '
                        f'trying a signed-out read')
    if _applied_signed_out_refused:
        logger.info(f'Applied organizations: {company}: recommended job {url} not read signed out: LinkedIn refused '
                    f'an earlier signed-out read this run')
        return ''
    try:
        async with _applied_company_page_lock:
            slug = await read_job_company_slug_signed_out(url, job_id)
    except LinkedInBlockedError as ex:
        _applied_signed_out_refused = True
        logger.warning(f'Applied organizations: LinkedIn refused a signed-out read of recommended job {url} '
                       f'({company}); no more signed-out reads for the records this run: {unwrap_exception(ex)}')
        return ''
    except Exception as ex:
        logger.warning(f'Applied organizations: {company}: could not read recommended job {url} signed out for its '
                       f'company link: {unwrap_exception(ex)}')
        return ''
    if not slug:
        logger.info(f'Applied organizations: {company}: recommended job {url} shows no company link signed out')
    return slug


# Signed-out reads of applied companies' pages run one at a time (the records build concurrently).
_applied_company_page_lock = asyncio.Lock()
_applied_signed_out_refused = False   # set when LinkedIn refuses one: no more signed-out record reads


async def read_page_for_extract(
    candidate: dict, playwright_mcp_url: str, stage_stats: dict, browser: BrowserServer | None = None,
) -> JobPage | None:
    '''Stage 2's read of a job page: read_page, and once more when that failed (STAGE2_PAGE_READS).

    The page must reach Stage 2 itself, not only the extract fallback: before 2026-11-07 a failed first
    read went to extract_job_page_direct, which read the page again on its own and kept it, so the
    primary extractor and Ask Gate Fields never saw it (Genesys and EverAI that day, read on the second
    try after Exa had no content three times). None when every read failed, each logged by read_page.
    Not read again when `browser` died: Stage 2 restarts it and retries the job.
    '''
    for attempt in range(1, STAGE2_PAGE_READS + 1):
        page = await read_page(candidate, playwright_mcp_url, stage_stats)
        if page is not None or attempt == STAGE2_PAGE_READS:
            return page
        if browser is not None and await browser.confirm_dead():
            return None
        logger.info(f'Reading the page of {candidate_reference(candidate)} again (read {attempt} of '
                    f'{STAGE2_PAGE_READS} failed)')
    return None


async def extract_job_page_direct(
    candidate: dict, playwright_mcp_url: str, stage_stats: dict, page: JobPage | None = None,
    read_if_missing: bool = True,
) -> dict | None:
    '''Fallback for a failed extract, and the audit path: extract the page's facts with one
    non-agentic Haiku call. Reads the page itself when the caller has not already, unless the
    caller already tried (`read_if_missing=False`: Stage 2, whose read_page_for_extract did).'''
    if page is None:
        if not read_if_missing:
            return None
        page = await read_page(candidate, playwright_mcp_url, stage_stats)
        if page is None:
            return None
    what = ('the text of a job posting page, read and de-cluttered by code' if page.source in ('dom', SOURCE_SIGNED_OUT, SOURCE_EXA)
            else 'an accessibility snapshot of a job posting page')
    prompt = (
        f'Below is {what}. Extract the facts it states into the structured output; leave a field '
        f'empty when the page does not state it. {CITATION_INSTRUCTION}\n\n'
        + page.model_text
    )
    options = ClaudeAgentOptions(
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        model=ANTHROPIC_MODEL_NAME_LOW,
        tools=[],
        permission_mode='bypassPermissions',
        output_format={'type': 'json_schema', 'schema': EXTRACT_OUTPUT_SCHEMA},
        cwd=str(PROJECT_DIR),
    )
    structured: dict | None = None
    cost_note = ''
    async with aclosing(sdk_query(prompt=prompt, options=options)) as stream:
        async for msg in stream:
            if isinstance(msg, ResultMessage):
                cost_delta = accumulate_stage_stats(stage_stats, msg)
                print_result_stats(msg, cost_delta, summarized_by_caller=True)
                charged = cost_delta if cost_delta is not None else msg.total_cost_usd
                cost_note = f', ${charged or 0.0:.4f} over {msg.num_turns} turn(s)'
                if msg.structured_output:
                    structured = msg.structured_output
    job_trace.record('llm_call', transport='claude_agent_sdk', call_site='extract_job_page_direct',
                     model=ANTHROPIC_MODEL_NAME_LOW, prompt=prompt, structured_output=structured,
                     cost_note=cost_note.strip(', '))
    if structured is None:
        logger.warning(f"Extract fallback: {candidate_reference(candidate)} {candidate['company']} — "
                       f"{candidate['title']}: no structured output{cost_note}")
        return None
    extract = attach_page(candidate, extract_from_args(structured), page)
    logger.info(
        f"Extract fallback: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
        f"{len(page.model_text)} page chars ({page.source}) read{cost_note}"
    )
    return extract


def attach_page(candidate: dict, extract: dict, page: JobPage) -> dict:
    '''Add to the extract what code read off the page: the page text every field is checked against
    (`page_text`, the Markdown the extractor read), the header card, the plain page text
    (`page_plain_text`) and the posting's own text twice: plain as `description`, which the regex
    fallbacks, the blacklist and repost checks and the salary context read, and as Markdown as
    `description_markdown`, which the rater reads ('' on the snapshot path).

    The whole page stands in for the description, with a WARNING, when the page has no
    LINKEDIN_JOB_DESCRIPTION_HEADING line (the snapshot path): reading more text beats reading none.
    '''
    description = job_description(page.text)
    if not description:
        logger.warning(
            f"{candidate_reference(candidate)} {candidate['company']}: no {LINKEDIN_JOB_DESCRIPTION_HEADING!r} line in "
            f'the {page.source} page text ({len(page.text)} chars), so the whole page is read as its description')
        description = page.text
    description_markdown = job_description(page.markdown) if page.markdown else ''
    extract.update(page_text=page.model_text, page_plain_text=page.text, page_header=page.header,
                   description=description, description_markdown=description_markdown)
    return extract


_ONSITE_RE = re.compile(
    r'\bon[\s-]?site\b|\bin[\s-]?office\b|\bin[\s-]?person\b'
    # Phrasings that mean "you must be at the office" without using the usual words. All of these
    # returned '' before, which earned them the remote benefit of the doubt AND no commute cap.
    r'|\bon[\s-]?location\b|\boffice[\s-]?based\b|\bwork(?:ing)?\s+from\s+(?:our|the)\s+office'
    r'|\bpresence\s+in\s+the\s+office\b|\bbased\s+(?:out\s+)?of\s+(?:our|the)\s+\w+\s+office\b',
    re.IGNORECASE,
)
# "N days" wording is the tell for hybrid and must beat the on-site check: a posting saying
# "on site 3 days per week" is hybrid, and one saying "2-3 days onsite" often also carries a
# "Remote" badge from the job board's own filter.
_HYBRID_RE = re.compile(
    r'\bhybrid\b'
    r'|\b\d\s*(?:-\s*\d\s*)?days?\s+(?:a|per)\s+week\b'
    r'|\b\d\s*(?:-\s*\d\s*)?days?\s+(?:in|at|on)[\s-]?(?:the\s+|our\s+)?(?:office|site)\b'
    r'|\b\d\s*(?:-\s*\d\s*)?days?\s+on[\s-]?site\b',
    re.IGNORECASE,
)
_REMOTE_RE = re.compile(r'\b(?:fully\s+)?remote\b|\bwork\s+from\s+(?:home|anywhere)\b', re.IGNORECASE)


# Residency scope: does the posting pin you to the country it is anchored in, or offer a whole
# area? Judged from the JD's own words, read over `location` + `relocation` + the head of the
# description, because the wording lands in any of the three -- the extractors have always glued
# it into `location` as prose ('Romania (Remote within country)', 'Portugal (Remote - anywhere in
# the EU/Europe)', 'Netherlands (Remote; can be based in any EMEA Red Hat country)').

# Names of AREAS rather than countries. Every country-pinning pattern below requires an object
# that is NOT one of these, which is the whole trick: "must be based in Germany" pins you,
# "must be based in Europe" does not, and both are the same eight words up to the last one.
#
# WHAT BELONGS HERE, and it is not "every regional acronym". `area_wide` passes UNCONDITIONALLY,
# mirroring `broad_area`, whose justification is that "a posting offering a whole multi-country
# area is not limited to the countries it happens to name". That holds for an open-ended region
# and FAILS for a small closed bloc: "remote within DACH" is limited to exactly Germany, Austria
# and Switzerland, so it is closer to a country list than to an area, and listing it here would
# turn a role you must live in one of three specific countries for into an automatic pass.
# Closed blocs (DACH, Benelux, the Nordics, CEE, Iberia) are therefore deliberately absent and are
# judged on the anchor instead; `test_small_closed_blocs_are_judged_on_the_anchor` pins that.
#
# These patterns are matched case-INSENSITIVELY, unlike the place-name lists. That split is
# deliberate: this reads prose, where "remote within europe" is written every way imaginable,
# while the lists hold proper names, where 'Nice' the city is not 'nice' the adjective.
# Written as the names actually are -- 'EU', not 'eu' -- even though `re.IGNORECASE` on the
# patterns below means the case is not what does the matching. Folding is something you do at the
# point of comparison; a name stored folded can never be unfolded, and reading 'emea' in source
# gives no hint whether it is an acronym, a country or a typo.
# The European area names, named once: `_AREA_WORDS` and the three pairing branches of
# `_AREA_WIDE_RE` all use this one constant, so what counts as "Europe" cannot drift between them.
_EUROPE_WORDS = r'(?:EU|E\.U\.|EEA|EMEA|Europ(?:e|ean))'
_AREA_WORDS = (
    r'(?:' + _EUROPE_WORDS + r'|American?s?|North\s+America|South\s+America|'
    r'Schengen|LATAM|Latin\s+America|APAC|Asia[\s-]Pacific|MENA|'
    r'anywhere|world|globe|worldwide|country\s+where|countries\s+where)'
)
# What may sit between a preposition and an area name: one determiner and one adjective, so
# "within our EMEA region" and "in the wider Europe" still read as area wording. Deliberately only
# ONE filler word: "Germany or Europe" is not read through this filler but through `_OR_AREA`
# below, which names the "or" it depends on.
#
# Shared by both patterns ON PURPOSE. The negative lookahead below and the area patterns must
# agree on what an area name looks like: when they drifted apart, "remote within our EMEA region"
# fell through BOTH -- the country branch stopped claiming it and no area branch picked it up.
_AREA_LEAD = r'(?:the\s+|an?\s+|our\s+|your\s+)?(?:\w+\s+)?'
# A time-zone band is not a country either: "work from anywhere within GMT-1 to GMT+4" read as
# `country_only` on 2026-10-20, overriding the extractor's `area_wide`. It says nothing about where
# the holder must live, so it is excluded from the country object and left to the extractor.
_TIMEZONE_WORDS = r'(?:GMT|UTC|CES?T|EES?T|WES?T|BST|[ECMP][SD]T|time\s*zones?)'
# "the UK or Europe", "Germany/EU": a place OR an area offers at least the whole area, so it is
# area-wide. Until 2026-10-26 a mixed statement read as `country_only`, the "conservative" answer,
# and that overrode the extractor's correct `area_wide` for Mimica's "candidates must be based in
# the UK or Europe" (job 4482482676). Both patterns use this one fragment: the country patterns
# refuse it as their object and the area pattern claims it, so it cannot fall between them.
# At most two words before the "or" ('United Kingdom'); "only" ends the statement, so
# "based in Germany only, or Europe for contractors" is not covered and stays `country_only`.
_OR_AREA = (
    r'(?:the\s+)?(?!only\b)[^\W\d_]+(?:\s+(?!only\b)[^\W\d_]+)?(?:\s+or\s+|\s*/\s*)'
    + _AREA_LEAD + _AREA_WORDS + r'\b'
)
_NOT_AREA = (
    r'(?!' + _AREA_LEAD + r'(?:' + _AREA_WORDS + r'|' + _TIMEZONE_WORDS + r')\b|' + _OR_AREA + r')'
)

_AREA_WIDE_RE = re.compile(
    r'\b(?:work|working|remote|based|located|reside|residing|hire[sd]?|employed|eligible)\s+'
    r'(?:from|in|within|across|throughout|anywhere\s+in|to)\s+' + _AREA_LEAD + _AREA_WORDS + r'\b'
    r'|\banywhere\s+in\s+' + _AREA_LEAD + _AREA_WORDS + r'\b'
    # Every verb `_COUNTRY_ONLY_RE` pins with, so what it refuses through `_NOT_AREA` lands here.
    r'|\b(?:work|working|remote|based|located|resident|reside|residing|live|living|hire[sd]?|employed|eligible)'
    r'\s+(?:from|in|within|across|throughout|to)\s+' + _OR_AREA +
    r'|\bany\s+(?:\w+\s+){0,2}?' + _EUROPE_WORDS + r'(?:\s+\w+){0,2}?\s+country\b'
    r'|\b' + _EUROPE_WORDS + r'\s+(?:or|and)\s+(?:the\s+)?'
    # US/USA stay OUT of `_AREA_WORDS`: alone they name one country, and "must be based in the
    # US" is `country_only`. Only paired with a European area do they widen the offer.
    r'(?:Americas|North\s+America|South\s+America|Eastern\s+US|US|USA|United\s+States)\b'
    r'|\b' + _EUROPE_WORDS + r'\s*/\s*' + _EUROPE_WORDS + r'\b'
    # Adjectival form, which has no preposition for the branches above to hang on:
    # "must be Europe-based", "EU-based candidates only".
    r'|\b' + _AREA_WORDS + r'[-\s]based\b'
    r'|\bremote\s*[-–—,;]\s*' + _AREA_LEAD + _AREA_WORDS + r'\b',
    re.IGNORECASE,
)

# Objects of "must work in …" that are not places: "solutions that must work in the field"
# (2026-10-18, two DACH postings) read as a residency pin.
_NOT_A_PLACE = r'(?!(?:the\s+|an?\s+)?(?:field|team|teams|practice|production)\b)'

_COUNTRY_ONLY_RE = re.compile(
    r'\bremote\s+(?:only\s+)?(?:(?:with)?in|across|throughout)\s+(?:the\s+)?' + _NOT_AREA
    + r'(?:country|[a-zÀ-ɏ]+)\b'
    r'|\bmust\s+(?:be\s+)?(?:based|located|resident|reside|residing|live|living|work|working)'
    r'(?:\s+\w+){0,2}?\s+(?:in|from|within)\s+' + _NOT_AREA + _NOT_A_PLACE + r'(?:the\s+|an?\s+)?[a-zÀ-ɏ]'
    r'|\b(?:open\s+)?only\s+to\s+candidates\s+(?:residing|located|based)\s+in\s+'
    r'(?:the\s+|an?\s+)?' + _NOT_AREA + r'[a-zÀ-ɏ]'
    r'|\b(?:based|located|residing|resident)\s+in\s+' + _NOT_AREA + r'[a-zÀ-ɏ]+\s+only\b'
    r'|\bresidenc[ey]\s+in\s+' + _NOT_AREA + r'[a-zÀ-ɏ]+\s+(?:is\s+)?(?:required|mandatory)\b'
    r'|\bin[\s-]country\s+residenc[ey]\b'
    r'|\banywhere\s+(?:with)?in\s+(?:the\s+)?' + _NOT_AREA + r'[a-zÀ-ɏ]',
    re.IGNORECASE,
)

# "Work from anywhere" with no place after it. In the location or relocation field it states the
# offer; in the posting's text it is as often a perk: "Work From Anywhere Culture", "Destination
# days: Work from anywhere", and 4 of 9 jobs newly read as area_wide when the regexes moved to the
# posting's own text (2026-10-28). Read in the fields only, since area_wide switches the gate off.
_UNBOUNDED_ANYWHERE_RE = re.compile(r'anywhere\W*$', re.IGNORECASE)


def _area_wide_in_text(text: str) -> re.Match | None:
    '''The first place the posting's text offers an area wider than one country (_AREA_WIDE_RE), not
    counting a bare "work from anywhere" (_UNBOUNDED_ANYWHERE_RE); None for none.'''
    return next((found for found in _AREA_WIDE_RE.finditer(text)
                 if not _UNBOUNDED_ANYWHERE_RE.search(found.group(0))), None)


RESIDENCY_SCOPES = ('country_only', 'area_wide')
# Marks a question a model answered because no deterministic step could, in the log and the Job Trace.
LLM_FALLBACK_MARKER = 'LLM_FALLBACK'


def regex_source_text(extract: dict) -> str:
    """The text a derive_* regex fallback reads: the posting's own text (`description`, cut by
    linkedin_page.job_description), never the whole page.

    The whole page was tried on 2026-10-19: over 308 retained postings it changed a derive_* result
    on 56 and moved residency_scope from `country_only` to `area_wide` on about a dozen, the
    direction that silently switches the geographic gate off, because the company section carries
    blurbs like "we work across Europe". Until 2026-10-28 the regexes read the model's condensed
    description instead, which wrote "remote in Canada" from a bare Remote badge (jobs 4481291346,
    4482045749) and so made up a `country_only` the page never states.
    """
    return str(extract.get('description') or '')


def residency_scope_by_regex(extract: dict) -> tuple[str, str]:
    """The residency scope the regexes read, and the words they matched; ('', '') for none.

    A guess from a partial match, so it is used only when no model answered. `country_only` is tested
    first: a wrong `area_wide` switches the geographic gate off without a trace.
    """
    fields = f"{extract.get('location', '')}\n{extract.get('relocation', '')}"
    text = regex_source_text(extract)
    if found := _COUNTRY_ONLY_RE.search(f'{fields}\n{text}'):
        return 'country_only', found.group(0)
    if found := _AREA_WIDE_RE.search(fields) or _area_wide_in_text(text):
        return 'area_wide', found.group(0)
    return '', ''


def derive_residency_scope(extract: dict) -> str:
    """'country_only' | 'area_wide' | '' -- where the posting says the holder must actually LIVE.

    This is not the anchor. "Romania (Remote)" anchors the role in Romania while the holder could
    live anywhere in the EU; "Romania (Remote within country)" does not. The geographic gate needs
    the second fact, and only the JD can supply it.

    A model's answer stands, "the page does not say" included (2026-12-26). It carries quotes code
    found in the page. Until then a regex `country_only` overrode it, and over 318 retained postings
    it did so 12 times, 10 of them wrongly: it matched "anywhere in Canada" and ignored "or the
    United States". The regexes decide only when no model answered: every call failed, or its quotes
    were not on the page, and the extractor left the field empty.
    """
    explicit = str(extract.get('residency_scope') or '').strip().lower()
    if explicit in RESIDENCY_SCOPES:
        return explicit
    if extract.get('residency_scope_answered'):
        return ''
    return residency_scope_by_regex(extract)[0]


def record_residency_fallback(candidate: dict, extract: dict, answer: Answer | None) -> None:
    """The `llm_fallback` record of the residency question (CLAUDE.md, "deterministic first, LLM when it
    fails"): the model's answer beside what the regexes read, for a later search for a strict step.

    There is no strict step before the model: on 318 retained postings no residency statement was
    complete on its own, and only 3 said nothing at all about place (2026-12-26). Call it after Ask
    Gate Fields and before derive_residency_scope, whose `residency_scope_answered` it sets.
    """
    if answer is None:
        return
    extract['residency_scope_answered'] = not (answer.error or answer.rejected)
    reading, matched = residency_scope_by_regex(extract)
    disagrees = extract['residency_scope_answered'] and bool(reading) and reading != answer.value
    job_trace.record(
        'llm_fallback', marker=LLM_FALLBACK_MARKER, question='residency_scope',
        input={'location': extract.get('location', ''), 'relocation': extract.get('relocation', '')},
        deterministic_failure='no strict step exists; the regex reading is a partial match',
        deterministic_reading=reading, deterministic_match=matched, disagrees=disagrees,
        answer=answer.raw_value, value=answer.value, quotes=answer.quotes, reason=answer.reason,
        confidence=answer.confidence, rejected=answer.rejected, error=answer.error,
        model=answer.model, cost_usd=answer.cost_usd, seconds=answer.seconds)
    if disagrees:
        logger.info(f'{LLM_FALLBACK_MARKER} residency_scope: {candidate_reference(candidate)}: model '
                    f'{answer.raw_value!r} (confidence {answer.confidence}) stands; the regex read {reading!r} from {matched!r}')


def derive_workplace_type(extract: dict) -> str:
    """'remote' | 'hybrid' | 'onsite' | '' — the extractor's structured value when it set one,
    otherwise inferred from the free-text location/description.

    The inference matters: workplace_type is new and the extractors do not always fill it, but the
    workplace wording has always leaked into `location` (e.g. 'Netherlands (Hybrid - 2-3 days
    onsite)'). Hybrid is checked before remote — postings routinely say both, and a posting that
    mentions any required office days is hybrid regardless of a 'Remote' badge.
    """
    explicit = str(extract.get('workplace_type') or '').strip().lower()
    if explicit in {'remote', 'hybrid', 'onsite'}:
        return explicit
    if explicit in {'on-site', 'on site', 'in-office', 'in office'}:
        return 'onsite'
    # The header badge, read by code: after the extractor, which reads the body and so sees the
    # office days a 'Remote' badge leaves out, and before the free-text guess.
    if extract.get('workplace_badge'):
        return extract['workplace_badge']

    haystack = f"{extract.get('location', '')}\n{regex_source_text(extract)}"
    if _HYBRID_RE.search(haystack):
        return 'hybrid'
    if _ONSITE_RE.search(haystack):
        return 'onsite'
    if _REMOTE_RE.search(haystack):
        return 'remote'
    return ''


_LOCATION_HYBRID_WORD_RE = re.compile(r'\bremote\s*/\s*hybrid\b|\bhybrid\s*/\s*remote\b|\bhybrid\b', re.IGNORECASE)


def correct_location_workplace(extract: dict) -> None:
    '''Say Remote in `location`, in place, where the extractor wrote Hybrid and Ask Gate Fields then said remote.

    The extractor puts the workplace type into `location` ("Belgium (Hybrid)"); left there, the rater and
    the notification would contradict the workplace type the gates read (Alan 4495565319, 2026-12-24).
    '''
    location = str(extract.get('location') or '')
    if extract.get('workplace_type') == 'remote' and _LOCATION_HYBRID_WORD_RE.search(location):
        extract['location'] = _LOCATION_HYBRID_WORD_RE.sub('Remote', location)


def workplace_quotes(extract: dict) -> object:
    '''The passages the workplace type stands on: Ask Gate Fields' when it answered, else the extractor's.'''
    gate_quotes = extract.get('gate_quotes') or {}
    if 'workplace_type' in gate_quotes:
        return gate_quotes['workplace_type']
    return (extract.get('quotes') or {}).get('workplace_type')


_PHD_RE = re.compile(r'\bph\.?\s?d\.?\b|\bdoctorates?\b|\bdoctoral\s+degree\b', re.IGNORECASE)
_MASTERS_RE = re.compile(
    r"\bmasters?'?s?\s+degree\b|\bmaster's\b|\bmasters\b|\bm\.?sc\.?\b"
    r"|\bmaster\s+of\s+(?:science|engineering|arts)\b|\bm\.?s\.?\s+in\b|\bm\.?a\.?\s+in\b",
    re.IGNORECASE,
)
_DEGREE_REQUIRED_RE = re.compile(
    r'\brequired\b|\brequirements?\b|\brequires?\b|\bmust\s+(?:have|hold|possess)\b'
    r'|\bis\s+a\s+must\b|\bmandatory\b|\bminimum\b',
    re.IGNORECASE,
)
# Any of these in the same sentence means the degree is not a hard gate: it is preferred, one of
# several accepted options, or substitutable with experience. A bachelor's mention counts as a
# softener because an advanced degree cannot be mandatory if a bachelor's is also acceptable.
_DEGREE_SOFTENER_RE = re.compile(
    r"\bpreferr?ed\b|\bpreferabl[ey]\b|\bor\s+equivalent\b|\bequivalent\s+(?:\w+\s+){0,3}experience\b"
    r"|\bnice\s+to\s+have\b|\ba\s+plus\b|\bbonus\b|\bideally\b|\bdesirable\b|\badvantage\b"
    r"|\bbachelor'?s?\b|\bb\.?sc?\.?\b",
    re.IGNORECASE,
)
# Negations are as disqualifying as softeners: postings routinely advertise "No PhD required" as a
# selling point, and the rater's own prose ("degrees are not required") lands in the same text.
_DEGREE_NEGATION_RE = re.compile(
    r"\bno\s+(?:\w+\s+){0,2}(?:degree|phd|ph\.?\s?d\.?|master'?s?|requirements?)\b"
    r"|\bnot\s+(?:strictly\s+)?(?:required|mandatory|a\s+requirement)\b"
    r"|\bwithout\s+(?:a\s+)?(?:phd|ph\.?\s?d\.?|master'?s?|degree)\b"
    r"|\bdegrees?\s+(?:are\s+)?not\b"
    r"|\bdo(?:es)?\s+not\s+require\b",
    re.IGNORECASE,
)
# A bachelor's degree or equivalent experience stated as the bar: no advanced degree is then a hard gate.
# Up to three words may sit between 'equivalent' and 'experience' (2026-11-24): Jobgether 4492120408
# accepted "equivalent practical research experience" in place of a PhD and was rejected for one.
# 'BS' / 'B.S.' count as a bachelor's (2026-11-24): job 4484289589 took "5+ years ... post-BS" in
# place of its master's and was rejected for one.
_BACHELOR_OR_EQUIVALENT_RE = re.compile(
    r"\bbachelor'?s?\b|\bb\.?sc?\.?\b|\bequivalent\s+(?:\w+\s+){0,3}experience\b",
    re.IGNORECASE,
)
# Split on sentence-final periods only (followed by whitespace or end), so 'Ph.D.' survives intact.
_SENTENCE_SPLIT_RE = re.compile(r'[;•\n\r]|\.(?=\s|$)|(?<=[a-z])\s*[-–—]\s+')


def _degree_is_softened(quote: str, sentences: list[str]) -> bool:
    """Whether the posting lets something other than an advanced degree through.

    True when the extractor's quote, or a sentence holding it, carries a softener or a negation, or
    when any sentence names a bachelor's degree or equivalent experience: an advanced degree cannot
    be mandatory where a bachelor's is accepted. No requirement word is asked for there, since
    a list item ("; Bachelor's degree in CS, or equivalent experience") is split from its heading,
    and wrongly rejecting a job costs more than wrongly reading it.
    """
    folded_quote = ' '.join(quote.lower().split())
    for sentence in sentences:
        folded = ' '.join(sentence.lower().split())
        holds_quote = bool(folded_quote) and (folded_quote in folded or folded in folded_quote)
        if holds_quote and (_DEGREE_SOFTENER_RE.search(sentence) or _DEGREE_NEGATION_RE.search(sentence)):
            return True
        if _BACHELOR_OR_EQUIVALENT_RE.search(sentence):
            return True
    return bool(folded_quote) and bool(_DEGREE_SOFTENER_RE.search(quote) or _DEGREE_NEGATION_RE.search(quote))


def derive_education_requirement(extract: dict) -> str:
    """'master' | 'phd' | '' — the advanced degree the posting states as a HARD requirement.

    The extractor's structured value wins when it set one. Otherwise the description is scanned
    sentence by sentence, and a sentence only counts when it names a degree AND a requirement word
    AND carries no softener ('preferred', 'or equivalent', a bachelor's alternative) and no negation
    ('No PhD required'). Those two checks are the load-bearing part: an advanced-degree rule is an
    unappealable auto-reject, so a posting that would take experience instead must never match.
    """
    haystack = f"{extract.get('location', '')}\n{regex_source_text(extract)}"
    sentences = _SENTENCE_SPLIT_RE.split(haystack)
    explicit = str(extract.get('education_requirement') or '').strip().lower()
    if explicit:
        # The extractor's value passes the same two checks as a scanned sentence (2026-11-13):
        # until then it won unchecked, and McKesson 4463144062, which asks for "Bachelor's degree
        # ... or equivalent experience", was rejected for a master's.
        if _degree_is_softened(str((extract.get('quotes') or {}).get('education_requirement') or ''), sentences):
            return ''
        if _PHD_RE.search(explicit):
            return 'phd'
        if _MASTERS_RE.search(explicit) or explicit in {'master', 'ms', 'ma'}:
            return 'master'

    if _degree_is_softened('', sentences):
        return ''
    for sentence in sentences:
        if not _DEGREE_REQUIRED_RE.search(sentence):
            continue
        if _DEGREE_SOFTENER_RE.search(sentence) or _DEGREE_NEGATION_RE.search(sentence):
            continue
        if _MASTERS_RE.search(sentence):
            return 'master'
        if _PHD_RE.search(sentence):
            return 'phd'
    return ''


# Recruiter language in a job description. Deliberately PHRASES, not bare keywords: the historical
# corpus contains "AgencyAnalytics" (a real product company) and plenty of ordinary postings that
# mention "clients" in the work itself ("you will present to clients"). A phrase like "our client
# is" only shows up when someone is posting on another company's behalf.
_AGENCY_PHRASE_RE = re.compile(
    r'\b(on behalf of (?:our|a|the) client'
    r'|our client(?: is| are|,|\'s)'
    r'|my client(?: is| are|,)'
    r'|the client(?: is| are) (?:a|an|one)'
    r'|confidential (?:client|search)'
    r'|we are (?:recruiting|hiring) (?:for|on behalf of)'
    r'|recruiting on behalf of'
    r'|(?:our|a) (?:leading|major|well-known|prestigious) client)\b',
    re.IGNORECASE,
)

# Agency markers in the POSTER'S NAME. Anchored to word boundaries and to multi-word forms where a
# single word would over-match: "talent" alone hits "Talent.com" and product companies, and "search"
# alone hits half the AI industry.
_AGENCY_COMPANY_RE = re.compile(
    r'\b(recruit(?:ing|ment|ers?)?'
    r'|staffing'
    r'|talent (?:solutions|partners|acquisition|group|advisory)'
    r'|executive search'
    r'|headhunt(?:ing|ers?)'
    r'|manpower'
    r'|consultants?)\b',
    re.IGNORECASE,
)


def derive_end_client(extract: dict) -> str:
    """The hiring company behind a posting, '' when it is just the poster under another name.

    Extractors routinely echo the poster back as the end client for ordinary direct postings —
    measured on real jobs, glm returned end_client='lululemon' for a lululemon posting. Taken
    literally that would print a redundant "Hiring company: lululemon" beside "Company: lululemon"
    and spend an already-applied lookup re-checking a name Stage 1b already cleared. An end client
    is only interesting when it differs from who posted.
    """
    end_client = str(extract.get('end_client') or '').strip()
    if not end_client:
        return ''
    if tools_module._normalize_company(end_client) == tools_module._normalize_company(str(extract.get('company') or '')):
        return ''
    return end_client


def derive_agency_posting(extract: dict) -> bool:
    """True when the posting is by a staffing firm / recruiter / aggregator, not the employer.

    The extractor's structured `is_agency` wins whenever it answered at all — including a `False`,
    which is a judgement and not a gap. Only when it is None do we fall back to scanning, so a
    model that looked at the page and said "no" is never overridden by a regex.

    Conservative by design, but the cost of being wrong is asymmetric and small: it never rejects a
    job and never changes a rating (see the Rating hard rules requirement in docs/requirements.md).
    It drives a WARNING, and it gates the repost check that can withhold a REPEAT notification for a
    role already sent — so a false positive costs a stray bullet, or at worst one duplicate
    notification not being suppressed, never a lost job.
    """
    explicit = extract.get('is_agency')
    if explicit is not None:
        return bool(explicit)
    if _AGENCY_COMPANY_RE.search(str(extract.get('company') or '')):
        return True
    return bool(_AGENCY_PHRASE_RE.search(regex_source_text(extract)))


# The structure line in the extract text the rater reads. `range` is absent on purpose: a complete
# range needs no note, and a note on every posting is one the rater stops reading.
_SALARY_STRUCTURE_NOTE_BY_KIND = {
    'absent': 'no figure stated',
    'floor_only': 'lower bound stated, no upper bound',
    'ceiling_only': 'upper bound stated, no lower bound',
    'single': 'a single figure, not a range',
    'unclassified': 'could not be read as a pay range',
}

# The `Salary vs target:` line, present only when code made the comparison (salary_meets_target).
_SALARY_VS_TARGET_NOTE = {
    True: 'meets target (the top of the range reaches it) — not a concern',
    False: 'below target (the whole range is under it)',
}


def _rejected_extract_value(field: str, candidate: dict) -> Any:
    '''What a field rejected as a hallucination becomes: absent, never a negative answer.

    Title and company fall back to the listing card Stage 1b harvested in code, which is what
    the job was queued under.
    '''
    if field in ('title', 'company'):
        return candidate.get(field, '')
    if field == 'closed':
        return False
    if field == 'is_agency':
        return None
    return ''


def page_copy_lag_days(page_posted: str, card_posted: str) -> int:
    """How many days older the page read is than the search card, judged by the ages the two show.

    The card is read live in the signed-in search; a page fetched by Exa is Exa's copy, of unknown
    age (web_fetch returns no crawl date, 2026-11-12). A copy shows the job younger than the card
    does by about the copy's age. 0 when either age is not "N units ago", or when they differ by no
    more than the coarser unit spans ("2 weeks ago" against "10 days ago" is not a stale copy).
    """
    on_page, on_card = relative_posting_age(page_posted), relative_posting_age(card_posted)
    if on_page is None or on_card is None:
        return 0
    (page_age, page_band_days), (card_age, card_band_days) = on_page, on_card
    lag = card_age - page_age
    return round(lag / timedelta(days=1)) if lag > timedelta(days=max(page_band_days, card_band_days)) else 0


async def read_header_fields(candidate: dict, extract: dict, stage_stats: dict) -> dict[str, str]:
    """Fill the fields code reads off the job page instead of asking a model, from the header card
    the page reader put in `extract['page_header']`, else from the search card. Returns field ->
    'read_by_code' (the page) or 'search_card'.

    The model was asked for these until 2026-10-28, each with a quote that cost output and a
    citation check, though the page states every one in its header. The posting date from the
    model went wrong too: on 2026-10-16 it returned '2025-10-14 (posted 16-17 hours ago)' for a
    page saying '17 hours ago', and the invented year hard-rated a fresh job as stale.
    """
    header = extract.pop('page_header', None) or HeaderCard()
    page_text = extract.get('page_plain_text') or extract.get('page_text') or ''
    sources: dict[str, str] = {}
    page_posted = header.posted or posted_age_from_page(page_text)
    if page_posted:
        job_trace.record('posting_age', source='regex', age=page_posted)
    elif posting_age_uncertain(page_text):
        # Read Posting Age: the strict regex found none but the header mentions an age (2026-12-07).
        page_posted = await ask_posting_age(candidate, page_text, stage_stats)
    if lag := page_copy_lag_days(page_posted, str(candidate.get('date_posted') or '')):
        # The page is a copy older than the search (Exa's; 2026-11-12): its age and its open/closed
        # state are as of that copy. The card's age was read live, this run.
        extract['page_copy_lag_days'] = lag
        logger.warning(f"{candidate_reference(candidate)} {candidate.get('company')}: the page read says posted "
                       f"{page_posted!r} but the search card said {candidate.get('date_posted')!r}, so the page "
                       f'is a copy about {lag} days old; the posting age is taken from the card')
        job_trace.record('page_copy_stale', page_posted=page_posted, card_posted=candidate.get('date_posted'),
                         lag_days=lag)
        page_posted = ''
    for field, on_page, on_card in (
            ('title', header.title, candidate.get('title')),
            ('company', header.company, candidate.get('company')),
            ('date_posted', page_posted, candidate.get('date_posted'))):
        extract[field] = on_page or str(on_card or '')
        sources[field] = 'read_by_code' if on_page else 'search_card'
    extract['closed'] = header.closed or is_closed_text(page_text)
    sources['closed'] = 'read_by_code'
    extract['employment_type'] = header.employment_type
    extract['workplace_badge'] = header.workplace
    return sources


async def verify_extract(candidate: dict, extract: dict, stage_stats: dict, use_llm: bool = True) -> dict[str, str]:
    """Verify Source Reference for an extract: every cited field stands only on text found in the
    page it was made from (`extract['page_text']`). Rejected fields are reset to absent in place.
    Returns, and stores as `extract['evidence']`, field -> how it was grounded.

    Title, company, posting date and closed are read by code first (read_header_fields), so no
    model predicts them. A salary's AMOUNTS must also each appear in the page as
    numbers (salary_digits_are_in_the_source), whatever its quote says: the page the extractor
    read is retained word for word since 2026-09-24, so a figure absent from it was invented, and
    a rejected salary now reads as absent instead of as an `unverified` figure.

    `use_llm=False` when the extractor's own conversation already sent back every quote regex could
    not find (EXTRACT_RESUBMIT_UNGROUNDED): a miss is then rejected rather than looked for again.
    """
    page_text = extract.get('page_text') or ''
    subject = f"{candidate_reference(candidate)} {candidate.get('company')}"
    source_label = str(tools_module.raw_posting_path(candidate))
    statuses = await read_header_fields(candidate, extract, stage_stats)
    quotes = extract.get('quotes') or {}
    claims = [
        Claim(field, extract.get(field), quotes.get(field, ''))
        for field in EXTRACT_CITED_FIELDS
        if field not in statuses
        and evidence.is_filled(extract.get(field))
    ]
    verdicts = await evidence.verify_claims('extract', subject, claims, page_text, source_label, stage_stats,
                                            use_llm=use_llm)
    for field, verdict in verdicts.items():
        statuses[field] = verdict.status
        if not verdict.accepted:
            extract[field] = _rejected_extract_value(field, candidate)
    salary_text = extract.get('salary') or ''
    if salary_text and not salary_digits_are_in_the_source(salary_text, page_text):
        evidence.count_rejection('extract', 'salary_figures')
        logger.warning(
            f'Hallucination rejected (extract, {subject}): salary {salary_text!r} states amounts that are '
            f'not in {source_label} ({len(page_text)} chars) — treated as absent'
        )
        extract['salary'] = ''
        statuses['salary'] = evidence.STATUS_REJECTED
    correct_posting_language(extract, subject)
    extract['evidence'] = statuses
    return statuses


_WORD_RE = re.compile(r'[^\W\d_]+')


def english_word_share(text: str) -> float:
    '''The share of the words of `text` that are ENGLISH_FUNCTION_WORDS; 0 for a text shorter than
    ENGLISH_PROSE_MIN_WORDS, which is too short to tell.'''
    words = _WORD_RE.findall(text.lower())
    if len(words) < ENGLISH_PROSE_MIN_WORDS:
        return 0.0
    return sum(word in ENGLISH_FUNCTION_WORDS for word in words) / len(words)


def correct_posting_language(extract: dict, subject: str) -> None:
    '''Set `posting_language` to english, in place, when the model named a language the user does not
    read but the posting's own prose is English.

    Exa can return LinkedIn's page with its labels in another language, and the model then named the
    labels' language: 9 of 36 posting-language rejections, 2026-12-15 to 12-22. `description` is cut
    from the page by code, so its words are the posting's and never a translation.
    '''
    named = foreign_posting_language(extract)
    if not named or _unsupported_language('english'):
        return
    share = english_word_share(regex_source_text(extract))
    if share >= ENGLISH_PROSE_MIN_WORD_SHARE:
        logger.info(f'Posting language: {subject}: the model said {named!r}, but {share:.0%} of the description is common '
                    f'English words (ENGLISH_PROSE_MIN_WORD_SHARE {ENGLISH_PROSE_MIN_WORD_SHARE:.0%}); set to english')
        job_trace.record('posting_language_corrected', model_said=named, english_word_share=round(share, 3))
        extract['posting_language'] = 'english'


# Words the extractor wraps around a country when the requirement is the country itself ('Canada
# (remote within country)', 'must be based in Canada'). Closed on purpose: any word outside it --
# a province, a city, a second country -- may narrow the requirement, and keeps the warning.
_RESIDENCE_FILLER_WORDS = frozenset({
    'a', 'any', 'anywhere', 'are', 'across', 'authorised', 'authorized', 'based', 'be', 'candidate',
    'candidates', 'country', 'eligible', 'for', 'from', 'fully', 'home', 'in', 'is', 'legally', 'live', 'living',
    'located', 'must', 'of', 'only', 'open', 'position', 'relocate', 'relocation', 'remote',
    'remotely', 'reside', 'residence', 'resident', 'residents', 'residing', 'required', 'role',
    'the', 'this', 'throughout', 'to', 'within', 'work', 'working',
})
_RESIDENCE_ALTERNATIVE_RE = re.compile(r'\bor\b|;', re.IGNORECASE)   # ';' separates Ask Gate Fields' places
_RESIDENCE_WORD_RE = re.compile(r'[^\W_]+')


def relocation_already_met(relocation: str) -> bool:
    """True when a stated residence requirement is just the country the user already lives in.

    The extractor fills `relocation` for 'remote within Canada' as it does for 'relocate to
    Madrid', and the warning followed from the field alone -- so every posting in the user's own
    country was flagged as a move (2026-10-05). Met only when one alternative names
    `current_tax_residence` and nothing narrower: 'Ontario, Canada' can still mean a move, and tax
    residence says nothing about which province. Wording this does not recognise keeps the
    warning, so a miss is visible rather than silent.

    Also met when an alternative names a place on `would_commute_here`: a hybrid or on-site job's
    relocation is its office city (Ask Gate Fields), and the holder must live near enough to go there,
    which the user does for those places (2026-10-30).
    """
    alternatives = _RESIDENCE_ALTERNATIVE_RE.split(' '.join(str(relocation or '').split()))
    if any(location_token_matches(token, alternative)
           for token in preferences.would_commute_here() for alternative in alternatives):
        return True
    residence = preferences.current_tax_residence()
    if not residence:
        return False
    for alternative in alternatives:
        if not location_token_matches(residence, alternative):
            continue
        rest = _RESIDENCE_WORD_RE.findall(alternative.replace(residence, ' '))
        if all(word.casefold() in _RESIDENCE_FILLER_WORDS for word in rest):
            return True
    return False


def relocation_warning(extract: dict) -> str:
    """The `Relocation required:` warning: the places the user would live in, then the posting's own words.

    A list of places read as a whole hid the one that mattered: CHAPTR's 'remote within Germany,
    Croatia, France, ...' listed eight countries, seven on `would_not_live_here`, and the warning
    repeated all eight rather than saying the job works only from Croatia (2026-12-10). The quote is
    the passage Ask Gate Fields grounded the answer on (else the extractor's), so the user can judge
    the reading without opening the posting.
    """
    relocation = str(extract['relocation'])
    places = [p.strip() for p in _RESIDENCE_ALTERNATIVE_RE.split(relocation) if p.strip()]
    livable = [p for p in places if any(location_token_matches(t, p) for t in preferences.would_live_here())]
    if len(places) > 1 and livable and len(livable) < len(places):
        listed = (f'the only one of {len(places)} listed places you would live in' if len(livable) == 1
                  else f'{len(livable)} of {len(places)} listed places you would live in')
        warning = f"Relocation required: {' or '.join(livable)} ({listed})"
    else:
        warning = f'Relocation required: {relocation}'
    quote = ' '.join(str(extract.get('relocation_quote')
                         or (extract.get('quotes') or {}).get('relocation') or '').split())
    return f'{warning} — the posting: "{quote}"' if quote else warning


def format_extract_text(candidate: dict, extract: dict) -> str:
    workplace_type = derive_workplace_type(extract)
    # Who would actually hire, when a recruiter names them — the poster's name is not the employer.
    end_client = derive_end_client(extract)
    lines = [
        f"Title: {extract['title']}",
        f"Company: {extract['company']}",
        *([f"Company LinkedIn page: {extract['posting_company_url']}"] if extract.get('posting_company_url') else []),
        *([f'Hiring company: {end_client}'] if end_client else []),
        f"Location: {extract['location']}",
        *([f'LinkedIn-listed location: {listed}']
          if (listed := extract.get('listed_location')) and listed != extract['location'] else []),
        *([f'Workplace: {workplace_type}'] if workplace_type else []),
        *([f'Workplace evidence: {quoted}'] if workplace_type and (quoted := quoted_passages(workplace_quotes(extract)))
          else []),
        *([f"Employment type: {extract['employment_type']}"] if extract.get('employment_type') else []),
        f"Posted: {extract['date_posted'] or candidate['date_posted']}",
        f"URL: {candidate['url']}",
    ]
    if candidate['snippet']:
        lines.append(f"Search-result snippet: {candidate['snippet']}")
    # Testing the value, not the string: the `Salary:` line's format is pinned by a test and parsed
    # by scripts/backfill_recruiter_notifications.py, so it keeps its wording; `Salary structure:`
    # is a separate label, which that parser reads as its own field. The rater sees both, so it no
    # longer has to infer from prose whether a range has two ends.
    salary_facts = salary_facts_of(extract)
    if salary_facts['text']:
        lines.append(f"Salary: {salary_facts['text']}")
    if currency_note := salary_currency_note(salary_facts):
        lines.append(f'Salary currency: {currency_note}')
    if (structure := _SALARY_STRUCTURE_NOTE_BY_KIND.get(salary_facts['kind'])):
        lines.append(f'Salary structure: {structure}')
    if (on_target := salary_meets_target(extract)) is not None:
        lines.append(f'Salary vs target: {_SALARY_VS_TARGET_NOTE[on_target]}')
    if extract.get('language_requirement'):
        lines.append(f"Language requirement: {extract['language_requirement']}")
    if extract.get('posting_language'):
        lines.append(f"Posting written in: {extract['posting_language']}")
    if extract.get('stated_working_language'):
        lines.append(f"Stated working language: {extract['stated_working_language']}")
    if estimated := verified_role_languages(extract):
        lines.append(f'Expected team languages: {language_share_text(estimated)} '
                     '(model estimate from the whole posting)')
    # The JD decides the working language. The location's languages are still shown, marked local,
    # because they say what daily life there is in (Lucentive, 2026-10-26). A language the posting
    # only REQUIRES is said as such: "English level: fluent" is asked of Polish-speaking teams too, and
    # telling the rater the posting "states" it as the working language overstated it (Exadel, 2026-12-07).
    if shares := extract.get('likely_spoken_languages'):
        notes = []
        if stated := extract.get('stated_working_language'):
            notes.append(f'local; posting states working language: {stated}')
        elif required := extract.get('language_requirement'):
            notes.append(f'local; posting requires: {required}')
        elif estimated:
            notes.append('local')
        if working_language_is_marginal(extract):
            notes.append('marginal: remote across a multilingual area')
        suffix = f" ({'; '.join(notes)})" if notes else ''
        lines.append(f'Likely spoken languages: {language_share_text(shares)}{suffix}')
    # A requirement the user already meets is told to the rater as met, not dropped: the JD still
    # says 'remote within Canada', and the rater does not otherwise know where the user lives.
    if relocation_already_met(extract.get('relocation', '')):
        lines.append(
            f"Residence requirement: {extract['relocation']} — already met (current tax residence)")
    elif extract.get('relocation'):
        lines.append(f"Relocation required: {extract['relocation']}")
    if extract.get('education_requirement'):
        lines.append(f"Education requirement: {extract['education_requirement']}")
    if extract['closed']:
        lines.append('Status: no longer accepting applications')
    lines.append(f"\n{extract.get('description_markdown') or extract['description']}")
    return '\n'.join(lines)


def place_with_work_rights(location: str, place_names: Iterable[str] = ()) -> str:
    '''The first place the job names where the user may work without a visa, or ''.

    `place_names` are the classifier's names for `location`. An EU member state counts when
    `right_to_live_and_work_in` lists the European Union.
    '''
    names = [location, *place_names]
    for place in preferences.right_to_live_and_work_in():
        if any(location_token_matches(place, name) for name in names):
            return place
        if place in EUROPEAN_UNION_NAMES and (member := next((name for name in names if is_eu_member(name)), '')):
            return member
    return ''


def sponsorship_rejected(location: str, full_text: str, place_names: Iterable[str] = ()) -> bool:
    '''Return True if the job needs a sponsorship the user requires and the posting does not offer it.

    A job also open to a place the user may work in needs none: "anywhere in Canada or the United
    States" was rejected for naming the United States (StackAdapt 4505446105, 2026-12-22).
    '''
    sponsorship_locations = preferences.sponsorship_required_in()
    # Folded HERE rather than in the accessor: the preference holds place names, and a name folded
    # on the way in cannot be unfolded on the way out. This rule is still a substring match, unlike
    # the two geographic lists -- see AGENTS.md.
    needs_sponsorship = (any(loc.casefold() in location.casefold() for loc in sponsorship_locations)
                         and not place_with_work_rights(location, place_names))
    # A demand for current US authorization places the role in the US whatever its location says; a
    # bare "no sponsorship" names no country and counts only where the user needs it (2026-10-27).
    us_needs_sponsorship = any(_names_us(loc) for loc in sponsorship_locations)
    return (needs_sponsorship and (_states_no_sponsorship(full_text) or 'sponsor' not in full_text.lower())) or (
        us_needs_sponsorship and _requires_current_us_auth(full_text))


async def apply_hard_rules(candidate: dict, extract: dict) -> str | None:
    '''Auto-reject rules; returns the reason, or None if the job survives.

    All rules but the first are deterministic and free. The blacklist runs first because it is
    the most decisive and short-circuits for free when the company name does not match; only an
    exact name hit costs a (cheap) confirmation call. See company_blacklist_reason().
    '''
    full_text = format_extract_text(candidate, extract)

    # Every rule evaluated is recorded in the Job Trace with its inputs, so a Job Audit can show
    # why a job survived each one as well as which one stopped it.
    def passed(rule: str, **inputs: object) -> None:
        job_trace.record('hard_rule', rule=rule, fired=False, **inputs)

    def fired(rule: str, reason: str, **inputs: object) -> str:
        job_trace.record('hard_rule', rule=rule, fired=True, reason=reason, **inputs)
        return reason

    # Both the poster and the end client: a recruiting agency can repost a blacklisted company's
    # role under its own name, which is the same gap end-client dedup closes for applied jobs.
    blacklist_context = '\n'.join(filter(None, [
        f"Company: {extract.get('company') or candidate.get('company', '')}",
        f"Location: {extract.get('location') or ''}",
        f"Title: {extract.get('title') or candidate.get('title', '')}",
    ]))
    description = extract.get('description') or ''
    for name in (extract.get('company') or candidate.get('company', ''), derive_end_client(extract)):
        if name and (reason := await tools_module.company_blacklist_reason(
                name, context=blacklist_context, description=description)):
            return fired('blacklist', f'blacklisted company: {name} ({reason})', name=name)
    passed('blacklist', names=[extract.get('company') or candidate.get('company', ''), derive_end_client(extract)])

    if extract['closed'] or is_closed_text(full_text):
        return fired('closed', 'posting closed (no longer accepting applications)', closed=extract['closed'])
    passed('closed', closed=extract['closed'])
    try:
        posted = parse_posting_date(extract['date_posted'] or candidate['date_posted'])
    except ValueError as ex:
        logger.warning(
            f"{candidate['company']} — {candidate['title']} ({candidate_reference(candidate)}): {ex} "
            f"— treating its age as unknown, so the stale-posting rule does not apply"
        )
        posted = None
    stale_inputs = {'date_posted': extract['date_posted'] or candidate['date_posted'],
                    'posted': posted.isoformat() if posted else None}
    if posted and (date.today() - posted).days > JOB_STALE_AGE_DAYS:
        return fired('stale', f'posting older than {JOB_STALE_AGE_DAYS} days ({posted.isoformat()})', **stale_inputs)
    passed('stale', **stale_inputs)
    place_names = extract.get('place_names') or []
    sponsorship_inputs = {'location': extract['location'],
                          'sponsorship_required_in': list(preferences.sponsorship_required_in()),
                          'place_with_work_rights': place_with_work_rights(extract['location'], place_names)}
    if sponsorship_rejected(extract['location'], full_text, place_names):
        return fired('sponsorship', 'job without explicit visa sponsorship', **sponsorship_inputs)
    passed('sponsorship', **sponsorship_inputs)
    known_languages = preferences.languages()
    if known_languages:
        unsupported = [
            lang.strip() for lang in re.split(r'[,;/]', extract.get('language_requirement', ''))
            if lang.strip() and not any(known in lang.lower() for known in known_languages)
        ]
        if unsupported:
            return fired('language', f'requires unsupported language: {", ".join(unsupported)}',
                         language_requirement=extract.get('language_requirement', ''))
    passed('language', language_requirement=extract.get('language_requirement', ''))
    # A posting WRITTEN in a language the user does not work in (the user's rule, 2026-12-07; a rating
    # cap at `foreign_language_rating_cap` until then). The Valtech posting, a French JD rated 4/5
    # after the extractor translated it, is why this is not left to the rater.
    if written_in := foreign_posting_language(extract):
        return fired('posting_language', f'posting written in an unsupported language: {written_in}',
                     posting_language=extract.get('posting_language', ''))
    passed('posting_language', posting_language=extract.get('posting_language', ''))
    # Where the role is ANCHORED, and separately whether the JD demands a move. A bare location is
    # NOT a residency requirement — "Germany (Remote)" means the role sits in Germany and you could
    # live anywhere in the EU — so the two are judged apart, on different fields.
    location_inputs = {'location': extract.get('location', ''), 'residency_scope': extract.get('residency_scope', ''),
                       'place_names': extract.get('place_names') or [], 'relocation': extract.get('relocation', ''),
                       'workplace_type': derive_workplace_type(extract), 'workplace_quotes': workplace_quotes(extract) or [],
                       'workplace_reason': (extract.get('gate_reasons') or {}).get('workplace_type', '')}
    if region := await location_rejection_reason(extract):
        return fired('location', f'located in an excluded region: {region}', **location_inputs)
    passed('location', **location_inputs)
    if (relocation := str(extract.get('relocation') or '').strip()) and (
            region := await rejected_location(relocation)):
        return fired('relocation', f'relocation required to an excluded region: {region}', relocation=relocation)
    passed('relocation', relocation=relocation)
    degree = derive_education_requirement(extract)
    if degree and degree in preferences.rejected_degrees():
        return fired('degree', f'requires advanced degree: {degree}', education_requirement=degree)
    passed('degree', education_requirement=degree)
    return None


def _unsupported_language(value: str) -> str:
    """The language named, if it is one the user does not work in; '' otherwise.

    For the two SCALAR language fields (`posting_language`, `stated_working_language`), which name
    one language and are not distributions. Returns '' when the field is unset and when no
    languages are configured, so every rule built on this is inert under neutral defaults. Matching
    is by substring in the same direction as the `language_requirement` gate, so 'english (uk)'
    counts as english.
    """
    known = preferences.languages()
    text = str(value or '').strip().lower()
    if not known or not text:
        return ''
    return '' if any(lang in text for lang in known) else text


def foreign_posting_language(extract: dict) -> str:
    """The language the posting is WRITTEN IN, when the user does not read it; '' otherwise."""
    return _unsupported_language(extract.get('posting_language', ''))


def _language_is_known(language: str, known: tuple[str, ...]) -> bool:
    """True when `language` is one the user works in, matched either direction.

    Substring both ways: a configured 'english' matches the classifier's key 'english (uk)', and a
    configured 'english (uk)' matches the key 'english'. The keys are short lowercase names from a
    controlled vocabulary, while a preference may be qualified. An empty name is never a language:
    `'' in lang` is True for every lang, so without this a malformed key would silently count as one
    the user works in and quieten the warning.
    """
    if not language:
        return False
    return any(lang in language or language in lang for lang in known)


def known_language_mass(shares: dict[str, float]) -> float:
    """How much of a location's spoken languages the user actually works in.

    1.0 when nothing is configured or nothing was answered, so every rule built on this is inert
    under neutral defaults -- the same fail-open shape as `_unsupported_language`.
    """
    known = preferences.languages()
    if not known or not shares:
        return 1.0
    return sum(fraction for language, fraction in shares.items() if _language_is_known(language, known))


def language_share_text(shares: dict[str, float]) -> str:
    """'german 60%, english 40%' -- integer percentages, largest share first, adding to 100.

    Integer percentages, not the raw fractions: the shares are exact multiples of 1e-4, and a
    bullet reading 'german 0.6000000000000001' is a measurement shown as noise. The remainder lost
    to flooring goes to the largest fractional parts, so the displayed percentages add to 100.
    """
    ordered = sorted(shares.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ordered:
        return ''
    floors = [(name, int(fraction * 100)) for name, fraction in ordered]
    leftover = 100 - sum(value for _, value in floors)
    by_fraction = sorted(
        range(len(ordered)), key=lambda i: (-(ordered[i][1] * 100 - floors[i][1]), i)
    )
    for index in by_fraction[:leftover]:
        floors[index] = (floors[index][0], floors[index][1] + 1)
    return ', '.join(f'{name} {value}%' for name, value in floors)


def posting_states_working_language(extract: dict) -> bool:
    '''True when the JD itself says anything about the working language.

    What the posting says beats what the location implies, so a stated language (or an explicit
    language requirement) silences the location-derived line entirely.
    '''
    return bool(
        str(extract.get('stated_working_language') or '').strip()
        or str(extract.get('language_requirement') or '').strip()
    )


def verified_role_languages(extract: dict) -> dict[str, float]:
    '''The team's languages from a verified Estimate Role Languages, or {} when there is none.'''
    estimate = extract.get('role_languages_estimate') or {}
    return dict(estimate.get('languages') or {}) if estimate.get('status') == 'verified' else {}


def team_speaks_user_language(extract: dict) -> bool | None:
    '''Whether the team works in a language the user works in, or None when nothing says.

    The posting's stated working language decides first; then a verified Estimate Role Languages, at
    WORKING_LANGUAGE_MIN_KNOWN_MASS. A language the posting only requires decides nothing: it is asked of
    teams that work in the local language too (Exadel, 2026-12-07). True under neutral defaults (no
    `languages` configured), so the location gate branch built on it is inert there.
    '''
    stated = str(extract.get('stated_working_language') or '').strip()
    if stated and preferences.languages():
        return not _unsupported_language(stated)
    if estimated := verified_role_languages(extract):
        return known_language_mass(estimated) >= WORKING_LANGUAGE_MIN_KNOWN_MASS
    return None


def working_language_is_marginal(extract: dict) -> bool:
    """True for a remote job offered across a multi-country area.

    The location's language then describes one office among many, not where the holder works:
    "Spain, remote anywhere in the EU" should not warn as if the job were in Madrid.
    """
    return derive_workplace_type(extract) == 'remote' and (
        extract.get('residency_scope') == 'area_wide' or bool(extract.get('location_broad_area'))
    )


def place_languages_are_foreign(extract: dict) -> bool:
    """True when `languages_without_local_warning` holds less than WORKING_LANGUAGE_MIN_KNOWN_MASS of the
    location's likely spoken languages. False when there are none, or none are configured."""
    shares = extract.get('likely_spoken_languages') or {}
    exempt = preferences.languages_without_local_warning()
    return bool(shares) and bool(exempt) and sum(
        fraction for language, fraction in shares.items() if _language_is_known(language, exempt)
    ) < WORKING_LANGUAGE_MIN_KNOWN_MASS


def posting_states_exempt_working_language(extract: dict) -> bool:
    '''True when the posting says the team works in a language on `languages_without_local_warning`.'''
    stated = str(extract.get('stated_working_language') or '').strip().lower()
    return bool(stated) and any(language in stated for language in preferences.languages_without_local_warning())


def location_languages_warn(extract: dict) -> bool:
    """True when the place's languages are foreign and the posting does not say the team works in English.

    The user's rule (2026-12-07): keep the warning unless the posting says the team works in English, or the
    place is English-speaking. Until then a stated English kept a `Local language:` warning beside the
    `Team works in English` strength (Lucentive, 2026-10-26)."""
    return place_languages_are_foreign(extract) and not posting_states_exempt_working_language(extract)


def working_language_warnings(extract: dict) -> list[str]:
    """The language bullets for the job's workplace and place (Detect Likely Spoken Languages).

    1. A working language the posting states, when the user does not speak it.
    2. The location's likely spoken languages, when `location_languages_warn`. If the posting
       states a working language, the bullet reads `Local language:`: the JD has decided the
       team's language, but the place still decides daily life. This used to stay silent once the
       JD stated a language, so Lucentive's English team at a Portugal hub, Portuguese 70%, never
       warned (2026-10-26). Marked marginal for a remote role across a multi-country area.
    """
    warnings: list[str] = []
    stated_by_posting = posting_states_working_language(extract)
    if stated_by_posting and (stated := _unsupported_language(extract.get('stated_working_language', ''))):
        warnings.append(f'Working language: {stated.title()} (stated in posting)')
    estimated = verified_role_languages(extract)
    if estimated and known_language_mass(estimated) < WORKING_LANGUAGE_MIN_KNOWN_MASS:
        warnings.append(f'Expected team languages (model estimate from posting): {language_share_text(estimated)}')
    if extract.get('location_gate_needs_team_language') and team_speaks_user_language(extract) is None:
        warnings.append('Team language unknown — location gate not applied (remote, in a place on would_not_live_here)')
    if not location_languages_warn(extract):
        return warnings
    location = extract.get('location') or 'location not stated'
    spoken = language_share_text(extract['likely_spoken_languages'])
    label = 'Local language' if stated_by_posting or estimated else 'Likely spoken languages'
    marginal = ' (marginal — remote across a multilingual area)' if working_language_is_marginal(extract) else ''
    warnings.append(f'{label}{marginal}: {spoken} — {location}')
    return warnings


def deterministic_pros(extract: dict) -> list[str]:
    """Strengths stated in code, shown before the rater's (Build Deterministic Warnings).

    One so far: the posting says the team works in a language the user speaks, at a place whose
    own languages warn. The warning alone read as if the job were in Portuguese; the user wants
    the stated English said outright, as a strength (2026-10-26).
    """
    if not preferences.languages() or not place_languages_are_foreign(extract):
        return []
    stated = str(extract.get('stated_working_language') or '').strip()
    if stated:
        return [] if _unsupported_language(stated) else [f'Team works in {stated.title()} (stated in posting)']
    estimated = verified_role_languages(extract)
    if not estimated or known_language_mass(estimated) < WORKING_LANGUAGE_MIN_KNOWN_MASS:
        return []
    known = preferences.languages()
    top = max((item for item in estimated.items() if _language_is_known(item[0], known)), key=lambda item: item[1])
    return [f'Team likely works in {top[0].title()} (model estimate)']


def merge_pros(deterministic: list[str], llm_pros: list[str]) -> list[str]:
    """Deterministic pros first, then the rater's, dropping case-insensitive duplicates."""
    return _unique_bullets([*deterministic, *llm_pros])


def _unique_bullets(items: list[str]) -> list[str]:
    '''Stripped, non-empty, first occurrence of each case-insensitive text, in order.'''
    merged: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            merged.append(text)
    return merged


async def derive_likely_spoken_languages(extract: dict) -> dict[str, float]:
    """The languages a professional team at the job's location likely works in. NO gate reads this.

    A place implies languages -- Paris implies French, Montreal French, Toronto English -- and that
    is world knowledge about a location, not a judgement about the posting. It is the language
    business is actually done in, not the national one: Luxembourg answered `luxembourgish` under
    the old national-language question (2026-09-29). The answer is a DISTRIBUTION (2026-10-14),
    because a single language forced a coin flip on an ambiguous place -- "Berlin, Germany (Remote
    across Europe)" came back `english` or `german` depending on the sample -- and a split says what
    one word cannot. So the cached classifier is the only source: it cannot answer two Berlin jobs
    differently, within a run or across runs.

    The extractor used to supply this too, under a rule where its foreign finding won over the
    classifier's. That bought one thing -- a language named only in the body, like Valtech's
    "colleagues outside Quebec" on a `Canada (Remote)` posting -- at the cost of a fact about a
    place being decided per job by a model. A foreign language named in the body is no longer
    detected; a foreign language the JD is WRITTEN in still is, via `posting_language`, which is a
    fact about the page and stays a model judgement for that reason.
    """
    facts = await classify_location(extract.get('location', ''))
    shares = facts.get('likely_spoken_languages')
    return dict(shares) if isinstance(shares, dict) else {}


async def resolve_listed_location(extract: dict, listed: str) -> None:
    """Record LinkedIn's header-card location on the extract and whether it disagrees with the
    posting's. Fills an empty `location` from it. NO gate reads either field.

    Two failures prompted this (2026-10-26). For Evotym (job 4482332200) the extractor returned no
    location at all while the card said 'Cyprus', so the gate, the warnings and the notification
    all saw none. For Lucentive (job 4481299924) the card said 'Eu, Normandy, France' and the body
    said 'Portugal hub'. Neither source can be trusted alone, so when both name countries and
    share none, both are shown. A text naming no country ('European Union', 'Remote') is never a
    mismatch.
    """
    extract['listed_location'] = listed
    extract['listed_location_mismatch'] = False
    if not listed:
        return
    if not str(extract.get('location') or '').strip():
        logger.info(f"Location: the extract has none; using the header card's {listed!r}")
        extract['location'] = listed
        return
    listed_countries = set((await classify_location(listed)).get('countries') or ())
    posting_countries = set((await classify_location(extract['location'])).get('countries') or ())
    extract['listed_location_mismatch'] = bool(
        listed_countries and posting_countries and not listed_countries & posting_countries)


def commute_location_is_acceptable(location: str, place_names: Sequence[str] = ()) -> bool:
    """True if the user would travel to an OFFICE here. Drives the hybrid/on-site cap only.

    Deliberately NOT the same question as `location_is_allowed`. One list used to answer both, and
    because `Spain` was on it (somewhere the user would live), an on-site role in Ourense inherited
    the exemption and could score 5.

    `place_names` are the other names the classifier says this place goes by, resolved once per
    candidate into `extract['place_names']`; passing them is what lets a posting saying `Torino`
    match a list saying `Turin`.
    """
    candidates = (location, *place_names)
    return any(
        location_token_matches(token, candidate)
        for token in preferences.would_commute_here()
        for candidate in candidates
    )


def location_is_allowed(location: str, place_names: Sequence[str] = ()) -> bool:
    """True if the user would BE here — the geographic gate's exemption.

    Reads the union of `would_live_here` and `would_commute_here`: commuting somewhere implies
    being there, so a city on the commute list never needs repeating on the live list.
    """
    candidates = (location, *place_names)
    return any(
        location_token_matches(token, candidate)
        for token in preferences.would_live_here() + preferences.would_commute_here()
        for candidate in candidates
    )


# Countries this run guessed about, in order: country -> (guess, reason). Resolved at the end of
# the run into one appended block and one Telegram, rather than a call and a message per posting.
_location_guesses: dict[str, tuple[str, str]] = {}

_GUESS_PROMPT = '''Someone filters job postings by where the role is anchored. These are the places
they have told us about:

- would live here: {live}
- would NOT live here: {not_live}

They have said nothing about "{country}". Judging ONLY by the pattern of the two lists above, which
is it more like?

Call submit_location_guess with your guess and one short sentence of reason.
'''
_GUESS_TOOL_NAME = 'submit_location_guess'
_GUESS_TOOL_DESCRIPTION = 'Submit which list the unlisted country is more like.'
_GUESS_TOOL_PARAMETERS = {
    'type': 'object', 'required': ['guess', 'reason'],
    'properties': {'guess': {'type': 'string', 'enum': ['would_live', 'would_not_live']},
                   'reason': {'type': 'string', 'description': 'One short sentence'}},
}


def _trim(text: str, limit: int) -> str:
    """Cut at a word boundary. This string lands in a YAML comment and a Telegram message, and a
    mid-word cut ('...northern and western European countries l') reads as a bug in both."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(' ', 1)[0].rstrip(',;:') + '…'


def queue_location_guess(country: str) -> None:
    '''Note a country nothing on the lists names. Guessed once per run, resolved at run end.'''
    if country and country not in _location_guesses:
        _location_guesses[country] = ('', '')


def reset_location_guesses() -> None:
    _location_guesses.clear()


# Verify Source Reference: exempt — a guess about the user's preference, labelled as a guess and gating nothing.
async def resolve_location_guesses(stage_stats: dict | None = None) -> list[tuple[str, str, str]]:
    '''Ask about each queued country, record the answers, return (place, guess, reason) rows.

    Fails open and quietly: no guess, nothing appended, nothing reported, every posting already
    passed. Same stance as the location classifier, for the same reason -- nothing the user wrote
    down matched, so an outage must not begin rejecting.
    '''
    pending = [c for c, (guess, _r) in _location_guesses.items() if not guess]
    if not pending:
        return []
    live = list(preferences.would_live_here()) or ['(none)']
    not_live = list(preferences.would_not_live_here()) or ['(none)']
    for country in pending:
        try:
            try:
                answer, reply = await chat_openrouter_tool(
                    _GUESS_PROMPT.format(live=live, not_live=not_live, country=country),
                    _GUESS_TOOL_NAME, _GUESS_TOOL_DESCRIPTION, _GUESS_TOOL_PARAMETERS,
                    model=model_for('location_guess'),
                )
            except UnusableToolCallError as ex:
                if stage_stats is not None:
                    stage_stats['cost'] = stage_stats.get('cost', 0.0) + ex.cost_usd
                raise
            if stage_stats is not None:
                stage_stats['cost'] = stage_stats.get('cost', 0.0) + reply.cost_usd
            guess = answer['guess']
            _location_guesses[country] = (
                'would live' if guess == 'would_live' else 'would NOT live',
                _trim(' '.join(str(answer.get('reason') or '').split()), LOCATION_GUESS_REASON_MAX_CHARS),
            )
            logger.info(f'Location guess: {country} -> {_location_guesses[country][0]} ({reply.describe()})')
        except Exception as ex:
            logger.warning(f'Could not guess about {country!r}: {unwrap_exception(ex)}')
            _location_guesses.pop(country, None)
    return [(c, guess, reason) for c, (guess, reason) in _location_guesses.items() if guess]


def location_guess_notification(rows: list[tuple[str, str, str]]) -> str:
    '''The batched Telegram. One message per run, not one per posting.'''
    lines = [f'\u2753 Location guesses needing your confirmation ({len(rows)})', '']
    for place, guess, reason in rows:
        lines.append(f'\u2022 {place} \u2192 {guess}')
        if reason:
            lines.append(f'    {reason}')
    lines += [
        '',
        'These are GUESSES and gate nothing — those jobs were still rated and shown.',
        'Move each into would_live_here or would_not_live_here in preferences.yaml.',
    ]
    return '\n'.join(lines)


async def rejected_location(text: str, *, residency_spare: str = 'none',
                            team_speaks_user_language: bool | None = None) -> str:
    """The `would_not_live_here` entry `text` is rejected on, or '' to keep it.

    Purely geographic. This deliberately reads NO language field: an earlier design rejected on
    "non-English AND not on the acceptable list", which got the right answers for the wrong reason
    and would have excluded a French-language remote role in Canada — the exempt list named
    Vancouver and British Columbia but not Canada itself. What language is spoken somewhere is a
    separate fact (`likely_spoken_languages`), it warns only, and must never be folded back in here.

    In order, cheapest first:
      1. unconfigured (`would_live_here` and `would_not_live_here` both empty) -> '', and no
         classifier call is ever made
      2. an exempt place (`would_live_here` or `would_commute_here`) wins outright, so `France` can
         sit on the deny list while Toulouse and Nice still pass
      3. the cached classifier, then the exempt lists again against its `place_names`
      4. `broad_area`, or the residency spare below -> ''
      5. `would_not_live_here`: a rejection only when EVERY named country is on it — so 'the UK or
         the Netherlands' passes — and a text naming no country is rejected only on a literal match
      6. a country no list names is queued for a guess, and the posting is kept

    `residency_spare` says how far the JD lets the holder live from the anchor. It sits ABOVE the
    deny list on purpose: `would_not_live_here` says where the user will not LIVE, so it bites only
    when the job pins residence to the anchor. A silent EU anchor means living elsewhere in the EU.
    Pinned by `test_would_not_live_here_applies_only_when_residence_is_pinned`.
      - 'none'     — judge the anchor (hybrid/on-site, or the JD pins residence to it)
      - 'any_area' — the JD offers a multi-country area; keep, exactly like `broad_area`
      - 'eu_only'  — the JD is silent; keep IF every named country is an EU member state, because
                     an EU anchor implies work rights the user has and a UK or Serbian one does not.
                     Except (the user's rule, 2026-12-07): when every one of those countries is on
                     `would_not_live_here` and `team_speaks_user_language` is False, reject. A silent
                     "Poland (Remote)" whose team works in Polish is a job in Poland. None (nothing
                     says) keeps the job; the caller warns that the gate was not applied.
    """
    # Whitespace only. The text is NOT lowercased any more: the lists hold proper names ('Málaga',
    # not 'malaga') and are matched against the text as written. `classify_location` is unaffected
    # -- `cache_key` lowercases for its own key, because case is not geography.
    haystack = ' '.join(str(text or '').split())
    if not haystack:
        return ''
    if not (preferences.would_live_here() or preferences.would_not_live_here()):
        return ''
    if location_is_allowed(haystack):
        return ''

    # Everything below needs to know EVERY country the text names, so it happens after the
    # (cached) classifier rather than against the raw string. Matching the deny list on the raw
    # text alone would reject "Germany or Spain (Remote)" on Germany while Spain is right there,
    # and "European Union (Remote, UK and EU)" on a country it only mentions in passing.
    facts = await classify_location(haystack)
    # Tier 3a: the same two lists again, now against every name the classifier says this place goes
    # by. This is what reaches an exonym no normalization can ('Sevilla' -> the listed 'Seville',
    # 'Torino' -> 'Turin'), and it is why the lists no longer need hand-maintained spelling pairs.
    # Order matches tiers 1 and 2 exactly: exempt wins over deny.
    place_names = facts.get('place_names') or []
    if any(location_is_allowed(name) for name in place_names):
        return ''
    # A whole multi-country area on offer is itself an unrejected option: "European Union (Remote,
    # UK and EU)" is not a UK-only role just because the UK is the one country it names. Found by
    # the live backtest, which flipped a 5/5 posting of exactly that shape. A single country phrased
    # expansively ("Berlin, Germany (Remote across Europe)") is NOT this — it stays anchored.
    if facts.get('broad_area'):
        return ''
    # The JD's own statement about residence, where broad_area is the location string's. Same
    # idea, two sources: the classifier reads the location, the extractor reads the body.
    if residency_spare == 'any_area':
        return ''
    countries_named = facts.get('countries') or []
    deny_tokens = preferences.would_not_live_here()

    def _denied(country: str) -> str:
        # Against the country AND, when only one is named, the other names it goes by -- so a
        # posting saying 'Praha, Czech Republic' is denied by a list saying 'Czechia'.
        names = [country, *(place_names if len(countries_named) == 1 else ())]
        return next(
            (token for token in deny_tokens
             if any(location_token_matches(token, name) for name in names)), '',
        )

    if residency_spare == 'eu_only' and countries_named and all(
        is_eu_member(country) for country in countries_named
    ):
        if team_speaks_user_language is False and all(denials := [_denied(c) for c in countries_named]):
            # No word "language" here: _hard_rule_category is an ordered substring dispatcher.
            known = ' or '.join(name.title() for name in preferences.languages())
            return f'{denials[0]} — remote, and the team does not work in {known}'
        return ''

    if not countries_named:
        # The classifier resolved no country, so there is nothing to reason about per-country --
        # but the text may still literally name a place on the list ('Blockedland (Remote)').
        return next(
            (token for token in deny_tokens
             if location_token_matches(token, haystack)
             or any(location_token_matches(token, name) for name in place_names)),
            '',
        )

    # Rejected only when EVERY country on offer is one you would not live in -- "Spain or the
    # Netherlands" leaves you somewhere to be, and so does a whole area. Same rule the region
    # policy used before the lists replaced it.
    denials = [_denied(country) for country in countries_named]
    if all(denials):
        return denials[0]

    undecided = [
        country for country, denial in zip(countries_named, denials, strict=True)
        if not denial
        and not any(location_token_matches(t, country) for t in preferences.would_live_here())
        and not any(location_token_matches(t, country) for t in preferences.not_yet_bucketed())
    ]
    # Nothing the user wrote down names these. Guess once, record it, tell them -- and KEEP the
    # posting. A guess must never reject: the point of the bucketing loop is that the user
    # corrects it, which they cannot do for a job they were never shown.
    for country in undecided:
        queue_location_guess(country)
    return ''


def residency_spare(extract: dict) -> str:
    """'none' | 'eu_only' | 'any_area' — how far the JD lets the holder live from the anchor."""
    if derive_workplace_type(extract) in {'hybrid', 'onsite'}:
        return 'none'          # an office pins you regardless of what the text says
    return {'country_only': 'none', 'area_wide': 'any_area'}.get(derive_residency_scope(extract), 'eu_only')


def _folded_names(classified: dict) -> list[str]:
    return [' '.join(str(name).split()).casefold() for name in classified.get('place_names') or [] if str(name).strip()]


async def may_be_within(place: str, area: str) -> bool:
    '''Whether a job listed at `place` may be done in `area` (Reject Card-Ruled-Out Job).

    Yes when `place` lies in `area` ("Vancouver, BC" in Vancouver: `area`'s own name is among the
    place's names), or when `place` is a wider area holding it ("Canada", "British Columbia": the
    place's own name is among `area`'s names). Either way the place's country, its outermost name,
    must be among `area`'s names too: a shared town name is not the same place (2026-11-06:
    Richmond, Virginia matched Richmond, British Columbia; Vancouver, Washington would have matched
    Vancouver). The classifier lists a place's names from the most specific out (Vancouver, British
    Columbia, Canada).
    '''
    place_names = _folded_names(await classify_location(place))
    area_names = _folded_names(await classify_location(area))
    if not place_names or not area_names or place_names[-1] not in area_names:
        return False
    folded_area = ' '.join(area.split()).casefold()
    return folded_area in place_names or area_names[0] in place_names or place_names[0] in area_names


async def card_rejection_reason(title: str, card_location: str) -> str:
    '''Why the search card alone rules this job out, or '' to read its page (Reject Card-Ruled-Out Job).

    An On-site card when `card_filter.skip_onsite`; a Hybrid card whose place may not be within any
    `card_filter.hybrid_only_in` place. Fails open: a place the classifier cannot name, or a failed
    check, reads the page.
    '''
    workplace = card_workplace(card_location)
    if workplace == 'onsite' and preferences.card_skip_onsite():
        return 'on-site card (card_filter.skip_onsite)'
    areas = preferences.card_hybrid_only_in()
    if workplace != 'hybrid' or not areas:
        return ''
    place = card_place(card_location)
    try:
        if not _folded_names(await classify_location(place)):
            return ''
        for area in areas:
            if await may_be_within(place, area):
                return ''
    except Exception as ex:
        logger.warning(f'Card check for {title!r} ({card_location!r}) failed, reading the page instead: '
                       f'{unwrap_exception(ex)}')
        return ''
    return f'hybrid card outside card_filter.hybrid_only_in: {place}'


async def location_rejection_reason(extract: dict) -> str:
    """The geographic reason to reject this posting, or '' to keep it.

    `rejected_location` asks "would the user live in the place this text names". That is the right
    question only once you know the posting actually requires living there. A remote role ANCHORED
    in Romania may mean "live in Romania" or "live anywhere in the EU", and those are opposite
    answers to the same location string — which is why the anchor alone was the wrong input.

    The `relocation` hard rule is unchanged and still runs separately, unspared: it is the JD
    asserting a categorical requirement rather than code inferring one from a location string.
    """
    spare = residency_spare(extract)
    reason = await rejected_location(extract.get('location', ''), residency_spare=spare,
                                     team_speaks_user_language=team_speaks_user_language(extract))
    if not reason or spare != 'none':
        return reason
    scope = derive_residency_scope(extract)
    # A posting that lists several places is judged on all of them, not on the one LinkedIn shows: a job
    # listed in Belgium and open to "France, Belgium or Spain" can be done from Spain (Alan, 2026-12-24).
    relocation = str(extract.get('relocation') or '').strip()
    if scope == 'area_wide' and relocation and not await rejected_location(relocation):
        logger.info(f"Location gate: {extract.get('company')} — {extract.get('title')}: the listed place is excluded "
                    f'({reason}), but the posting also accepts {relocation!r}; kept')
        return ''
    # No 'relocation required' and no 'language' in these suffixes: _hard_rule_category is an ordered
    # substring dispatcher and either phrase would misbucket the funnel counter. No quote either: the
    # reason also names the saved file. location_rejection_evidence() carries the quotes.
    workplace_type = derive_workplace_type(extract)
    decided_by = [workplace_type] if workplace_type in {'hybrid', 'onsite'} else []
    if scope == 'country_only':
        decided_by.append('residency pinned to the anchor country')
    return f"{reason} — {'; '.join(decided_by)}" if decided_by else reason


def location_rejection_evidence(extract: dict) -> list[str]:
    '''What a location or relocation rejection stood on: each deciding field's value, the posting's words
    and the model's reason, for the run log and the saved job (NFR Observability, 2026-12-26).

    A passage shared by several deciding fields is printed once, numbered, on a final `quotes:` line;
    each field names the numbers it stood on.'''
    gate_quotes = extract.get('gate_quotes') or {}
    gate_reasons = extract.get('gate_reasons') or {}
    extract_quotes = extract.get('quotes') or {}
    quote_numbers: dict[str, int] = {}
    lines = []
    for label, field_name, value, quotes in (
        ('Workplace decided', 'workplace_type', derive_workplace_type(extract), workplace_quotes(extract)),
        ('Residency scope decided', 'residency_scope', derive_residency_scope(extract),
         gate_quotes.get('residency_scope') or extract_quotes.get('residency_scope')),
        ('Places accepted', 'relocation', str(extract.get('relocation') or ''),
         gate_quotes.get('relocation') or extract_quotes.get('relocation')),
    ):
        if isinstance(quotes, str):
            quotes = [quotes]
        numbers = []
        for quote in quotes or []:
            if not str(quote).strip():
                continue
            if quote not in quote_numbers:
                quote_numbers[quote] = len(quote_numbers) + 1
            numbers.append(quote_numbers[quote])
        parts = [f"{label}: {value or 'not stated'}"]
        if numbers:
            parts.append(f"[{','.join(map(str, numbers))}]")
        if reason := gate_reasons.get(field_name, ''):
            parts.append(f'— {reason}')
        lines.append(' '.join(parts))
    if quote_numbers:
        lines.append('quotes: ' + ' '.join(
            f'[{number}] "{quote}"' for quote, number in sorted(quote_numbers.items(), key=lambda item: item[1])
        ))
    return lines


async def location_gate_needs_team_language(extract: dict) -> bool:
    '''True when the location gate's answer depends on the team's language: a remote job, silent on
    residence, anchored only in EU countries on `would_not_live_here` (see `rejected_location`).'''
    spare = residency_spare(extract)
    return spare == 'eu_only' and bool(await rejected_location(
        extract.get('location', ''), residency_spare=spare, team_speaks_user_language=False))


def apply_rating_caps(extract: dict, rating: int) -> tuple[int, str]:
    """Deterministic post-rating ceilings. Returns (rating, reason) — reason is '' if uncapped.

    A cap is not a rejection: the job is still saved and still appears in the audit log, it just
    never crosses the RATING_NOTIFICATION_THRESHOLD (should_notify_based_on_rating). This backstops the evaluator prompt, which has
    demonstrably rated a hybrid role in an unacceptable location 4/5 while naming the hybrid
    location as a drawback in its own reasoning — and, on the Valtech posting, rated a
    French-language JD 4/5 after silently translating it into English while condensing.

    Several caps can apply at once; the lowest wins and every applicable reason is reported, so
    the log line and the saved job say everything that held the rating down.
    """
    caps: list[tuple[int, str]] = []

    workplace_type = derive_workplace_type(extract)
    if workplace_type in {'hybrid', 'onsite'} and not commute_location_is_acceptable(
        extract.get('location', ''), extract.get('place_names') or ()
    ):
        location = extract.get('location') or 'unspecified location'
        caps.append((
            preferences.hybrid_rating_cap(),
            f'{workplace_type} in {location} (not an acceptable hybrid location)',
        ))

    applicable = [(cap, reason) for cap, reason in caps if rating > cap]
    if not applicable:
        return rating, ''
    return min(cap for cap, _ in applicable), '; '.join(reason for _, reason in applicable)


# The header card's employment types that make a role a contract (LINKEDIN_EMPLOYMENT_TYPES).
CONTRACT_EMPLOYMENT_TYPES = ('Contract', 'Temporary')
_CONTRACT_RE = re.compile(
    r'\bcontract(?:or)?\b|\bfreelance\b|\bday\s*rate\b|\b\d+\s*-\s*\d+\s*months?\b|\bfixed[\s-]term\b'
    # 'Temporary position up to 12 months' was caught by the rater and missed here (2026-09-15).
    # Only true immigration collocations are excluded — the original bare stems ('work', 'study',
    # 'or permanent') were prefix matches that also swallowed employment phrasing:
    # 'temporary work assignment', 'temporary workforce', 'temporary or permanent basis'.
    r'|\btemporary\b(?!\s+(?:(?:foreign\s+)?(?:work|study)(?:\s+or\s+(?:work|study))?'
    r'\s+(?:permit|visa|authoriz\w+|pass)|foreign\s+worker|residen\w*|visa|permit|entry|stay|'
    r'migration|or\s+permanent\s+residen\w*))',
    re.IGNORECASE,
)

NO_SALARY_WARNING = 'No salary listed'
# Every code-emitted line about an INCOMPLETE range starts with this, so `merge_salary_warning`
# and the tests have one place to ask "did code already say something about the salary here?".
PARTIAL_SALARY_WARNING_PREFIX = 'Partial salary'
UNREADABLE_SALARY_WARNING_PREFIX = 'Salary not interpretable'
# Emitted only when code could make the comparison itself (see salary_meets_target).
BELOW_TARGET_SALARY_WARNING_PREFIX = 'Salary below target'
# Emitted beside the salary line, never instead of it: the figure is what the page said.
IMPLAUSIBLE_SALARY_WARNING_PREFIX = 'Implausible salary'

# What each reading is worth telling the user. The table is the policy, and it lives in code: the
# classifier reports what a string says, this decides what that means (see salary.py's docstring).
_SALARY_WARNING_BY_KIND = {
    'absent': NO_SALARY_WARNING,
    'floor_only': f'{PARTIAL_SALARY_WARNING_PREFIX} — only a lower bound: {{text}}',
    'ceiling_only': f'{PARTIAL_SALARY_WARNING_PREFIX} — only an upper bound: {{text}}',
    'single': f'{PARTIAL_SALARY_WARNING_PREFIX} — a single figure, no range: {{text}}',
    'unclassified': f'{UNREADABLE_SALARY_WARNING_PREFIX}: {{text}}',
}


def salary_warning(extract: dict) -> str | None:
    """The one salary line code emits for this posting, or None when the range is complete.

    'Salary not interpretable' deliberately does not say "no salary": the string said something,
    and reporting an unreadable value as an absent one is how a figure disappears quietly.
    """
    facts = salary_facts_of(extract)
    template = _SALARY_WARNING_BY_KIND.get(facts['kind'])
    return template.format(text=facts['text']) if template else None


# A range that bundles bonus or variable pay is not a base range, so it cannot be compared with a
# BASE target: '144,600–322,500 CAD (combined base + variable incentive target)' would read as on
# target while the rater's 'base salary could sit near or below target' was the real point
# (replayed over the saved corpus, 2026-09-23). '…base salary, plus bonus' is still base.
_NOT_BASE_PAY_RE = re.compile(
    r'\bOTE\b|\bon[- ]target earnings\b|\bcombined\b|\btotal (?:target )?(?:cash|comp\w*)\b'
    r'|\bvariable\b|\bbase (?:plus|and) bonus\b',
    re.IGNORECASE,
)


def salary_meets_target(extract: dict) -> bool | None:
    """Whether a complete annual range reaches the base target by its UPPER bound; None when code
    cannot decide.

    The rater judged ranges by their midpoint or lower half: for job 4470446597 it warned 'Base
    target … sits in upper half of range; lower bound well below target' about a range whose top
    cleared the target, which the user considers on target because the band is negotiable
    (2026-09-23). Code decides only a two-ended annual range quoted in the target's own
    currency — a bare '$', another currency or an hourly rate needs a conversion code does not
    make, so those stay with the rater. So does a string stating several ranges (one per region or
    per tier): the reading keeps only the first, and judging the rest is not a bound comparison. And so
    does a range that includes bonus or variable pay, which is not comparable with a base target.
    """
    target = preferences.salary_target()
    if target is None:
        return None
    amount, currency = target
    facts = salary_facts_of(extract)
    if (
        facts['kind'] != 'range' or facts['period'] != 'year'
        or facts['currency'] != currency or facts['maximum'] is None
        or not bounds_cover_the_text(facts) or _NOT_BASE_PAY_RE.search(facts['text'])
    ):
        return None
    return facts['maximum'] >= amount


def estimate_meets_target(extract: dict) -> bool | None:
    """Whether the model estimate shown for a posting with no figure reaches the base target by its
    UPPER bound -- salary_meets_target's rule; None when code cannot decide.

    Read from the estimate's own figures when it is in the target currency, else from its
    code-computed conversion into that currency, else from the day's rate even for a currency the
    user keeps as written (fx.amount_for_comparison; job 4487361414, 2026-11-07: a EUR estimate had
    no conversion to compare). Annual only. None -- no estimate, no target, another period, no
    rate -- keeps the rater's labelled guess visible, so a failure shows more rather than less.
    Its one use is to DROP that guess (merge_salary_warning); it never adds a warning, a cap or a
    gate, and it runs after rating, so it never reaches the rater.
    """
    target = preferences.salary_target()
    estimate = extract.get('salary_estimate')
    if target is None or not estimate or estimate.get('period') != 'year':
        return None
    amount, currency = target
    figures = estimate if estimate.get('currency') == currency else estimate.get('conversion')
    if figures and figures.get('currency') == currency and figures.get('maximum') is not None:
        return figures['maximum'] >= amount
    maximum = fx.amount_for_comparison(estimate.get('maximum'), estimate.get('currency') or '', currency)
    if maximum is None:
        return None
    return maximum >= amount


def below_target_salary_warning(extract: dict) -> str | None:
    '''The code-emitted below-target line, or None unless code decided the range falls short.'''
    if salary_meets_target(extract) is not False:
        return None
    amount, currency = preferences.salary_target()
    return (
        f'{BELOW_TARGET_SALARY_WARNING_PREFIX} — whole range under {currency} {amount:,.0f}: '
        f"{salary_facts_of(extract)['text']}"
    )


def implausible_salary_warning(extract: dict) -> str | None:
    '''A line for an annual figure too small to be a salary, or None.

    The figure is faithful — '100 CAD/yr' was on LinkedIn's own pill (job 4479042966, 2026-10-14) —
    so it is shown as extracted; this only says it cannot be what the employer meant.
    '''
    facts = salary_facts_of(extract)
    if facts.get('period') != 'year':
        return None
    bounds = [b for b in (facts.get('minimum'), facts.get('maximum')) if isinstance(b, (int, float))]
    if not bounds or max(bounds) >= SALARY_IMPLAUSIBLE_ANNUAL_FLOOR:
        return None
    return (f'{IMPLAUSIBLE_SALARY_WARNING_PREFIX} — under {SALARY_IMPLAUSIBLE_ANNUAL_FLOOR:,} a year, '
            f"likely a typo on the posting: {facts['text']}")


def is_code_emitted_salary_warning(warning: str) -> bool:
    '''True for any salary line this module produced, whichever reading produced it.'''
    text = str(warning).strip()
    return (
        text == NO_SALARY_WARNING
        or text.startswith(PARTIAL_SALARY_WARNING_PREFIX)
        or text.startswith(UNREADABLE_SALARY_WARNING_PREFIX)
        or text.startswith(BELOW_TARGET_SALARY_WARNING_PREFIX)
    )


def salary_figure_listed(extract: dict) -> bool:
    """True only when the salary field states an actual figure.

    The extractor fills the field with text that says there is no salary — 'Not specified',
    'Competitive salary', 'Not stated ("competitive compensation")' — so a truthiness check read
    196 saved postings as salaried and warned about none of them, more than the 166 it did warn
    about (2026-09-15). That lesson is now the `absent` reading in salary.py, which this defers to;
    a digit test alone could not tell a complete range from one end of one (2026-09-22).
    """
    return salary_facts_of(extract)['kind'] != 'absent'


async def already_applied_warnings(candidate: dict, extract: dict, extract_text: str, page: JobPage | None,
                                   playwright_mcp_url: str, stage_stats: dict) -> tuple[list[str], dict[str, int]]:
    '''Search Organization for the poster (unless an agency) and the end client: (the warning lines,
    the funnel counters it raised: organization_search_undecided, organization_search_failed).

    The poster's LinkedIn About page is read here (identify_poster: cached per slug, once ever) so
    its Website, Parent and Affiliated pages reach step 1. A LinkedInBlockedError propagates.
    '''
    records = tools_module.applied_records()
    search_stats: dict = {}
    warnings = []
    if not derive_agency_posting(extract):
        slug = page.company_slug if page is not None else ''
        identity = (await identify_poster(slug, candidate, playwright_mcp_url, stage_stats['extraction'])
                    if slug else None)
        if warning := await organization_search.warn_if_applied(
                candidate['company'], slug, identity, extract_text, records, search_stats, 'poster'):
            warnings.append(warning)
    end_client = derive_end_client(extract)
    end_client_warning = ''
    if end_client and fold_exact(end_client) != fold_exact(candidate['company']):
        end_client_warning = await organization_search.warn_if_applied(
            end_client, '', None, extract_text, records, search_stats, 'end client')
    if end_client_warning:
        warnings.append(end_client_warning)
    stage_stats['extraction']['cost'] = stage_stats['extraction'].get('cost', 0.0) + search_stats.pop('cost', 0.0)
    return warnings, search_stats


def build_deterministic_warnings(candidate: dict, extract: dict) -> list[str]:
    """Warnings derived in code from the extract, independent of what the rater chose to report.

    The rater cannot be trusted to surface these on its own — it saw 'Hybrid - 2-3 days onsite'
    for the DevologyX posting and still rated it 4/5 without warning.
    """
    warnings: list[str] = []

    # Search Organization's matches (2026-11-19): a Stage 2 match warns, it no longer rejects.
    warnings.extend(extract.get('already_applied_warnings') or [])

    workplace_type = derive_workplace_type(extract)
    if workplace_type in {'hybrid', 'onsite'}:
        label = 'Hybrid' if workplace_type == 'hybrid' else 'On-site'
        location = extract.get('location') or 'location not stated'
        warning = f'{label} — {location}'
        if not commute_location_is_acceptable(extract.get('location', ''), extract.get('place_names') or ()):
            warning += ' (not somewhere you would commute)'
        warnings.append(warning)
    # Meetings once a month or less often do not make a job hybrid (the user's rule, 2026-12-26), but they
    # are travel, so the posting's words are shown.
    elif meetings := ' '.join(str(extract.get('occasional_meetings_quote') or '').split()):
        warnings.append(f'Occasional in-person meetings — the posting: "{meetings}"')

    if lag := extract.get('page_copy_lag_days'):
        warnings.append(f'Page read from a copy about {lag} days old — the posting may have closed since; '
                        'its age is from the search card')

    if extract.get('listed_location_mismatch'):
        warnings.append(f"Location mismatch — LinkedIn lists \"{extract.get('listed_location')}\"; "
                        f"posting says \"{extract.get('location')}\"")

    # Two independent language facts. A posting written in another language gets the first (and a
    # rating cap); an English posting in a non-English workplace gets only the second. The Valtech
    # posting — a French JD the extractor handed back as English prose — was rated 4/5 and
    # notified with neither, which is why neither is left to the rater.
    if language := foreign_posting_language(extract):
        warnings.append(f'Posting written in {language.title()} — not English')

    warnings.extend(working_language_warnings(extract))

    location = extract.get('location') or ''
    if guessed := next(
        (token for token in preferences.not_yet_bucketed()
         if location_token_matches(token, location)
         or any(location_token_matches(token, n) for n in extract.get('place_names') or ())),
        '',
    ):
        warnings.append(
            f'Location not yet bucketed: {guessed} — the agent guessed about it; confirm it in '
            f'preferences.yaml'
        )

    if extract.get('relocation') and not relocation_already_met(extract['relocation']):
        warnings.append(relocation_warning(extract))

    if (extract.get('employment_type') in CONTRACT_EMPLOYMENT_TYPES
            or _CONTRACT_RE.search(f"{extract.get('title', '')} {extract.get('description', '')}")):
        warnings.append('Contract role — full-time preferred')

    # Absent, one-ended, a lone figure or unreadable — each says something different, and a digit
    # test said the same thing about all four (2026-09-22). See salary.py.
    if warning := salary_warning(extract) or below_target_salary_warning(extract):
        warnings.append(warning)
    if warning := implausible_salary_warning(extract):
        warnings.append(warning)

    return warnings


def repost_warning(repost: dict, same_run: bool) -> str:
    '''The saved job's line naming the earlier posting a repost re-advertises, and where its
    notification went: into that posting's message (same run) or a follow-up (an earlier run's).

    Built in code, like every other deterministic warning, and written into the saved job as well as
    the audit log, so the grouping can be checked later against the posting it was grouped with.
    '''
    context = ', '.join(str(repost.get(k) or '').strip() for k in ('notified', 'location', 'salary') if repost.get(k))
    return (
        f"Likely repost of job {repost.get('job_id', '')}"
        + (f' (notified {context})' if context else '')
        + (' — combined into its notification' if same_run else ' — notified as a follow-up')
    )


# The rater restated the deterministic 'No salary listed' in its own words on 153 of 166 saved
# postings (2026-09-15) — '…unverified against CAD $210K+ base target', 'compensation unknown' —
# and the exact-match pass below cannot see a paraphrase. A bullet counts as the rater's salary
# bullet only when it LEADS with the absence of pay, or names pay as below target: an unanchored
# match swallowed 'Seniority not specified in title — leveling and comp should be confirmed'.
_SALARY_ABSENCE_LEAD_RE = re.compile(
    r'^\s*(?:no\s+(?:base\s+|specific\s+)?(?:salary|compensation|comp|pay)\b'
    r'|(?:salary|compensation|comp|pay)(?:\s+\w+){0,2}\s+(?:not|un\w+)\b)',
    re.IGNORECASE,
)
# 'base' and 'remuneration' joined the vocabulary on 2026-09-22: the rater's bullet for job
# 4470298356 was 'Base range floor ($208.6K) sits just below the $210K target', which names no pay
# word at all and so was not recognised as a salary bullet — it reached the user unfolded, leading
# with the floor. `\bbase\b` does not match 'based in Toronto' or 'database'.
_PAY_WORD_RE = re.compile(
    r'\b(?:salary|salaries|compensation|comp|pay|base|remuneration)\b', re.IGNORECASE)
_BELOW_TARGET_RE = re.compile(r'\b(?:below|short|under|lower)\b', re.IGNORECASE)
# Words that make a salary bullet an estimate worth keeping ('Poland-market pay likely well below
# CAD $210K target') rather than a tautology ('CAD $210K+ target unverified'). Measured on the saved
# corpus: 104 tautologies dropped, 49 estimates kept. Deliberately broad — a miss keeps a harmless
# duplicate, a wrong drop loses the rater's one piece of salary judgement.
_SALARY_JUDGEMENT_RE = re.compile(
    r'\b(?:below|short|under|lower|likely|market|bands?|equity|startup|consult\w*|contract\w*|b2b|'
    r'hourly|day rate|waive|offset|capped?)\b',
    re.IGNORECASE,
)


def _is_salary_bullet(warning: str) -> bool:
    return bool(
        _SALARY_ABSENCE_LEAD_RE.search(warning)
        or (_PAY_WORD_RE.search(warning) and _BELOW_TARGET_RE.search(warning))
    )


def _drop_trailing_salary_absence(warning: str) -> str:
    """Remove '; no pay figure to confirm the target' tails from an otherwise unrelated bullet.

    'Senior (not Principal/Staff) title; no pay figure to confirm the CAD $210K+ base target' got
    past the lead-anchored match and duplicated 'No salary listed' (2026-09-17). Only ';' splits:
    commas and dashes run through single-thought bullets, and a wrong drop loses information.
    A tail carrying an estimate stays.
    """
    head, *tails = warning.split(';')
    kept = [t for t in tails if not (_SALARY_ABSENCE_LEAD_RE.search(t) and not _SALARY_JUDGEMENT_RE.search(t))]
    return ';'.join([head, *kept]).strip() if len(kept) < len(tails) else warning


# Marks the rater's pay judgement where it is folded into a code-decided salary line, so it is
# never mistaken for the posting's figure or for the separate `model estimate` on the 💰 line. The
# two used to sit unlabelled side by side and contradict each other (job 4482482676, 2026-10-26).
RATER_SALARY_GUESS_LABEL = "rater's guess"
# A leading absence clause cut off a folded guess, up to its separator or 'and': 'No salary
# stated; EU bands often below target' -> 'EU bands often below target'. The code line already
# says it.
_LEADING_SALARY_ABSENCE_CLAUSE_RE = re.compile(
    _SALARY_ABSENCE_LEAD_RE.pattern + r'[^;:,—–]*?(?:[;:,—–]|\s+and\b)\s*', re.IGNORECASE)


def _rater_guess(bullet: str) -> str:
    """The rater's salary bullet without a leading 'no salary listed' clause, when anything is left."""
    rest = _LEADING_SALARY_ABSENCE_CLAUSE_RE.sub('', bullet, count=1).strip()
    return rest or bullet


def merge_salary_warning(
    deterministic: list[str], llm_warnings: list[str], salary_on_target: bool = False,
    estimate_on_target: bool = False,
) -> tuple[list[str], list[str]]:
    """Fold the rater's salary bullets into the one salary line code emitted.

    A no-op unless code emitted such a line — which, for a COMPLETE range, it does not: a genuine
    below-target bullet about a full range is the judgement the rater is asked for, and it passes
    through untouched. Otherwise every rater salary bullet is removed and the first that carries an
    estimate is appended to the code line in place, so the structure is stated in code first and
    the rater's judgement second. That ordering is the point: for job 4470298356 the rater's own
    bullet led with the floor ('Base range floor ($208.6K) sits just below…') and nothing
    contradicted it (2026-09-22). A salary-absence clause trailing an unrelated bullet after ';'
    is trimmed off it.

    `salary_on_target` is code's own verdict that the range reaches the target (see
    salary_meets_target). Then every rater salary bullet is dropped: the pay question is settled,
    and what the rater writes about it is a midpoint or lower-half complaint the user rejected.

    `estimate_on_target` is the same verdict on the model estimate shown for a posting with no
    figure (see estimate_meets_target). It drops the rater's guess too, leaving the plain code
    line: two model guesses on pay that disagree help nobody, and the estimate is the one the
    user sees as a figure (2026-10-26). It can only REMOVE a rater bullet, never add one.
    Otherwise the folded guess is labelled RATER_SALARY_GUESS_LABEL.
    """
    if salary_on_target or estimate_on_target:
        llm_warnings = [_drop_trailing_salary_absence(str(w)) for w in llm_warnings]
        return deterministic, [w for w in llm_warnings if not _is_salary_bullet(str(w))]
    code_line = next((w for w in deterministic if is_code_emitted_salary_warning(w)), '')
    if not code_line:
        return deterministic, llm_warnings
    llm_warnings = [_drop_trailing_salary_absence(str(w)) for w in llm_warnings]
    salary_bullets = [w for w in llm_warnings if _is_salary_bullet(str(w))]
    others = [w for w in llm_warnings if not _is_salary_bullet(str(w))]
    estimate = next((str(w).strip() for w in salary_bullets if _SALARY_JUDGEMENT_RE.search(str(w))), '')
    if not estimate:
        return deterministic, others
    # Appended after the code-decided fact, labelled, with any restated absence cut off its front.
    merged_line = f'{code_line} — {RATER_SALARY_GUESS_LABEL}: {_rater_guess(estimate)}'
    return [merged_line if w == code_line else w for w in deterministic], others


def merge_warnings(
    deterministic: list[str], llm_warnings: list[str], salary_on_target: bool = False,
    estimate_on_target: bool = False,
) -> list[str]:
    """Deterministic warnings first, then the rater's, dropping case-insensitive duplicates.

    The rater's salary bullets are folded into the deterministic salary line first (see
    merge_salary_warning), since a paraphrase never matches exactly.
    """
    deterministic, llm_warnings = merge_salary_warning(
        deterministic, llm_warnings, salary_on_target, estimate_on_target)
    return _unique_bullets([*deterministic, *llm_warnings])


def _bullet_block(heading: str, items: list[str]) -> str:
    """A heading plus '• ' bullets, or '' when there is nothing to show."""
    if not items:
        return ''
    bullets = '\n'.join(f'• {item}' for item in items)
    return f'{heading}\n{bullets}'


# What each reading adds after the figure on the 💰 line. A complete range needs no gloss; a
# partial one needs the user to see WHY it is partial without reading the warnings block.
_SALARY_LINE_SUFFIX_BY_KIND = {
    'floor_only': ' (lower bound only)',
    'ceiling_only': ' (upper bound only)',
    'single': ' (single figure, no range)',
    'unclassified': ' (could not be read as a pay range)',
}
# Said after the figure when the posting did not name the currency (Classify Salary, 2026-12-04).
_SALARY_CURRENCY_NOTE_BY_SOURCE = {
    CURRENCY_SOURCE_LOCATION: '{currency} from the posting location',
    CURRENCY_SOURCE_LLM: '{currency} as read by the model',
}


def salary_currency_note(facts: dict) -> str:
    '''"CAD from the posting location", or '' when the posting named its currency.'''
    template = _SALARY_CURRENCY_NOTE_BY_SOURCE.get(facts.get('currency_source') or '')
    return template.format(currency=facts['currency']) if template and facts.get('currency') else ''


_THOUSAND = 1000


def _format_amount(amount: float, thousands: bool) -> str:
    """'148,000', or '148k' with `thousands` -- only for an amount of a thousand or more that a
    thousand divides to at most one decimal, so '87.5k' but never a rounded '87.6k' for 87,550."""
    if thousands and amount >= _THOUSAND and float(amount * 10 / _THOUSAND).is_integer():
        in_thousands = amount / _THOUSAND
        return f'{int(in_thousands):,}k' if in_thousands.is_integer() else f'{in_thousands:,.1f}k'
    return f'{int(amount):,}' if float(amount).is_integer() else f'{amount:,}'


def format_amount_bounds(minimum: float | None, maximum: float | None, thousands: bool = False) -> str:
    """'148,000 - 176,000' ('148k - 176k' with `thousands`), or the one amount when only one bound
    exists or both are equal."""
    amounts = [
        _format_amount(amount, thousands)
        for amount in dict.fromkeys(a for a in (minimum, maximum) if a is not None)
    ]
    return ' - '.join(amounts)


def format_salary_conversion(conversion: dict | None, thousands: bool = False) -> str:
    """'(≈ CAD 148,000 - 176,000)' for a code-computed conversion, or '' when there is none."""
    if not conversion:
        return ''
    bounds = format_amount_bounds(conversion['minimum'], conversion['maximum'], thousands)
    return f"(≈ {conversion['currency']} {bounds})"


def format_salary_estimate(estimate: dict) -> str:
    """'PLN 250k - 320k per year (≈ CAD 88k - 113k)' — the model's estimate, in its own currency,
    with the code-computed conversion appended when one applies.

    In thousands (2026-10-26, the user's request): an estimate is a model's round guess, so its
    trailing zeros carry no information and only make the line harder to read. A figure the posting
    states is never shortened -- it is shown as extracted.
    """
    bounds = format_amount_bounds(estimate['minimum'], estimate['maximum'], thousands=True)
    text = f"{estimate['currency']} {bounds} per {estimate['period']}"
    if conversion := format_salary_conversion(estimate.get('conversion'), thousands=True):
        text = f'{text} {conversion}'
    return text


def format_salary_line(extract: dict) -> str:
    """The 💰 line of a job-match message: the salary text as extracted, never a paraphrase.

    The message used to carry no salary field at all, so the only figure reaching the user was
    whatever the rater wrote into a bullet — for job 4470298356 that was '$208K–$274K' in one
    bullet (rounded up from 273,770) and the floor alone in another, with nothing to check either
    against (2026-09-22).

    Two things may follow the posting's own text, and both say what they are (2026-10-08): a
    conversion code computed from a published rate, marked '≈', and — only when the posting states
    no figure — a pay range the estimator model proposed, marked 'model estimate'. Without either,
    a posting with no figure has no line: the ⚠️ bullet already says so.
    """
    facts = salary_facts_of(extract)
    if facts['kind'] == 'absent' or not facts['text']:
        if estimate := extract.get('salary_estimate'):
            return f'💰 Model estimate: {format_salary_estimate(estimate)}'
        return ''
    text = snippet(facts['text'], NOTIFICATION_SALARY_MAX_CHARS)
    if currency_note := salary_currency_note(facts):
        text = f'{text} ({currency_note})'
    if conversion := format_salary_conversion(extract.get('salary_conversion')):
        text = f'{text} {conversion}'
    return f"💰 {text}{_SALARY_LINE_SUFFIX_BY_KIND.get(facts['kind'], '')}"


def format_pay_lines(extract: dict) -> list[str]:
    """The Saved Job's record of what the 💰 line added to the posting's own figure.

    Carries what the message leaves out — the rate and its date, the estimating model and its
    stated basis — so either figure can be checked later. Kept out of `format_extract_text`: that
    text is what the rater reads, and neither figure may reach a rating.
    """
    lines = []
    if conversion := extract.get('salary_conversion'):
        lines.append(
            f"Salary conversion: {format_salary_conversion(conversion).strip('()')} "
            f"(1 {conversion['currency']} = {conversion['rate']} {conversion['from_currency']}, "
            f"rate of {conversion['rate_date'] or 'unknown date'})"
        )
    if estimate := extract.get('salary_estimate'):
        lines.append(
            f"Estimated salary: {format_salary_estimate(estimate)} — model estimate by "
            f"{estimate.get('model') or 'unknown model'}, not stated in the posting"
            + (f"; basis: {estimate['basis']}" if estimate.get('basis') else '')
        )
    return lines


async def resolve_pay_display(
    candidate: dict, extract: dict, page: JobPage | None, stage_stats: dict
) -> str:
    """Resolve what the 💰 line adds to the posting's figure, and write it onto the extract.

    `salary_conversion` is the stated salary in the user's conversion currency; `salary_estimate`
    is a model's pay range for a posting that states none, with its own conversion. Display only,
    and called AFTER rating for exactly that reason: neither can reach the rater, a cap, a gate or
    a warning. An unverified reading is not converted — its amounts did not check out against the
    page, and a second figure derived from them would lend them weight.

    Returns what was added, for the job's `Rating` line ('' when nothing was).
    """
    facts = salary_facts_of(extract)
    conversion = None
    if facts['source'] != 'unverified':
        conversion = fx.convert_bounds(facts['minimum'], facts['maximum'], facts['currency'],
                                       bounds_cover_the_text(facts))
    extract['salary_conversion'] = conversion
    estimate = None
    if SALARY_ESTIMATE_ENABLED and facts['kind'] == 'absent':
        estimate = await estimate_salary(
            candidate, extract, page.model_text if page is not None else '', stage_stats
        )
        if estimate:
            estimate['conversion'] = fx.convert_bounds(
                estimate['minimum'], estimate['maximum'], estimate['currency']
            )
    extract['salary_estimate'] = estimate
    return (
        (f"conversion {format_salary_conversion(conversion).strip('()')}" if conversion else '')
        + (f"estimate {format_salary_estimate(estimate)} by {estimate.get('model')}" if estimate else '')
    )


_ORDINAL_SUFFIX_BY_LAST_DIGIT = {1: 'st', 2: 'nd', 3: 'rd'}
# 11th, 12th, 13th: the teens take "th" whatever their last digit.
_ORDINAL_TEENS = range(11, 14)
_DECIMAL_BASE = 10
_CENTURY = 100


def _ordinal_suffix(day: int) -> str:
    if day % _CENTURY in _ORDINAL_TEENS:
        return 'th'
    return _ORDINAL_SUFFIX_BY_LAST_DIGIT.get(day % _DECIMAL_BASE, 'th')


def format_posted_line(candidate: dict, extract: dict) -> str:
    """The 🗓 line of a job-match message: the posting date, e.g. 'Posted Sep 28th'.

    Same source precedence as the stale-posting rule (extract, then candidate). A relative date
    ('3 days ago') is resolved to the calendar date; the year is shown only when it is not this
    one. A date that cannot be parsed is shown as extracted, and an absent one is reported as absent, never dropped.
    """
    raw = (extract.get('date_posted') or candidate.get('date_posted') or '').strip()
    if not raw:
        return '🗓 Posting date not shown'
    try:
        posted = parse_posting_date(raw)
    except ValueError as ex:
        logger.warning(
            f"{candidate.get('company')} — {candidate.get('title')} ({candidate_reference(candidate)}): "
            f'{type(ex).__name__}: {ex} — showing the posting date as extracted in the notification'
        )
        return f'🗓 Posted: {snippet(raw, NOTIFICATION_POSTED_MAX_CHARS)}'
    verb = 'Reposted' if 'reposted' in raw.casefold() else 'Posted'
    shown = f"{posted.strftime('%b')} {posted.day}{_ordinal_suffix(posted.day)}"
    if posted.year != date.today().year:
        shown = f'{shown} {posted.year}'
    return f'🗓 {verb} {shown}'


def format_job_notification(
    candidate: dict, extract: dict, rating: int, pros: list[str], warnings: list[str]
) -> str:
    '''The Telegram job-match message, as plain text with bullets and emoji (never Markdown):
    _send_pipeline_notification escapes it, adds the project prefix and bolds the first line.'''
    lines = [_notification_header(candidate, extract, rating)]
    if location := _location_text(extract):
        lines.append(f'📍 {location}')
    if salary_line := format_salary_line(extract):
        lines.append(salary_line)
    lines.append(format_posted_line(candidate, extract))
    sections = ['\n'.join(lines)]
    for block in (_bullet_block('✅ Good:', pros), _bullet_block('⚠️ Warnings:', warnings)):
        if block:
            sections.append(block)
    sections.append(candidate['url'])
    return '\n\n'.join(sections)


def _cited_items(items: object) -> list[tuple[str, str]]:
    '''(text, quote) for each pro or warning a rater returned; a bare string has no quote.'''
    pairs = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            pairs.append((str(item.get('text') or '').strip(), str(item.get('quote') or '').strip()))
        else:
            pairs.append((str(item).strip(), ''))
    return [(text, quote) for text, quote in pairs if text]


async def verified_rating_items(candidate: dict, kind: str, items: object, extract_text: str,
                                stage_stats: dict) -> list[str]:
    """The rater's pros or warnings that stand on words of the posting it was shown.

    Verify Source Reference for the rater. The rating itself is a judgment and stays; each pro and
    warning is a claim about the posting and reaches the user only when its quote is found in the
    rater's input. A dropped one is logged with its quote by evidence.verify_claims.
    """
    if items is not None and not isinstance(items, list):
        logger.warning(
            f"Rating: {candidate_reference(candidate)} {candidate.get('company')}: the rater's {kind} is a "
            f"{type(items).__name__}, not a list, so none of it is shown; as returned: {items!r}"
        )
    pairs = _cited_items(items)
    if not pairs:
        return []
    claims = [Claim(f'{kind}:{i}', text, quote) for i, (text, quote) in enumerate(pairs)]
    verdicts = await evidence.verify_claims(
        f'rating_{kind}', f"{candidate_reference(candidate)} {candidate.get('company')}", claims,
        extract_text, 'the extract text shown to the rater', stage_stats)
    return [text for i, (text, _quote) in enumerate(pairs) if verdicts[f'{kind}:{i}'].accepted]


async def triage_is_grounded(candidate: dict, triage_result: dict, extract_text: str, stage_stats: dict) -> bool:
    '''Whether a triage score that would reject the job stands on words of the posting.

    Checked only for a rejecting score, the one that gates anything: a low score whose reason cites
    nothing found in the posting is treated like a triage outage, and the job goes to the rater.
    '''
    claim = Claim('score', triage_result['score'], triage_result.get('quote') or '')
    verdicts = await evidence.verify_claims(
        'triage', f"{candidate_reference(candidate)} {candidate.get('company')}", [claim], extract_text,
        'the extract text shown to triage', stage_stats)
    return verdicts['score'].accepted
def _notification_header(candidate: dict, extract: dict, rating: int) -> str:
    # Who is actually hiring changes how you apply, and the rater reports it only by luck: on the
    # 2026-08-11 run it flagged CyberCoders and Jobgether but not Hire Feed or Genius Innovation
    # Lab. So code says it, here and only here: a ⚠️ bullet saying the same thing repeated this
    # header (2026-10-28).
    if not derive_agency_posting(extract):
        return f"⭐ {rating}/5 — {candidate['company']} — {candidate['title']}"
    end_client = derive_end_client(extract)
    hiring_for = f', hiring for {end_client}' if end_client else ''
    return f"⭐ {rating}/5 — {NOTIFICATION_RECRUITER_MARKER} {candidate['company']}{hiring_for} — {candidate['title']}"


def _location_text(extract: dict) -> str:
    '''The location with its workplace type, as the 📍 line shows it; '' when neither is known.'''
    location = extract.get('location', '').strip()
    workplace_type = derive_workplace_type(extract)
    if location and workplace_type and workplace_type not in location.lower():
        location = f'{location} — {workplace_type}'
    return location


@dataclass
class QueuedPosting:
    '''One posting at the notification threshold, held until the end of Stage 2.'''
    candidate: dict
    extract: dict
    rating: int
    pros: list[str]
    warnings: list[str]
    # The posting's Job Trace: the message is sent after its job has finished, so the send is
    # recorded into this trace directly rather than into whichever job is current.
    trace: job_trace.JobTrace | None = None


@dataclass
class NotificationGroup:
    '''The postings of one role, in the order they were rated, sent as ONE message.

    `prior` is the earlier run's notified posting they re-advertise (a Recruiter Notification
    Record), or None when the group's first posting is notified this run.
    '''
    postings: list[QueuedPosting]
    prior: dict | None = None


def _location_entry(posting: QueuedPosting, lead: QueuedPosting | None) -> str:
    '''One posting's bullet under 📍 Locations: where it is and its link.

    Against a `lead` (whose rating, salary and warnings head the message) only what differs is
    added, so a country-specific language warning or day rate is not lost. With no lead, as in a
    follow-up, each posting is shown in full.
    '''
    location = _location_text(posting.extract) or 'Location not shown'
    rating = f' ({posting.rating}/5)' if lead is None or posting.rating != lead.rating else ''
    lines = [f"• {location}{rating} — {posting.candidate['url']}"]
    if lead is None or posting is not lead:
        own_salary = str(posting.extract.get('salary') or '').strip()
        if lead is None or own_salary != str(lead.extract.get('salary') or '').strip():
            # A posting with no figure says so: under a lead's 💰 line, silence would read as the same pay.
            lines.append(f'   {format_salary_line(posting.extract) or "💰 No salary in this posting"}')
        lines += [f'   ⚠️ {w}' for w in posting.warnings if lead is None or w not in lead.warnings]
    return '\n'.join(lines)


def format_grouped_notification(group: NotificationGroup) -> str:
    '''The Telegram message for one role: one posting renders as format_job_notification; several
    (the same role in several places, judged by Combine Repost Notifications) as one message listing them all.

    The lead is the highest-rated posting, the first rated on a tie. A group with a `prior` is a
    follow-up to a message sent in an earlier run, which cannot be edited.
    '''
    postings = group.postings
    if group.prior is not None:
        first = postings[0]
        prior = group.prior
        context = ', '.join(str(prior.get(k) or '').strip() for k in ('location', 'salary') if prior.get(k))
        header = '\n'.join([
            f"➕ Also posted — {first.candidate['company']} — {first.candidate['title']}",
            f"Same role as job {prior.get('job_id', '')}, notified {prior.get('notified', '')}"
            + (f' ({context})' if context else ''),
        ])
        entries = '\n'.join(_location_entry(p, None) for p in postings)
        return f'{header}\n\n📍 Locations ({len(postings)}):\n{entries}'
    lead = max(postings, key=lambda p: p.rating)
    if len(postings) == 1:
        return format_job_notification(lead.candidate, lead.extract, lead.rating, lead.pros, lead.warnings)
    lines = [_notification_header(lead.candidate, lead.extract, lead.rating)]
    if salary_line := format_salary_line(lead.extract):
        lines.append(salary_line)
    lines.append(format_posted_line(lead.candidate, lead.extract))
    sections = ['\n'.join(lines)]
    for block in (_bullet_block('✅ Good:', lead.pros), _bullet_block('⚠️ Warnings:', lead.warnings)):
        if block:
            sections.append(block)
    entries = '\n'.join(_location_entry(p, lead) for p in postings)
    sections.append(f'📍 Locations ({len(postings)}):\n{entries}')
    return '\n\n'.join(sections)


def record_rating_inputs(candidate: dict, evaluator_prompt: str, extract_text: str) -> None:
    '''Job Trace step `rating_inputs`: where each input of the coming rating call is saved, and the rater's settings.

    A failure to save costs the links, not the job, so it is logged and recorded instead of raised.
    '''
    posting_path = tools_module.rater_posting_path(candidate)
    try:
        saved = rating_inputs.save_run_inputs(evaluator_prompt, RATING_INPUTS_DIR, REFERENCE_SUMMARY_CACHE_PATH)
        posting_path.parent.mkdir(parents=True, exist_ok=True)
        posting_path.write_text(extract_text, encoding='utf-8')
    except Exception as ex:
        logger.warning(f'Rating inputs for {candidate_reference(candidate)} not all saved ({RATING_INPUTS_DIR}, '
                       f'{posting_path}): {type(ex).__name__}: {ex}')
        saved = {'error': f'{type(ex).__name__}: {ex}'}
    job_trace.record(
        'rating_inputs', **saved,
        job_posting={'path': str(posting_path), 'chars': len(extract_text),
                     'cut_from': str(tools_module.raw_posting_path(candidate))},
        user_message_chars=len(rating_user_message(extract_text)),
        rater={'models': list(dict.fromkeys(
                   (model_for('rating'),
                    *MODEL_NAME_RATING_FALLBACKS))),
               'temperature': RATING_TEMPERATURE, 'output_fields': RATING_OUTPUT_SCHEMA['required']},
    )


def rating_user_message(extract_text: str) -> str:
    '''The rater's user message: the posting between markers, like triage's, so the Job Audit can
    name it as the JOB POSTING section (2026-10-29: unmarked, it showed as one anonymous message).'''
    return f'Evaluate this job posting:\n\n--- JOB POSTING ---\n{extract_text}\n--- END JOB POSTING ---'


async def _rate_with_anthropic(evaluator_prompt: str, extract_text: str, stage_stats: dict,
                               model: str = ANTHROPIC_MODEL_NAME_MEDIUM) -> dict:
    options = ClaudeAgentOptions(
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        model=model,
        effort='low',
        tools=[],
        system_prompt=evaluator_prompt,
        permission_mode='bypassPermissions',
        output_format={'type': 'json_schema', 'schema': RATING_OUTPUT_SCHEMA},
        cwd=str(PROJECT_DIR),
    )
    structured: dict | None = None
    async with aclosing(sdk_query(prompt=rating_user_message(extract_text), options=options)) as stream:
        async for msg in stream:
            if isinstance(msg, ResultMessage):
                cost_delta = accumulate_stage_stats(stage_stats, msg)
                print_result_stats(msg, cost_delta)
                if msg.structured_output:
                    structured = msg.structured_output
    job_trace.record('llm_call', transport='claude_agent_sdk', call_site='_rate_with_anthropic', model=model,
                     system=evaluator_prompt, prompt=rating_user_message(extract_text),
                     structured_output=structured)
    if structured is None:
        raise RuntimeError('Anthropic rating call returned no structured output')
    return structured


async def _rate_with(model: str, evaluator_prompt: str, extract_text: str, stage_stats: dict) -> dict:
    """One non-agentic rating call; the model's family prefix picks the route (route_for)."""
    route = route_for(model)
    if route == 'openrouter':
        try:
            result, cost_usd = await rate_with_openrouter(
                evaluator_prompt, rating_user_message(extract_text), model=model)
        except MalformedRatingReplyError as ex:
            stage_stats['cost'] += ex.cost_usd   # a reply with no usable rating is paid for all the same
            raise
        stage_stats['cost'] += cost_usd
        return result
    if route == 'ollama':
        return await rate_with_ollama(
            evaluator_prompt, rating_user_message(extract_text), model=model)
    return await _rate_with_anthropic(evaluator_prompt, extract_text, stage_stats, model=model)


async def rate_job(evaluator_prompt: str, extract_text: str, stage_stats: dict) -> dict:
    """Stage 2d: rate with RATING_MODEL_OVERRIDE or MODEL_NAME_RATING, then each of
    MODEL_NAME_RATING_FALLBACKS in order.

    A different model is asked rather than the same one again: on 2026-10-08 the rater's reply
    held a rating of 5 inside JSON it had left unclosed, the job errored, and it was never rated.
    The result's `rated_by` names the model that answered and, when that is not the primary,
    `primary_rater_error` holds the primary's failure for the run-health alert. The last model's
    failure propagates.
    """
    models = list(dict.fromkeys((primary_rating_model(), *MODEL_NAME_RATING_FALLBACKS)))
    primary_error = None
    for position, model in enumerate(models):
        try:
            result = await _rate_with(model, evaluator_prompt, extract_text, stage_stats)
        except Exception as ex:
            if position == len(models) - 1:
                raise
            if primary_error is None:
                primary_error = unwrap_exception(ex)
            logger.warning(
                f'Rating by {model} failed, asking {models[position + 1]} instead '
                # unwrap_exception already leads with the type name; prefixing it again printed
                # 'RuntimeError: RuntimeError: …' (2026-10-16).
                f'({position + 1} of {len(models)} rating models tried): {unwrap_exception(ex)}'
            )
            continue
        result['rated_by'] = model
        if primary_error is not None:
            result['primary_rater_error'] = primary_error
        return result
    raise AssertionError('unreachable: the last rating model returns or raises')


def primary_rating_model() -> str:
    '''The model rate_job asks first: the run's --rating-model override, else MODEL_NAME_RATING.'''
    return model_for('rating')


async def _save_job(candidate: dict, rating: int, summary: str, content: str) -> None:
    '''Save the job. A notification is queued separately and sent at the end of Stage 2.'''
    saved = await tools_module.do_save_job_posting(
        company=candidate['company'], description=summary, rating=rating,
        content=content, job_id=candidate['job_id'],
    )
    job_trace.record('saved', rating=rating, summary=summary, content=content, result=saved)


async def resolve_role_languages(candidate: dict, extract: dict, page: JobPage | None, stats: dict) -> None:
    '''Estimate Role Languages, in place, when the location gate depends on it or the place's languages
    would warn, and the posting states no working language. Sets `location_gate_needs_team_language`
    and, when asked, `role_languages_estimate`.'''
    extract['location_gate_needs_team_language'] = await location_gate_needs_team_language(extract)
    if page is None or str(extract.get('stated_working_language') or '').strip():
        return
    if not (extract['location_gate_needs_team_language'] or place_languages_are_foreign(extract)):
        return
    estimate = await estimate_role_languages(
        candidate, extract, page.model_text, page.header.location or page.listed_location, page.header.workplace,
        stats)
    extract['role_languages_estimate'] = asdict(estimate)


async def resolve_extract_fields(extract: dict, salary_stats: dict) -> tuple[str, dict]:
    """Resolve once, in place, what the rater's input and the sync checks read off an extract.

    Returns (the extractor's own residency_scope, the location's geography). Shared by the run and
    scripts/replay_markdown_ab.py, so a replayed rating reads the input a run would build.
    """
    # Resolve the likely spoken languages ONCE, here, and write it back — so
    # format_extract_text and build_deterministic_warnings (both sync) keep reading a plain
    # field. Cosmetic only: no gate reads it, by design. `broad_area` rides along from the
    # same cached answer, for the marginal-warning rule.
    extract['likely_spoken_languages'] = await derive_likely_spoken_languages(extract)
    extract['location_broad_area'] = bool(
        (await classify_location(extract.get('location', ''))).get('broad_area'))
    # Same treatment for residency_scope, and for the same reason: resolve once here so
    # the sync consumers (the gate, the warnings) read a plain field, and log raw->derived
    # so a fallback that silently overrides the extractor stays countable.
    raw_residency_scope = str(extract.get('residency_scope') or '')
    extract['residency_scope'] = derive_residency_scope(extract)
    # Every other name this place goes by, resolved ONCE (the classifier answer is already
    # cached from derive_likely_spoken_languages above, which now calls it unconditionally,
    # so this is always free) and written back, so the sync consumers below read a plain
    # field instead of each needing to be async.
    geography = await classify_location(extract.get('location', ''))
    extract['place_names'] = geography.get('place_names') or []
    # And the salary reading, same pattern: resolved once here (the rules answer almost
    # every string for free; only one they cannot read reaches a model, and then only
    # once ever, cached) so the sync consumers -- the warning, the notification line, the
    # extract text -- all read ONE reading instead of each deriving its own.
    extract['salary_facts'] = await resolve_salary(extract, salary_stats, geography.get('countries') or ())
    return raw_residency_scope, geography


def quoted_passages(quotes: object) -> str:
    '''Passages a value stands on, each in double quotes as written, joined by ` + `; '' for none.'''
    if isinstance(quotes, str):
        quotes = [quotes]
    return ' + '.join(f'"{quote}"' for quote in (quotes or []) if str(quote).strip())


def quote_then_value(quotes: object, *steps: str) -> str:
    '''`"<quote>" -> <step> -> <step>`: the document's words, then what code mapped them to (2026-12-16).'''
    return ' -> '.join(part for part in (quoted_passages(quotes), *steps) if part)


def format_spoken_languages(languages: object) -> str:
    '''`dutch 0.7, english 0.3` from {'dutch': 0.7, 'english': 0.3}.'''
    if not isinstance(languages, dict):
        return str(languages or '')
    return ', '.join(f'{name} {share:g}' for name, share in languages.items())


def format_extract_signal_lines(candidate: dict, extract: dict, raw_residency_scope: str, geography: dict,
                                geography_is_new: bool = False) -> list[str]:
    """The run log's lines for one job's extract (NFR Observability), each short where it can be.

    The signal line keeps the facts that are not places, `|`-separated, empty ones left out (on
    2026-10-08 the one-line form averaged 600 chars per job, most of it `''`). Each location field
    and the salary get a line of their own that quotes the posting's words, then shows what they
    mapped to (the user's rule, 2026-12-16): `"<quote>" -> <value>`. A location field with no value
    and no quote is left out, as is a salary the posting does not state.
    """
    reference = candidate_reference(candidate)
    quotes = extract.get('quotes') or {}
    gate_quotes = extract.get('gate_quotes') or {}
    facts = [str(extract.get('date_posted') or '')]
    if extract.get('closed'):
        facts.append('closed')
    facts.append(str(extract.get('posting_language') or ''))
    facts.append(format_spoken_languages(extract.get('likely_spoken_languages')))
    if extract.get('language_requirement'):
        facts.append(f"requires {extract['language_requirement']}")
    if extract.get('stated_working_language'):
        facts.append(f"works in {extract['stated_working_language']}")
    if extract.get('education_requirement'):
        facts.append(f"education {extract['education_requirement']}")
    if derive_agency_posting(extract):
        facts.append('agency')
    if extract.get('end_client'):
        facts.append(f"end client {extract['end_client']}")
    lines = [f"Extract signal: {reference}: {' | '.join(f for f in facts if f) or '(every field empty)'}"]

    location_text = str(extract.get('location') or '')
    if location_text or quotes.get('location'):
        places = ', '.join([*(geography.get('countries') or []), *(geography.get('regions') or [])]) or '?'
        if geography_is_new:
            places += ' (newly classified)'
        line = f'Location: {reference}: ' + quote_then_value(quotes.get('location'), f'"{location_text}"', places)
        if extract.get('listed_location_mismatch'):
            line += f"; listed as \"{extract.get('listed_location')}\" (country mismatch)"
        lines.append(line)
    relocation = str(extract.get('relocation') or '')
    relocation_quotes = gate_quotes.get('relocation') or quotes.get('relocation')
    if relocation or relocation_quotes:
        lines.append(f'Relocation: {reference}: ' + quote_then_value(relocation_quotes, relocation or '(none)'))
    derived_residency_scope = str(extract.get('residency_scope') or '')
    residency_quotes = gate_quotes.get('residency_scope') or quotes.get('residency_scope')
    if derived_residency_scope or raw_residency_scope or residency_quotes:
        steps = [raw_residency_scope or '(none)']
        if derived_residency_scope != raw_residency_scope:
            steps.append(derived_residency_scope or '(none)')
        lines.append(f'Residency scope: {reference}: ' + quote_then_value(residency_quotes, *steps))

    # With no quote it came from the badge or the location, which the line above shows.
    if quoted_passages(workplace_quotes(extract)):
        lines.append(f'Workplace: {reference}: '
                     + quote_then_value(workplace_quotes(extract), derive_workplace_type(extract) or '(none)'))

    salary_facts = extract['salary_facts']
    if extract.get('salary') or salary_facts['kind'] != SALARY_KIND_ABSENT:
        sources = [str(salary_facts['source'])]
        if salary_facts.get('currency_source') == CURRENCY_SOURCE_CONVERTED:
            sources.append(f"converted from {', '.join(range_currencies(salary_facts))}")
        elif salary_facts.get('currency_source'):
            sources.append(f"currency {salary_facts['currency_source']}")
        if len(salary_facts.get('ranges') or []) > 1:
            sources.append(f"{len(salary_facts['ranges'])} ranges")
        mapped = (f"{salary_facts['kind']} {salary_facts['currency'] or '?'}/{salary_facts['period'] or '?'} "
                  f"({', '.join(sources)})")
        lines.append(f'Salary: {reference}: ' + quote_then_value(extract.get('salary'), mapped))
    return lines


# The rejections location_rejection_evidence() explains.
LOCATION_REJECTION_CATEGORIES = frozenset({'hard_ruled_location', 'hard_ruled_relocation'})


def _hard_rule_category(reason: str) -> str:
    '''Bucket a hard-rule reason string for the funnel summary.'''
    if 'blacklisted' in reason:
        return 'hard_ruled_blacklisted'
    if 'closed' in reason:
        return 'hard_ruled_closed'
    if 'older than' in reason:
        return 'hard_ruled_stale'
    if 'sponsorship' in reason:
        return 'hard_ruled_us_auth'
    # Before the location branch: the relocation reason contains the word "location" too, and
    # this dispatcher is ordered substring matching — it must not depend on that accident.
    if 'relocation required' in reason:
        return 'hard_ruled_relocation'
    if 'excluded region' in reason:
        return 'hard_ruled_location'
    if 'language' in reason:
        return 'hard_ruled_language'
    if 'degree' in reason:
        return 'hard_ruled_education'
    return 'hard_ruled_other'


class NotificationQueue:
    '''Stage 2's job-match messages, held until the stage ends so one role posted in several
    places (judged by Combine Repost Notifications) reaches the user as ONE message listing every location.

    Telegram messages cannot be edited once sent, so a posting matching a role notified in an
    earlier run is grouped, with the others matching that same posting, into one follow-up.
    '''

    def __init__(self) -> None:
        # Keyed by the job id of the posting the group re-advertises: its own first posting for a
        # group of this run, the earlier run's notified posting for a follow-up.
        self._this_run: dict[str, NotificationGroup] = {}
        self._followups: dict[str, NotificationGroup] = {}

    def has_group(self, job_id: str) -> bool:
        '''Whether `job_id` heads a message queued this run.'''
        return job_id in self._this_run

    def add(self, posting: QueuedPosting, repost: dict | None) -> None:
        '''Queue `posting`: on its own, into the message of the queued posting `repost` names, or
        into the follow-up to the earlier run's posting it names.'''
        prior_id = str((repost or {}).get('job_id') or '')
        if repost is None:
            self._this_run[str(posting.candidate['job_id'])] = NotificationGroup([posting])
        elif prior_id in self._this_run:
            self._this_run[prior_id].postings.append(posting)
        else:
            self._followups.setdefault(prior_id, NotificationGroup([], prior=repost)).postings.append(posting)

    async def flush(self) -> None:
        '''Send what earlier runs could not, then every queued message, this run's first, then the
        follow-ups. Never raises: each failed send is logged by _send_pipeline_notification, kept in
        the notification outbox for the next run, and the rest still go.'''
        await resend_notification_outbox()
        groups = [*self._this_run.values(), *self._followups.values()]
        self._this_run, self._followups = {}, {}
        if not groups:
            return
        failed = []
        for group in groups:
            job_ids = site_job_references((p.candidate.get('site'), p.candidate['job_id']) for p in group.postings)
            kind = 'follow-up' if group.prior is not None else 'notification'
            text = format_grouped_notification(group)
            sent = await _send_pipeline_notification(text)
            if sent:
                logger.info(f'Sent the {kind} for {job_ids}')
            else:
                failed.append(job_ids)
                add_to_notification_outbox(text, job_ids, kind)
            for posting in group.postings:
                if posting.trace is not None:
                    posting.trace.add('notification', {'text': text, 'sent': sent, 'message_kind': kind,
                                                       'job_ids': job_ids})
        logger.info(
            f'Stage 2 notifications: {len(groups) - len(failed)} of {len(groups)} message(s) sent'
            + (f"; FAILED for {'; '.join(failed)}" if failed else '')
        )


async def evaluate_all_candidates(
    candidates: list[dict], playwright_mcp: dict, evaluator_prompt: str,
    profile_block: str, stage_stats: dict, funnel: dict | None = None, audit: bool = False,
    triage_enabled: bool = True, browser: BrowserServer | None = None,
) -> None:
    '''Stage 2 (see _evaluate_candidates), then its queued notifications — sent even when the
    stage stops early or raises, so a match already rated is never lost.'''
    notifications = NotificationQueue()
    try:
        await _evaluate_candidates(
            candidates, playwright_mcp, evaluator_prompt, profile_block, stage_stats, funnel=funnel,
            audit=audit, triage_enabled=triage_enabled, browser=browser, notifications=notifications,
        )
    finally:
        await notifications.flush()


async def _evaluate_candidates(
    candidates: list[dict], playwright_mcp: dict, evaluator_prompt: str,
    profile_block: str, stage_stats: dict, funnel: dict | None = None, audit: bool = False,
    triage_enabled: bool = True, browser: BrowserServer | None = None,
    *, notifications: NotificationQueue,
) -> None:
    '''Stage 2: per candidate — Haiku extract, deterministic hard rules, local triage,
    then one configurable-model rating call. All sharing one browser.

    ``browser``, when given, is checked before each job and after each failure: a dead one is
    restarted (up to PLAYWRIGHT_MAX_RESTARTS_PER_RUN) and the job it failed on is retried. Past
    that budget Stage 2 stops, and every job not yet evaluated is released from processed_jobs/
    so the next run picks it up instead of deduping it away.

    When ``audit`` is set, gate-killed candidates (hard-ruled / triaged-out) are STILL
    sent through the strong rater so we can detect false negatives (gate dropped it but
    the strong model rates it >=3). Normal saving/notification behaviour is unchanged.
    ``funnel`` (if provided) accumulates per-stage drop counts for the run summary.

    ``triage_enabled`` is the run-level switch the local-model preflight turns off: a missing
    OLLAMA_MODEL_NAME_TRIAGE is reported ONCE and triage is skipped, rather than every job
    re-discovering the same misconfiguration and logging an identical warning (2026-08-25, 63 of
    them in one run).
    '''
    if funnel is None:
        funnel = {}

    def bump(key: str) -> None:
        funnel[key] = funnel.get(key, 0) + 1

    async def audit_gate(candidate: dict, extract_text: str, gate_label: str, gate_detail: str) -> None:
        '''In audit mode, re-rate a gate-killed job with the strong rater and flag false negatives.'''
        if not audit:
            return
        try:
            result = await rate_job(evaluator_prompt, extract_text, stage_stats['rating'])
            strong = result['rating']
            verdict = 'FALSE NEGATIVE' if strong >= AUDIT_FALSE_NEGATIVE_MIN_RATING else 'confirmed drop'
            if strong >= AUDIT_FALSE_NEGATIVE_MIN_RATING:
                bump('audit_false_negatives')
            logger.info(
                f"AUDIT [{gate_label}] {candidate['company']} — {candidate['title']}: "
                f"gate dropped ({gate_detail}) but strong rater says {strong}/5 → {verdict} — {result['reasoning']}"
            )
        except Exception as ex:
            logger.warning(f"AUDIT rating failed for {candidate['company']} — {candidate['title']}: {ex}")

    async def browser_usable(remaining: list[dict]) -> bool:
        '''True when the browser is alive (restarting it if allowed); False once Stage 2 must stop.'''
        if browser is None or not browser.is_dead():
            return True
        if browser.restarts < PLAYWRIGHT_MAX_RESTARTS_PER_RUN:
            try:
                await browser.restart()
                tools_module._ui_alerts.append({
                    'kind': 'browser_restarted', 'query': '(all)', 'region': '(all)',
                    'detail': f'{PLAYWRIGHT_MCP_PACKAGE} died during Stage 2 and was restarted '
                              f'({len(remaining)} job(s) still to evaluate)',
                })
                return True
            except Exception as ex:
                logger.error(f'Restarting {PLAYWRIGHT_MCP_PACKAGE} failed: {type(ex).__name__}: {ex}')
        release_unevaluated(remaining)
        return False

    def release_unevaluated(remaining: list[dict]) -> None:
        not_released = []
        for candidate in remaining:
            tools_module.record_job_outcome(
                candidate['site'], candidate['job_id'], 'browser_dead',
                summary='not evaluated: browser died; released for the next run',
            )
            try:
                tools_module.forget_processed_job(candidate['site'], candidate['job_id'])
            except FileNotFoundError as ex:
                not_released.append(f"{candidate['site']}/{candidate['job_id']} ({ex})")
        funnel['browser_dead'] = len(remaining)
        logger.error(
            f'Stage 2 stopped: {PLAYWRIGHT_MCP_PACKAGE} is dead after {browser.restarts} restart(s); '
            f'{len(remaining)} job(s) not evaluated and released for the next run'
            + (f'; {len(not_released)} could not be released: {"; ".join(not_released)}' if not_released else '')
        )
        tools_module._ui_alerts.append({
            'kind': 'browser_dead', 'query': '(all)', 'region': '(all)',
            'detail': f'{PLAYWRIGHT_MCP_PACKAGE} died and stayed down; {len(remaining)} job(s) not '
                      f'evaluated, released for the next run',
        })

    outage_retried: set[tuple[str, str]] = set()

    def release_after_outage(job: dict, outage_url: str, ex: BaseException) -> str:
        '''Hand a job the tool server's outage kept from being rated back to the next run.

        Not release_errored_job: the fault was the server's, so none of the job's
        EVAL_ERROR_MAX_RELEASES is used up. Returns what was done, for the log.'''
        bump('tool_server_down')
        try:
            tools_module.forget_processed_job(job['site'], job['job_id'])
            note = 'released for the next run (no release counted)'
        except FileNotFoundError as release_ex:
            note = f'NOT released: {release_ex}'
        tools_module.record_job_outcome(
            job['site'], job['job_id'], 'tool_server_down',
            summary=f'not rated: {outage_url} unreachable; {note} — {snippet(str(ex))}',
        )
        return note

    stage_stats.setdefault('evidence', new_stage_stats())
    trace_token = None
    logger.info(f'Stage 2: evaluating {len(candidates)} candidate(s)')
    stage_started = time.monotonic()
    cost_before = sum(s['cost'] for s in stage_stats.values())
    index = 0
    while index < len(candidates):
        if browser is not None and not browser.is_dead():
            try:
                await browser.recycle_if_old(f'before Stage 2 job {index + 1} of {len(candidates)}')
            except Exception as ex:
                # The old server is already stopped, so browser_usable sees it dead and restarts it.
                logger.error(f'Recycling {PLAYWRIGHT_MCP_PACKAGE} before Stage 2 job {index + 1} failed: '
                             f'{type(ex).__name__}: {ex}')
        if not await browser_usable(candidates[index:]):
            break
        candidate = candidates[index]
        index += 1
        logger.debug(f"Evaluating: {candidate['company']} — {candidate['title']}")
        if trace_token is not None:
            job_trace.finish(trace_token)
        _trace, trace_token = job_trace.start(
            tools_module.job_trace_path(candidate), candidate['site'], candidate['job_id'])
        job_trace.record('origin', candidate=candidate,
                         listing=tools_module._listing_records.get((candidate['site'], candidate['job_id'])),
                         position=f'{index} of {len(candidates)}')
        try:
            # Read once, in code; both extractors below work from the same text, and every field
            # they return is checked against it (verify_extract). The Anthropic agentic extractor,
            # which browsed for itself and kept no text to check against, was removed 2026-10-19.
            page = await read_page_for_extract(candidate, playwright_mcp['url'], stage_stats['extraction'], browser)
            extract = None
            if page is not None and route_for(model_for('extractor')) != 'anthropic':
                extract = await extract_job_page_openrouter(
                    candidate, page.model_text, stage_stats['extraction'], PAGE_EXTRACTOR_INSTRUCTIONS)
                if extract is not None:
                    attach_page(candidate, extract, page)
            # The OpenRouter conversation already sent back any quote regex could not find.
            resubmitted = extract is not None and EXTRACT_RESUBMIT_UNGROUNDED
            if extract is None:
                extract = await extract_job_page_direct(
                    candidate, playwright_mcp['url'], stage_stats['extraction'], page=page,
                    read_if_missing=False)
            if extract is not None:
                await verify_extract(candidate, extract, stage_stats['evidence'], use_llm=not resubmitted)
                job_trace.record('extract', fields={k: v for k, v in extract.items()
                                                    if k not in ('page_text', 'page_plain_text')})
                # The fields the gates read, asked one at a time: steadier than in the one extract call.
                if page is not None:
                    gate_answers = await ask_gate_fields(candidate, extract, page, stage_stats['extraction'])
                    correct_location_workplace(extract)
                    record_residency_fallback(candidate, extract, gate_answers.get('residency_scope'))
            if extract is None and browser is not None and await browser.confirm_dead():
                index -= 1   # the browser, not the page, failed: retry this job after the restart
                continue
            if extract is None:
                bump('extract_failed')
                funnel.setdefault('extract_failed_jobs', []).append(
                    f"{candidate_reference(candidate)} {candidate['company']}")
                # Released like an eval_error (2026-11-13): left processed, a page Exa could not
                # read once was never read again, and 5 of 51 replayed jobs ended this way.
                try:
                    retry_note = tools_module.release_errored_job(candidate['site'], candidate['job_id'])
                except Exception as release_ex:
                    retry_note = (f'NOT retried: could not release it '
                                  f'({type(release_ex).__name__}: {release_ex})')
                if retry_note.startswith('released'):
                    bump('extract_failed_released')
                tools_module.record_job_outcome(
                    candidate['site'], candidate['job_id'], 'extract_failed',
                    summary=f'page extraction failed; {retry_note}'
                )
                logger.warning(f"Extract failed (both paths): {candidate_reference(candidate)} "
                               f"{candidate['company']} — {candidate['title']}; {retry_note}")
                continue
            bump('extract_ok')
            # Before anything reads `location`: it may be filled from the header card here.
            await resolve_listed_location(extract, page.listed_location if page is not None else '')
            # Read by code off the job page, not predicted: who posted it, and where their page is.
            if page is not None and page.company_slug:
                extract['posting_company_url'] = company_page_url(page.company_slug)
            raw_residency_scope, geography = await resolve_extract_fields(extract, stage_stats['salary'])
            await resolve_role_languages(candidate, extract, page, stage_stats['extraction'])
            extract_text = format_extract_text(candidate, extract)
            # salary.py's own classified line is DEBUG: the Salary line here already says what it decided.
            for line in format_extract_signal_lines(candidate, extract, raw_residency_scope, geography,
                                                    location.classified_by_model(extract.get('location', ''))):
                logger.info(line)
            logger.debug(f"Place names: {candidate_reference(candidate)}: {extract.get('place_names')}")
            job_trace.record(
                'classified', geography=geography, salary_facts=extract.get('salary_facts'),
                likely_spoken_languages=extract.get('likely_spoken_languages'),
                residency_scope={'extracted': raw_residency_scope, 'derived': extract['residency_scope']},
                workplace_type=derive_workplace_type(extract), education_requirement=derive_education_requirement(extract),
                is_agency=derive_agency_posting(extract), end_client=derive_end_client(extract),
                extract_text=extract_text)

            hard_rule_reason = await apply_hard_rules(candidate, extract)
            if hard_rule_reason:
                rejection_category = _hard_rule_category(hard_rule_reason)
                bump(rejection_category)
                rejection_evidence = (location_rejection_evidence(extract)
                                      if rejection_category in LOCATION_REJECTION_CATEGORIES else [])
                logger.info(f'Rating [{index}/{len(candidates)}]: {candidate_reference(candidate)}: '
                            f'{RATING_AUTO_REJECT}/5 by hard rule ({hard_rule_reason}) — saved, not notified')
                for evidence_line in rejection_evidence:
                    logger.info(f'Rejection evidence: {candidate_reference(candidate)}: {evidence_line}')
                await _save_job(
                    candidate, rating=RATING_AUTO_REJECT, summary=f'auto rejected {hard_rule_reason}',
                    # The evidence joins the header lines: scripts read the description after the next blank line.
                    content='\n'.join([f'# Auto-rated {RATING_AUTO_REJECT} — {hard_rule_reason}', '',
                                       *rejection_evidence, extract_text]),
                )
                tools_module.record_job_outcome(
                    candidate['site'], candidate['job_id'], 'hard_ruled', rating=RATING_AUTO_REJECT, summary=hard_rule_reason
                )
                await audit_gate(candidate, extract_text, 'hard_rule', hard_rule_reason)
                continue

            triage_result = None
            if TRIAGE_ENABLED and triage_enabled:
                triage_result = await triage_job_fit(extract_text, profile_block)
                if triage_rejects(triage_result) and not await triage_is_grounded(
                        candidate, triage_result, extract_text, stage_stats['evidence']):
                    triage_result = None   # an ungrounded score gates nothing: fail open, as on an outage
                if triage_rejects(triage_result):
                    bump('triaged_out')
                    logger.info(
                        f"Triaged out [{index}/{len(candidates)}]: {candidate['company']} — "
                        f"{candidate['title']}: score {triage_result['score']} ({triage_result['reason']})"
                    )
                    await _save_job(
                        candidate, rating=triage_result['score'],
                        summary=f"triaged out {triage_result['reason']}",
                        content=(
                            f"# Triaged out (local score {triage_result['score']}/5)\n\n"
                            f"Reason: {triage_result['reason']}\n\n{extract_text}"
                        ),
                    )
                    tools_module.record_job_outcome(
                        candidate['site'], candidate['job_id'], 'triaged_out',
                        rating=triage_result['score'], summary=triage_result['reason'],
                    )
                    await audit_gate(
                        candidate, extract_text, 'triage', f"local score {triage_result['score']}"
                    )
                    continue

            # Already applied? Search Organization, for the poster and for the end client an agency
            # names. It only WARNS (the user's rule, 2026-11-19): the job is rated and notified as
            # usual, with a line naming the applied organization and why. Until then a match here
            # auto-rejected the job, and Stage 1's model name match had hidden 23 jobs' companies
            # on wrong guesses. Here, just before the paid rating, so the About page is visited
            # and the search run for as few companies as possible.
            #
            # An agency's own name is never searched: applying once through a staffing firm says
            # nothing about the other companies it posts for (load_applied_jobs keeps agency names
            # out of the applied list for the same reason).
            extract['already_applied_warnings'], search_counts = await already_applied_warnings(
                candidate, extract, extract_text, page, playwright_mcp['url'], stage_stats)
            for counter, count in search_counts.items():
                funnel[counter] = funnel.get(counter, 0) + count
            if extract['already_applied_warnings']:
                bump('already_applied_warned')

            record_rating_inputs(candidate, evaluator_prompt, extract_text)
            rating_started = time.monotonic()
            result = await rate_job(evaluator_prompt, extract_text, stage_stats['rating'])
            rating_seconds = time.monotonic() - rating_started
            rating, cap_reason = apply_rating_caps(extract, result['rating'])
            job_trace.record('rating', triage=triage_result, result=result, raw_rating=result['rating'],
                             capped_rating=rating, cap_reason=cap_reason, seconds=round(rating_seconds, 1))
            if cap_reason:
                bump('rating_capped')
                logger.info(
                    f"Rating capped: {candidate['company']} — {candidate['title']}: "
                    f"{result['rating']} → {rating} ({cap_reason})"
                )
            bump(f'rated_{rating}')
            primary_rater = primary_rating_model()
            rated_by = result.get('rated_by') or primary_rater
            if rated_by != primary_rater:
                bump('rating_fallback')
                funnel['rating_primary'] = primary_rater
                funnel.setdefault('rating_fallback_first', result.get('primary_rater_error') or '')
            pros = merge_pros(deterministic_pros(extract),
                              await verified_rating_items(candidate, 'pros', result.get('pros'), extract_text,
                                                          stage_stats['evidence']))
            deterministic = build_deterministic_warnings(candidate, extract)

            # A poster re-advertising ONE role under a new job id defeats (site, job_id) dedup,
            # which is how six notifications for one pharma programme arrived in nine days
            # (2026-09-10, an agency) and two for one Mimica role in one run (2026-10-23, the
            # employer itself, one posting per country). Checked only when a notification is about
            # to fire, and costs an LLM call only when the same poster already had one notified
            # inside the window. It changes the MESSAGE only: a posting of a role queued earlier in
            # this run joins that role's message, one of a role notified in an earlier run gets a
            # follow-up. The rating, the saved file and the audit entry are unchanged; it fails open.
            repost = None
            if should_notify_based_on_rating(rating):
                repost = await tools_module.recruiter_repost_of(
                    candidate, extract, stage_stats['recruiter_repost']
                )
            same_run_lead = repost and notifications.has_group(str(repost.get('job_id') or ''))
            if repost:
                bump('notification_combined' if same_run_lead else 'repost_followup')
                logger.info(
                    f"Repost: {candidate['company']} — {candidate['title']}: rated {rating}/5, "
                    + ('combined into the message for' if same_run_lead else 'follow-up to')
                    + f" {candidate_reference(repost)} notified {repost.get('notified')} "
                    f"({repost.get('reason') or 'no reason given'})"
                )

            # What the 💰 line adds to the posting's own figure. Only for a job at the
            # notification threshold (a repost included: its 💰 line is in the combined message or
            # the follow-up), and only now, after rating. A failure here costs the extra figure,
            # never the notification.
            pay_note = ''
            if should_notify_based_on_rating(rating):
                estimate_stats = stage_stats['salary_estimate']
                try:
                    pay_note = await resolve_pay_display(candidate, extract, page, estimate_stats)
                except Exception as ex:
                    logger.warning(
                        f"Pay display failed for {candidate['company']} — {candidate['title']} "
                        f"({candidate_reference(candidate)}), notifying without a conversion or estimate: "
                        f'{type(ex).__name__}: {ex}'
                    )
            # Merged only now, after the pay display: an estimate reaching the target drops the
            # rater's own pay guess. The estimate still ran after rating, so the rater never saw it.
            warnings = merge_warnings(
                deterministic,
                await verified_rating_items(candidate, 'warnings', result.get('warnings'), extract_text,
                                            stage_stats['evidence']),
                salary_on_target=salary_meets_target(extract) is True,
                estimate_on_target=estimate_meets_target(extract) is True,
            )
            # The repost line is for the saved file only: the message itself shows the grouping.
            saved_warnings = [repost_warning(repost, bool(same_run_lead)), *warnings] if repost else warnings
            pay_lines = format_pay_lines(extract)
            content = (
                f"# {extract['title']} at {extract['company']} — rating {rating}/5\n\n"
                + (f"⚠ rating capped from {result['rating']}: {cap_reason}\n\n" if cap_reason else '')
                + (_bullet_block('## Good', pros) + '\n\n' if pros else '')
                + (_bullet_block('## Warnings', saved_warnings) + '\n\n' if saved_warnings else '')
                + ('\n'.join(pay_lines) + '\n\n' if pay_lines else '')
                + f"Reasoning: {result['reasoning']}\n"
                + (f"Triage score (local): {triage_result['score']}\n" if triage_result else '')
                + f'\n{extract_text}'
            )
            tools_module.record_job_outcome(
                candidate['site'], candidate['job_id'],
                'recruiter_repost' if repost else 'rated',
                rating=rating, summary=result['reasoning'],
            )
            await _save_job(candidate, rating=rating, summary=result['summary'], content=content)
            if should_notify_based_on_rating(rating):
                notifications.add(QueuedPosting(candidate, extract, rating, pros, warnings,
                                                trace=job_trace.current()), repost)
            else:
                job_trace.record('notification', text=None, sent=None, why='below the notification rating')
            # The reasoning is in the saved job and audit §4. Triage's reason appears only when
            # the two scores are far enough apart to be worth reading.
            triage_note = ''
            if triage_result:
                triage_note = f", triage {triage_result['score']}"
                if abs(triage_result['score'] - result['rating']) >= TRIAGE_DISAGREEMENT_LOG_MIN:
                    # Cut, with the cut said: the whole reason is in the saved job file.
                    triage_note += f" ({snippet(triage_result['reason'], TRIAGE_REASON_LOG_MAX_CHARS)})"
            if not should_notify_based_on_rating(rating):
                notify_note = 'not notified (below the notification rating)'
            elif same_run_lead:
                notify_note = f'notification queued, combined with {candidate_reference(repost)}'
            elif repost:
                notify_note = f'notification queued as a follow-up to {candidate_reference(repost)}'
            else:
                notify_note = 'notification queued'
            logger.info(
                f'Rating [{index}/{len(candidates)}]: {candidate_reference(candidate)}: {rating}/5 via {rated_by}'
                + (f' (fallback: {primary_rater} failed)' if rated_by != primary_rater else '')
                + f'{triage_note}, {rating_seconds:.0f}s — saved, {notify_note}'
                + (f'; pay: {pay_note}' if pay_note else '')
            )
            # Only what is notified is recorded: a role first rated 3 never reached the user, so a
            # later repost of it that rates 4 must still notify. Recorded when queued, not when
            # sent, so a later posting of the role in this same run is compared against it.
            if should_notify_based_on_rating(rating) and not repost:
                tools_module.record_recruiter_notification(candidate, extract)
        except LinkedInBlockedError as ex:
            remaining = candidates[index - 1:]
            not_released = []
            for unevaluated in remaining:
                tools_module.record_job_outcome(
                    unevaluated['site'], unevaluated['job_id'], 'blocked',
                    summary='not evaluated: LinkedIn showed a challenge page; released for the next run',
                )
                try:
                    tools_module.forget_processed_job(unevaluated['site'], unevaluated['job_id'])
                except FileNotFoundError as release_ex:
                    not_released.append(f"{unevaluated['site']}/{unevaluated['job_id']} ({release_ex})")
            funnel['blocked'] = len(remaining)
            tools_module._ui_alerts.append({
                'kind': 'blocked', 'query': '(Stage 2)', 'region': candidate['company'], 'detail': str(ex),
            })
            logger.error(f'Stage 2 stopped, not retried: {ex}; {len(remaining)} job(s) not evaluated and '
                         f'released for the next run'
                         + (f'; {len(not_released)} could not be released: {"; ".join(not_released)}'
                            if not_released else ''))
            break
        except Exception as ex:
            if browser is not None and browser.is_dead():
                logger.warning(f"Stage 2: browser died while evaluating {candidate['company']} — "
                               f"{candidate['title']} ({type(ex).__name__}: {ex}); not counted as an eval_error")
                index -= 1   # retried after the restart, or released if the browser stays down
                continue
            if outage_url := tool_server.outage_url(ex):
                # The tool server is down, which says nothing about this job: wait for it, then
                # rate the job again. Not an eval_error, so no release is used up (2026-11-02).
                job_key = (candidate['site'], candidate['job_id'])
                why = f"Stage 2 {candidate_reference(candidate)} ({candidate['company']})"
                if job_key not in outage_retried and await tool_server.wait_until_up(outage_url, why):
                    outage_retried.add(job_key)
                    index -= 1
                    continue
                if job_key in outage_retried:
                    # The server went down again on the retry. Hand this job back and go on; the
                    # next job waits for the server in its turn.
                    note = release_after_outage(candidate, outage_url, ex)
                    logger.error(f"Stage 2: {candidate['company']} — {candidate['title']} ("
                                 f"{candidate_reference(candidate)}) failed again on {outage_url} after the "
                                 f'server came back; {note}: {type(ex).__name__}: {ex}')
                    continue
                # Down for longer than the wait: every remaining job needs the server too.
                remaining = candidates[index - 1:]
                notes = [release_after_outage(unrated, outage_url, ex) for unrated in remaining]
                not_released = [n for n in notes if not n.startswith('released')]
                tools_module._ui_alerts.append({
                    'kind': 'tool_server_down', 'query': '(Stage 2)', 'region': outage_url,
                    'detail': f'{outage_url} stayed down past {TOOL_SERVER_WAIT_MAX_SECONDS}s; '
                              f'{len(remaining)} job(s) not rated, released for the next run',
                })
                logger.error(f'Stage 2 stopped: {outage_url} stayed down past '
                             f'{TOOL_SERVER_WAIT_MAX_SECONDS}s; {len(remaining)} job(s) not rated and '
                             f'released for the next run'
                             + (f'; {len(not_released)} could not be released: {"; ".join(not_released)}'
                                if not_released else '')
                             + f'. Last error: {type(ex).__name__}: {ex}')
                break
            bump('eval_error')
            funnel.setdefault('eval_error_first', f'{type(ex).__name__}: {ex}')
            # The job is in processed_jobs/ since Stage 1b, so left alone the next run returns
            # already_processed and it is never rated: release it, a bounded number of times.
            try:
                retry_note = tools_module.release_errored_job(candidate['site'], candidate['job_id'])
            except Exception as release_ex:
                retry_note = f'NOT retried: could not release it ({type(release_ex).__name__}: {release_ex})'
            if retry_note.startswith('released'):
                bump('eval_error_released')
            tools_module.record_job_outcome(
                candidate['site'], candidate['job_id'], 'eval_error', summary=f'{retry_note} — {snippet(ex)}'
            )
            console.print(f"[red]Stage 2 error evaluating {candidate['company']} — {candidate['title']}: {ex}[/red]")
            logger.error(
                f"Stage 2 error evaluating {candidate['company']} — {candidate['title']} "
                f"({candidate_reference(candidate)}); not rated, saved or notified this run; {retry_note}: "
                f'{type(ex).__name__}: {ex}'
            )

    if trace_token is not None:
        job_trace.finish(trace_token)
    logger.info(
        f'Stage 2 complete: {index} of {len(candidates)} job(s) in '
        f'{(time.monotonic() - stage_started) / SECONDS_PER_MINUTE:.1f} min, '
        f"${sum(s['cost'] for s in stage_stats.values()) - cost_before:.4f}"
    )


# Verify Source Reference: exempt — the audit reads only the rating and reasoning, both judgments.
async def _rate_with_opus(evaluator_prompt: str, extract_text: str, stage_stats: dict) -> dict:
    '''One non-agentic Opus rating call — the reference standard for audits only.'''
    options = ClaudeAgentOptions(
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        tools=[],
        system_prompt=evaluator_prompt,
        permission_mode='bypassPermissions',
        model=ANTHROPIC_MODEL_NAME_HIGH,
        output_format={
            'type': 'json_schema',
            'schema': {
                'type': 'object',
                'properties': {
                    'rating': {'type': 'integer', 'description': 'Fit rating 1-5'},
                    'company': {'type': 'string'},
                    'title': {'type': 'string'},
                    'reasoning': {'type': 'string', 'description': '2-3 sentences on the fit'},
                    'summary': {'type': 'string'},
                    # Optional here: the audit path reads only rating/reasoning, but the shared
                    # evaluator prompt asks for these, so the schema must allow them.
                    'pros': {'type': 'array', 'items': {'type': 'string'}},
                    'warnings': {'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['rating', 'company', 'title', 'reasoning', 'summary'],
            },
        },
        cwd=str(PROJECT_DIR),
    )
    async with aclosing(sdk_query(prompt=rating_user_message(extract_text), options=options)) as stream:
        async for msg in stream:
            if isinstance(msg, ResultMessage):
                accumulate_stage_stats(stage_stats, msg)
                if msg.structured_output:
                    return msg.structured_output
    raise RuntimeError('Opus audit rating returned no structured output')


async def audit_unsurfaced_with_opus(
    playwright_mcp: dict, evaluator_prompt: str, stage_stats: dict, sample_size: int,
) -> list[dict]:
    '''Sample jobs the pipeline never surfaced and re-rate them with Opus.

    Three pools (filtered at Stage 1, seen but never queued, mid-rated per is_mid_rated). A high Opus
    rating on any of them is a FALSE NEGATIVE: a job the funnel should have delivered.
    Diagnostic only — nothing is saved or notified.
    '''
    pools = tools_module.unsurfaced_pools()
    findings: list[dict] = []

    for pool_name, records in pools.items():
        sample = records[:sample_size]
        if not sample:
            logger.info(f'Opus audit: pool {pool_name!r} is empty, nothing to sample')
            continue
        logger.info(f'Opus audit: sampling {len(sample)} of {len(records)} job(s) from pool {pool_name!r}')
        for record in sample:
            candidate = {
                'site': record['site'], 'job_id': record['job_id'], 'url': record['url'],
                'title': record['title'], 'company': record['company'],
                'date_posted': record.get('date_posted') or '', 'snippet': record.get('snippet', ''),
            }
            try:
                extract = await extract_job_page_direct(candidate, playwright_mcp['url'], stage_stats['extraction'])
                if extract is None:
                    logger.warning(f'Opus audit: extract failed for {record["company"]} — {record["title"]}')
                    continue
                await verify_extract(candidate, extract, stage_stats.setdefault('evidence', new_stage_stats()))
                result = await _rate_with_opus(evaluator_prompt, format_extract_text(candidate, extract), stage_stats['rating'])
            except Exception as ex:
                logger.warning(f'Opus audit failed for {record["company"]} — {record["title"]}: {ex}')
                continue

            verdict = 'FALSE NEGATIVE' if should_notify_based_on_rating(result['rating']) else 'confirmed drop'
            findings.append({
                'pool': pool_name, 'company': record['company'], 'title': record['title'],
                'url': record['url'], 'opus_rating': result['rating'],
                'verdict': verdict, 'reasoning': result['reasoning'],
            })
            logger.info(
                f'Opus audit [{pool_name}] {record["company"]} — {record["title"]}: '
                f'Opus rates {result["rating"]}/5 → {verdict} — {result["reasoning"]}'
            )

    false_negatives = sum(1 for f in findings if f['verdict'] == 'FALSE NEGATIVE')
    logger.info(f'Opus audit summary: {len(findings)} job(s) re-rated, {false_negatives} false negative(s)')
    return findings


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


# Alerts raised before run_non_interactive() starts. It resets tools_module._ui_alerts to [] on
# entry, so anything appended there during startup would be silently discarded — a health signal
# that reaches nothing is this project's most-repeated bug, not a new one.
_startup_ui_alerts: list[dict] = []


def _parse_semver(version: str) -> tuple[int, ...] | None:
    """('0.0.80') -> (0, 0, 80); None for anything not purely numeric dotted parts."""
    parts = version.strip().split('.')
    if not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def check_playwright_mcp_version() -> str | None:
    '''Return the published @playwright/mcp version if it is NEWER than the pin, else None.

    Fails open on absolutely everything — offline, timeout, a registry outage, a body that does
    not parse. This runs before the run lock is taken and before the browser starts, so a network
    hiccup here must cost a log line, never a run.
    '''
    try:
        response = requests.get(
            PLAYWRIGHT_MCP_REGISTRY_URL, timeout=PLAYWRIGHT_MCP_VERSION_CHECK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        published = str(response.json()['version'])
    except Exception as ex:
        logger.info(
            f'Could not check for a newer @playwright/mcp than the pinned '
            f'{PLAYWRIGHT_MCP_VERSION} at {PLAYWRIGHT_MCP_REGISTRY_URL} — continuing on the pin: '
            f'{type(ex).__name__}: {ex}'
        )
        return None

    pinned_parts, published_parts = _parse_semver(PLAYWRIGHT_MCP_VERSION), _parse_semver(published)
    if pinned_parts is None or published_parts is None:
        logger.info(
            f'Cannot compare @playwright/mcp versions (pinned {PLAYWRIGHT_MCP_VERSION!r}, '
            f'published {published!r}) — continuing on the pin'
        )
        return None
    return published if published_parts > pinned_parts else None


def _playwright_upgrade_instructions(published: str) -> str:
    return (
        f'  1. npx --yes @playwright/mcp@{published} --version\n'
        f"  2. set PLAYWRIGHT_MCP_VERSION = '{published}' in src/agentic_job_search/config.py\n"
        f'  3. re-run and watch one live search — this drives the real LinkedIn account'
    )


def prompt_playwright_mcp_upgrade(interactive: bool) -> None:
    '''Offer the choice BEFORE the run lock, the job load, or npx — so exiting costs nothing.

    Asks ONLY in interactive mode with a real TTY. Both conditions are load-bearing, and gating on
    the TTY alone was a bug: `-n` is the autonomous mode, run by cron *and* by hand from a terminal,
    where isatty() is True — so a hand-run `-n` stopped dead on a question, which is precisely the
    failure this whole mechanism exists to prevent. `-n` means "do not ask me things".

    Anywhere it does not ask, it warns, raises a health alert, and continues on the pin.
    '''
    published = check_playwright_mcp_version()
    if not published:
        return

    detail = f'@playwright/mcp {published} is available; this run uses the pinned {PLAYWRIGHT_MCP_VERSION}'
    if not interactive or not sys.stdin.isatty():
        logger.warning(f'{detail}. To upgrade:\n{_playwright_upgrade_instructions(published)}')
        _startup_ui_alerts.append({
            'kind': 'playwright_mcp_outdated', 'query': '(all)', 'region': '(all)',
            'detail': detail})
        return

    console.print(f'\n[yellow]{detail}.[/yellow]')
    console.print('[dim]To upgrade:[/dim]')
    console.print(f'[dim]{_playwright_upgrade_instructions(published)}[/dim]')
    try:
        choice = input(
            f'\n[u] exit so you can upgrade   [c] continue on {PLAYWRIGHT_MCP_VERSION} (default): '
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        # Ctrl-D, Ctrl-C, or a TTY that reports itself interactive but never delivers a line.
        console.print(f'\n[dim]No answer read — continuing on pinned {PLAYWRIGHT_MCP_VERSION}.[/dim]')
        logger.warning(f'{detail}; no answer read, continuing on the pin')
        return
    if choice.startswith('u'):
        console.print('\n[bold]Exiting without running.[/bold] Do the three steps above, then re-run.')
        sys.exit(0)
    logger.info(f'Continuing on pinned @playwright/mcp {PLAYWRIGHT_MCP_VERSION} ({published} available)')


async def start_playwright_server(port: int, browser_mode: str = 'minimized',
                                  isolated_output_dir: Path | None = None) -> asyncio.subprocess.Process:
    '''The pinned @playwright/mcp on `port`, on the LinkedIn profile.

    With `isolated_output_dir`, a throwaway in-memory profile instead (`--isolated`) writing there:
    no cookie of the account is loaded, for a script that needs only the tool surface.
    '''
    profile = (['--isolated', '--output-dir', str(isolated_output_dir)] if isolated_output_dir is not None
               else ['--user-data-dir', str(BROWSER_PROFILE_DIR), '--shared-browser-context',
                     '--output-dir', str(PLAYWRIGHT_OUTPUT_DIR)])
    cmd = ['npx', '--yes', PLAYWRIGHT_MCP_PACKAGE, '--port', str(port), *profile]
    tmp_config: str | None = None
    if browser_mode == 'headless':
        cmd.append('--headless')
    elif browser_mode == 'minimized':
        # Pass --start-minimized via a temp config file (no direct CLI flag for launch args)
        config = {'browser': {'launchOptions': {'args': ['--start-minimized']}}}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config, f)
            tmp_config = f.name
        cmd += ['--config', tmp_config]
    # 'visible': no additional flags
    # @playwright/mcp prints a "Listening on ..." banner + client-config JSON to stdout
    # whenever --port is used; there's no CLI flag or env var to suppress it (checked
    # `npx --yes <pinned package> --help`). Harmless noise — the URL below is what we
    # actually use, not the banner's copy-paste config.
    proc = await asyncio.create_subprocess_exec(*cmd)
    try:
        console.print(f'[dim]→ GET http://localhost:{port}/mcp (polling until ready)[/dim]')
        last_error: Exception | None = None
        for _ in range(PLAYWRIGHT_MCP_READY_POLL_ATTEMPTS):
            await asyncio.sleep(PLAYWRIGHT_MCP_READY_POLL_INTERVAL_SECONDS)
            # A dead npx polls exactly like a slow one, so without this a bad pin costs 30s of
            # silence and then surfaces as a connection error naming neither npx nor the version.
            if proc.returncode is not None:
                raise RuntimeError(
                    f'{PLAYWRIGHT_MCP_PACKAGE} failed to launch: npx exited '
                    f'{proc.returncode} (its output is above). If that version does not exist or '
                    f'was yanked, correct PLAYWRIGHT_MCP_VERSION in config.py.'
                )
            try:
                requests.get(f'http://localhost:{port}/mcp', timeout=PLAYWRIGHT_MCP_READY_POLL_INTERVAL_SECONDS)
                break
            except requests.RequestException as ex:
                last_error = ex   # expected until the server is up; reported only if it never is
        else:
            # Returning here used to hand back a server that never answered, surfacing later as a
            # connection error with no mention of the launch.
            proc.terminate()
            raise RuntimeError(
                f'{PLAYWRIGHT_MCP_PACKAGE} did not answer on http://localhost:{port}/mcp after '
                f'{PLAYWRIGHT_MCP_READY_POLL_ATTEMPTS} attempts '
                f'{PLAYWRIGHT_MCP_READY_POLL_INTERVAL_SECONDS}s apart; last error: '
                f'{type(last_error).__name__}: {last_error}'
            ) from last_error
    finally:
        if tmp_config:
            Path(tmp_config).unlink(missing_ok=True)
    return proc


KB_PER_MB = 1024


def process_tree_rss_mb(root_pid: int) -> float:
    '''Resident memory of `root_pid` and all its descendants (npx -> node -> Chromium), in MB.'''
    try:
        listing = subprocess.run(['ps', '-A', '-o', 'pid=,ppid=,rss='], capture_output=True, text=True,
                                 check=True, timeout=PROCESS_RSS_PROBE_TIMEOUT_SECONDS).stdout
    except (OSError, subprocess.SubprocessError) as ex:
        raise RuntimeError(f'ps could not list processes for the tree of pid {root_pid}: '
                           f'{type(ex).__name__}: {ex}') from ex
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) != len(('pid', 'ppid', 'rss')):
            continue   # ps prints exactly three columns; anything else is not a process row
        pid, ppid, rss = (int(f) for f in fields)
        children.setdefault(ppid, []).append(pid)
        rss_kb[pid] = rss
    if root_pid not in rss_kb:
        raise RuntimeError(f'pid {root_pid} is not in the ps listing ({len(rss_kb)} processes)')
    total, stack = 0, [root_pid]
    while stack:
        pid = stack.pop()
        total += rss_kb.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total / KB_PER_MB


class BrowserServer:
    """The shared @playwright/mcp process, restartable when it dies mid-run.

    ``mcp`` is updated in place on restart, so callers holding it (every Stage 2 extract reads
    ``mcp['url']``) follow the new port without being handed a new object.
    """

    def __init__(self, browser_mode: str) -> None:
        self.browser_mode = browser_mode
        self.port = 0
        self.proc: asyncio.subprocess.Process | None = None
        self.restarts = 0
        self.started_at = 0.0
        self.mcp: dict = {'type': 'http', 'url': ''}
        # Set by confirm_dead when the port stops answering while the process is not yet reaped.
        self.unreachable = False

    async def start(self) -> None:
        self.port = find_free_port()
        console.print(f'[dim]Starting shared browser ({self.browser_mode}, port {self.port}) ...[/dim]')
        self.proc = await start_playwright_server(self.port, browser_mode=self.browser_mode)
        self.mcp['url'] = f'http://localhost:{self.port}/mcp'
        self.unreachable = False
        self.started_at = time.monotonic()

    def age_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def is_dead(self) -> bool:
        return self.proc is not None and (self.proc.returncode is not None or self.unreachable)

    async def confirm_dead(self) -> bool:
        '''After a failed extract: is the server gone, rather than the page bad? Probes the port.

        is_dead() alone missed the 2026-09-28 death: the port closed and three jobs failed within
        43 ms, before the process exit was reaped, so each was written off as a bad page.
        '''
        if self.is_dead():
            return True
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection('localhost', self.port), PLAYWRIGHT_LIVENESS_PROBE_TIMEOUT_SECONDS)
        except (OSError, TimeoutError) as ex:
            logger.warning(f'{PLAYWRIGHT_MCP_PACKAGE} on port {self.port} is not accepting connections '
                           f'({type(ex).__name__}: {ex}); treating the browser as dead')
            self.unreachable = True
            return True
        writer.close()
        await writer.wait_closed()
        return False

    async def restart(self) -> None:
        exit_code = self.proc.returncode if self.proc else None
        how = (f'exited with code {exit_code}' if exit_code is not None
               else 'stopped accepting connections (process not yet exited)')
        logger.error(
            f'{PLAYWRIGHT_MCP_PACKAGE} on port {self.port} {how} mid-run; '
            f'restarting it ({self.restarts + 1} of {PLAYWRIGHT_MAX_RESTARTS_PER_RUN} allowed). '
            f'A negative code is the signal; a node crash report is in ~/Library/Logs/DiagnosticReports'
        )
        self.restarts += 1
        restart_started = time.monotonic()
        # A server that stopped answering may still be running and holding the browser profile.
        await self.stop()
        await self.start()
        logger.info(f'{PLAYWRIGHT_MCP_PACKAGE} restarted on port {self.port} in '
                    f'{time.monotonic() - restart_started:.0f}s')

    async def recycle(self, reason: str) -> None:
        '''Replace a live server with a fresh one; not a crash, so not counted in ``restarts``.'''
        recycle_started = time.monotonic()
        old_port, old_age = self.port, self.age_seconds()
        try:
            memory = f'{process_tree_rss_mb(self.proc.pid):,.0f} MB RSS' if self.proc else 'no process'
        except RuntimeError as ex:
            memory = f'RSS unknown ({ex})'
        await self.stop()
        await self.start()
        logger.info(f'{PLAYWRIGHT_MCP_PACKAGE} recycled ({reason}) after {old_age / SECONDS_PER_MINUTE:.0f} min '
                    f'at {memory}: port {old_port} -> {self.port} in {time.monotonic() - recycle_started:.0f}s')

    async def recycle_if_old(self, where: str) -> bool:
        '''Recycle once the server is PLAYWRIGHT_RECYCLE_AGE_SECONDS old. Call only at a safe point.

        @playwright/mcp leaks V8 heap with process age: 4 of the 6 runs of 2026-10-13..16 died of
        a node OOM 84-115 minutes after it started. A safe point is one where no page state is
        needed afterwards: before a Stage 1b query (each starts from a fresh search) or before a
        Stage 2 job (each is its own page). True when it recycled.
        '''
        if self.proc is None or self.age_seconds() < PLAYWRIGHT_RECYCLE_AGE_SECONDS:
            return False
        await self.recycle(f'{where}; older than PLAYWRIGHT_RECYCLE_AGE_SECONDS')
        return True

    async def stop(self) -> None:
        # terminate() on an already-exited process raises ProcessLookupError. On 2026-09-21 that
        # escaped this cleanup and cost the run its summary, audit log and notification.
        if self.proc is None:
            return
        if self.proc.returncode is None:
            self.proc.terminate()
        try:
            await asyncio.wait_for(self.proc.wait(), PLAYWRIGHT_STOP_TIMEOUT_SECONDS)
        except TimeoutError:
            logger.warning(f'{PLAYWRIGHT_MCP_PACKAGE} (pid {self.proc.pid}) ignored SIGTERM for '
                           f'{PLAYWRIGHT_STOP_TIMEOUT_SECONDS}s; killing it')
            self.proc.kill()
            await self.proc.wait()


class ReattachableBrowserCall:
    """An MCP session to the shared browser that follows it to a new port when it is recycled.

    Stage 1b holds one session for all its queries; a recycled server is a new process on a new
    port, so `reattach()` closes the old session and opens one to ``browser.mcp['url']``.
    """

    def __init__(self, browser_mcp: dict) -> None:
        self._browser_mcp = browser_mcp
        self._stack: AsyncExitStack | None = None
        self._call = None

    async def __aenter__(self) -> ReattachableBrowserCall:
        await self.reattach()
        return self

    async def __aexit__(self, *exc_info) -> None:
        if self._stack is not None:
            await self._stack.aclose()

    async def reattach(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = AsyncExitStack()
        self._call = await self._stack.enter_async_context(mcp_session(self._browser_mcp['url']))

    async def __call__(self, name: str, args: dict):
        return await self._call(name, args)

    async def list_tools(self):
        return await self._call.list_tools()


async def run_stage_1b(port: int, playwright_mcp: dict, queries: list[str], scraping_stats: dict,
                       browser: BrowserServer | None = None, fallback: bool = True) -> bool:
    """Run Stage 1b, falling back to the Anthropic scraper on failure.

    The model is scraper_model() (MODEL_NAME_SCRAPER unless --scraper-model): an OpenRouter id or
    a local Ollama tag runs the function-calling loop; anything else routes Stage 1b straight to
    the Anthropic scraper. `fallback=False` re-raises the loop's failure instead of falling back,
    so a comparison of scraper models (scripts/compare_scraper_models.py) never reports Haiku's
    listings as another model's.

    Extracted from `run_non_interactive` so the fallback is REACHABLE BY A TEST. It was previously
    inline, and the bug it hides is not hypothetical: on 2026-09-02 an OpenRouter 402 was swallowed
    by `run_scraper`'s per-query handler, so this `except` never saw it, `scraped` stayed True, and
    the Anthropic scraper -- sitting right there, correct, and never called -- did not run. Nothing
    could have caught that, because nothing could call this code without a live browser.

    Returns True if the function-calling loop completed, False if the Anthropic fallback ran.

    ``browser``, when given, is recycled once old (BrowserServer.recycle_if_old) before a query and
    before the Anthropic fallback starts. The fallback itself is never recycled mid-way: its SDK
    client holds a session to the browser for all its queries.
    """
    model = scraper_model()
    route = route_for(model)
    if route in ('openrouter', scrape_openrouter.LOCAL_ROUTE):
        # Browser tools come from the running Playwright server's own schemas rather than a
        # hand-transcribed constant, so a server-side change cannot drift silently.
        try:
            async with ReattachableBrowserCall(
                    browser.mcp if browser is not None else {'url': f'http://localhost:{port}/mcp'}) as browser_call:

                async def recycle_if_old() -> None:
                    if browser is not None and await browser.recycle_if_old('between Stage 1b queries'):
                        await browser_call.reattach()

                tool_defs = (scrape_openrouter.browser_tool_defs(await browser_call.list_tools())
                             + scrape_openrouter.LOCAL_TOOL_DEFS)
                logger.info(f'Stage 1b: {len(tool_defs)} tools exposed to {model} (route {route})')
                # One endpoint for the whole run, chosen by effective price (see ProviderPin).
                # A local model has no endpoints to choose between.
                provider_pin = (await scrape_openrouter.pin_scraper_provider(model)
                                if route == 'openrouter' else None)
                await run_scraper(
                    _openrouter_run_pass(browser_call, tool_defs, scraping_stats,
                                         tools_module._scrape_per_query, provider_pin, model=model),
                    queries, scraping_stats, before_query=recycle_if_old)
                if route == scrape_openrouter.LOCAL_ROUTE and fallback:
                    await _rerun_failed_local_queries(model, queries, browser_call, tool_defs, scraping_stats,
                                                      recycle_if_old)
            return True
        except Exception as ex:
            if not fallback:
                raise
            # A provider outage must not end the run: fall through to the Anthropic scraper,
            # exactly as query generation, rating and extraction already do.
            # Only what OpenRouter did not finish. On 2026-09-28 the fallback re-scraped the two
            # queries already complete: twice the LinkedIn traffic for them, and under
            # SCRAPER_ANTHROPIC_FALLBACK_MAX_COST_USD it would now spend the budget there and skip
            # the queries that needed it.
            done = [q for q in queries if isinstance(tools_module._queries_searched.get(q), int)]
            queries = [q for q in queries if q not in done]
            scope = (f'{len(queries)} unfinished quer(ies); {len(done)} already complete, not re-run'
                     if done else f'all {len(queries)} quer(ies)')
            logger.warning(f'Stage 1b: {route} scraper ({model}) failed ({unwrap_exception(ex)}) — '
                           f'falling back to the Anthropic scraper for {scope}')
            if done:
                logger.info(f'Stage 1b: fallback skips {", ".join(done)} — completed on {route}')
            tools_module._ui_alerts.append({
                'kind': 'provider_fallback', 'query': '(all)', 'region': '(all)',
                'detail': f'{route} scraper ({model}) failed, fell back to Anthropic for {scope}: '
                          f'{unwrap_exception(ex)}'})
            if not queries:
                return False

    if browser is not None:
        await browser.recycle_if_old('before the Anthropic scraper')
    await _run_anthropic_scraper(playwright_mcp, queries, scraping_stats)
    return False


def _reset_run_state() -> None:
    '''Clear the per-run module state a run accumulates; shared by a normal run and a replay.'''
    tools_module._candidates = []
    tools_module._candidates_per_query = {}
    tools_module._check_status_counts = {}
    tools_module._listing_records = {}
    tools_module._queries_searched = {}
    tools_module._query_errors = {}
    tools_module._check_status_per_query = {}
    tools_module._queue_skipped_counts = {}
    tools_module._queued_listing_keys = {}
    tools_module._duplicate_listings = {}
    tools_module._current_query = None
    tools_module._current_region = None
    tools_module._distinct_listing_ids = set()
    tools_module._search_ids = {}
    tools_module._search_reports = []
    tools_module._page_yields = []
    tools_module._ui_alerts = list(_startup_ui_alerts)
    location.reset_countries_seen()
    fx.reset_run_state()
    evidence.reset_rejections()
    company_overlap.reset_counts()
    reset_location_guesses()
    tools_module.prune_raw_postings()


async def _linkedin_session_ok(browser: BrowserServer, stage_stats: dict, start_time: float) -> bool:
    '''Check LinkedIn Session before any search: False (after alerting and logging) when signed out.

    A check that cannot read the page is not a verdict: it is logged and alerted, and the run goes on,
    leaving Stage 1b's own zero-listing handling as the backstop.
    '''
    console.print('[dim]Checking the LinkedIn session ...[/dim]')
    try:
        async with mcp_session(browser.mcp['url']) as call:
            check = await check_linkedin_session(call)
    except Exception as ex:
        logger.warning(f'LinkedIn session check failed, continuing the run: {unwrap_exception(ex)}')
        tools_module._ui_alerts.append({
            'kind': 'session_check_failed', 'query': '(all)', 'region': '(all)',
            'detail': f'LinkedIn session check could not read the feed: {unwrap_exception(ex)}'})
        return True
    if check.signed_in:
        return True
    console.print(f'[red]Error: LinkedIn is signed out ({check.reason}). Sign in again: {LINKEDIN_SIGN_IN_COMMAND}[/red]')
    logger.error(f'LinkedIn SIGNED OUT at {check.url} ({check.reason}): run stopped before any search')
    await _send_pipeline_notification(
        '❌ Run FAILED\n'
        f'⚠️ LINKEDIN SIGNED OUT — sign in again: {LINKEDIN_SIGN_IN_COMMAND}\n'
        f'• Seen: {check.url} ({check.reason})\n'
        '• No search was run.')
    log_run_cost({
        'timestamp': datetime.now().isoformat(),
        'mode': 'non-interactive',
        'status': 'failed_signed_out',
        'stage_stats': public_stage_stats(stage_stats),
        'total_cost': sum(s['cost'] for s in stage_stats.values()),
        'elapsed_minutes': (time.time() - start_time) / SECONDS_PER_MINUTE,
    })
    return False


async def run_non_interactive(browser_mode: str = 'headless', audit: bool = False, audit_opus: int = 0,
                              job_audit_enabled: bool = JOB_AUDIT_ENABLED, job_audit_job_id: str | None = None) -> None:
    global _prefetcher
    # Fail fast on a scraper model with no precision floor. Checked here, not only at pin time,
    # because run_stage_1b's fallback `except` would turn the KeyError into a quiet Anthropic run.
    if route_for(scraper_model()) == 'openrouter':
        scrape_openrouter.min_bits_for(scraper_model())
    _reset_run_state()
    await ensure_scraper_model_available()   # after the reset, so its alert reaches this run's report
    funnel: dict[str, int] = {}
    audit_findings: list[dict] = []
    if audit:
        console.print('[bold magenta]AUDIT mode: gate-killed jobs will still be re-rated to detect false negatives.[/bold magenta]')

    console.print('[bold cyan]Job Search Agent — Non-interactive Mode[/bold cyan]')
    console.print('[cyan]' + '=' * CONSOLE_BANNER_WIDTH + '[/cyan]')

    start_time = time.time()
    stage_stats = {
        'query_generation': new_stage_stats(),
        'scraping': new_stage_stats(),
        'reference_summary': new_stage_stats(),
        'extraction': new_stage_stats(),
        'rating': new_stage_stats(),
        'location_review': new_stage_stats(),
        # $0.0000 on a run where no agency posted twice, which is most of them.
        'recruiter_repost': new_stage_stats(),
        # $0.0000 on a run whose salary strings all parse deterministically — which is itself the
        # evidence the rules are doing the work, rather than a model quietly doing it for them.
        'salary': new_stage_stats(),
        # One call per notified job that states no salary; $0.0000 on a run with none.
        'salary_estimate': new_stage_stats(),
        # Relocating citations regex search could not find (evidence.py); $0.0000 when every
        # model quoted its source faithfully.
        'evidence': new_stage_stats(),
    }
    jobs_before = set(RUN_DIR.glob('saved_jobs-*/job_posting-*.md'))

    browser = BrowserServer(browser_mode)
    await browser.start()
    playwright_mcp = browser.mcp
    await endpoint_pin.pin_single_turn_endpoints(MODEL_NAME_SINGLE_TURN)

    try:
        if not await _linkedin_session_ok(browser, stage_stats, start_time):
            return
        # Stage 1: sonnet generates search queries, haiku scraper does the actual scraping
        console.print('[yellow]Stage 1a: Generating search queries ...[/yellow]')
        queries = await generate_search_queries(stage_stats['query_generation'])
        if not queries:
            console.print('[red]Error: no search queries generated.[/red]')
            await _send_pipeline_notification('❌ Run FAILED\n• Error: no search queries generated')
            log_run_cost({
                'timestamp': datetime.now().isoformat(),
                'mode': 'non-interactive',
                'status': 'failed_no_queries',
                'stage_stats': public_stage_stats(stage_stats),
                'total_cost': sum(s['cost'] for s in stage_stats.values()),
                'elapsed_minutes': (time.time() - start_time) / SECONDS_PER_MINUTE,
            })
            return

        console.print('[yellow]Stage 1b: Scraping LinkedIn for candidates ...[/yellow]\n')
        tools_module.set_card_rejection(card_rejection_reason)
        # Signed-out pages are paced at about one a minute, and Exa often has no content on its first
        # try and serves the page minutes later: reading starts with the first job Stage 1b queues
        # rather than after the search (Read Job Pages Ahead; each reader's policy in make_job_page_prefetcher).
        _prefetcher = make_job_page_prefetcher(_job_and_company_pages_via, stage_stats['extraction'])
        if _prefetcher is not None:
            _prefetcher.start()
        await run_stage_1b(browser.port, playwright_mcp, queries, stage_stats['scraping'], browser=browser)
        # Here, not in run_stage_1b: scripts/compare_scraper_models.py runs Stage 1b too, and its
        # comparisons must not enter the history Stage 1a reads.
        record_query_yield(queries)

        candidates = tools_module._candidates
        candidates_per_query = tools_module._candidates_per_query
        query_summary_lines = [
            f'  "{q}": {candidates_per_query.get(q, 0)} job(s)' + (' ⚠' if candidates_per_query.get(q, 0) == 0 else '')
            for q in queries
        ]
        console.print(f'\n[dim]Stage 1 complete: {len(candidates)} candidate(s) queued.[/dim]')
        for line in query_summary_lines:
            console.print(f'[dim]{line}[/dim]')
        if overlap_line := company_overlap.summary_line(company_overlap.counts):
            logger.info(f'Stage 1: {overlap_line}')
            console.print(f'[dim]  {overlap_line}[/dim]')
        console.print()

        if not candidates:
            console.print('[red]Error: 0 jobs returned across all searches.[/red]')
            await resend_notification_outbox()   # Stage 2's flush, which also resends, will not run
            elapsed_mins = (time.time() - start_time) / SECONDS_PER_MINUTE
            total_cost = sum(s['cost'] for s in stage_stats.values())
            # check_status distinguishes dedup-saturation (all already_processed) from an
            # authwall/empty-page (nothing seen at all) — the two zero-candidate root causes.
            check_status_counts = dict(tools_module._check_status_counts)
            logger.warning(
                f'Run funnel (0 candidates): listings_seen={sum(check_status_counts.values())} '
                f'check_status={json.dumps(check_status_counts)}'
            )
            query_lines = '\n'.join(f'  - "{q}": {candidates_per_query.get(q, 0)} jobs' for q in queries)
            # Health is assessed HERE too, not only on the main path below: this branch returns
            # before that code, so without this a run whose every query failed reported itself as
            # healthy in both the audit log and Telegram.
            # Advisory review of the country lists. Must run BEFORE the funnel snapshots
            # `ui_alerts`, and on BOTH exit paths -- two copies of an alert-raising step is
            # exactly how one of them came to be missing before.
            if guess_rows := await resolve_location_guesses(stage_stats.get('location_review')):
                preferences.append_not_yet_bucketed(guess_rows)
                await _send_pipeline_notification(location_guess_notification(guess_rows))
                tools_module._ui_alerts.append({
                    'kind': 'location_recommendations', 'query': '', 'region': '',
                    'detail': f'{len(guess_rows)} location guess(es) appended to not_yet_bucketed: '
                              + ', '.join(f'{p} -> {g}' for p, g, _r in guess_rows),
                })

            if detail := await location_review.review_location_lists(stage_stats.get('location_review')):
                tools_module._ui_alerts.append(
                    {'kind': 'location_recommendations', 'query': '', 'region': '', 'detail': detail}
                )
            zero_funnel = {
                'queries_generated': len(queries),
                'listings_seen': sum(check_status_counts.values()),
                'listings_distinct': _listings_distinct(),
                'region_overlap': tools_module.region_overlap_report(),
                'ui_alerts': list(tools_module._ui_alerts),
                'check_status': check_status_counts,
                'check_status_per_query': dict(tools_module._check_status_per_query),
                'listings_distinct_per_query': _listings_distinct_per_query(),
                'queries_failed': dict(tools_module._query_errors),
                'queue_skipped': dict(tools_module._queue_skipped_counts),
                'duplicate_listings': {rep: list(ids) for rep, ids in tools_module._duplicate_listings.items()},
                'candidates_queued': 0,
            }
            health_alerts = attach_run_health(zero_funnel)
            fail_lines = [
                '❌ Run FAILED',
                '• Error: 0 candidates found',
                f'• Queries ({len(queries)}):\n{query_lines}',
                f'• Listings seen: {sum(check_status_counts.values())} {check_status_counts}',
                f'• Elapsed: {elapsed_mins:.1f} min',
                f'• Total cost: ${total_cost:.4f}',
            ]
            if block := health_alert_block(health_alerts):
                fail_lines.insert(1, block)
                if history := recent_yield_history():
                    fail_lines.append('• Recent yield:\n' + '\n'.join(f'  - {h}' for h in history))
            await _send_pipeline_notification('\n'.join(fail_lines))
            log_run_cost({
                'timestamp': datetime.now().isoformat(),
                'mode': 'non-interactive',
                'status': 'failed_no_candidates',
                'stage_stats': public_stage_stats(stage_stats),
                'total_cost': total_cost,
                'check_status': check_status_counts,
                'elapsed_minutes': elapsed_mins,
            })
            # A zero-candidate run is exactly when the trace matters most — it distinguishes
            # "no query was ever searched" from "searched, everything deduped".
            audit_log_path = tools_module.write_run_audit_log(
                queries=queries,
                applied_jobs_in_horizon=len(tools_module._applied_jobs),
                applied_jobs_total=len(list(tools_module.APPLIED_JOBS_DIR.glob('*.pdf'))),
                funnel=zero_funnel,
            )
            console.print(f'[dim]Run audit log: {audit_log_path}[/dim]')
            return

        # Stage 2: all evaluations share the same browser via the SSE server
        console.print('[yellow]Stage 2: Evaluating candidates ...[/yellow]\n')
        reference_block = await build_reference_summary(stage_stats['reference_summary'])
        evaluator_prompt = build_evaluator_prompt(reference_block)
        profile_block = build_profile_block(reference_block)

        # One check, before the per-job loop: an OLLAMA_MODEL_NAME_TRIAGE that is not installed
        # silently disables the free triage gate on every candidate, and the run still looks normal.
        triage_enabled = True
        if TRIAGE_ENABLED:
            preflight_problem = await preflight_local_model()
            if preflight_problem:
                triage_enabled = False
                logger.error(f'Local triage disabled for this run: {preflight_problem}')
                tools_module._ui_alerts.append({
                    'kind': 'local_model_missing', 'query': '(all)', 'region': '(all)',
                    'detail': preflight_problem})

        await browser.recycle_if_old('before Stage 2')
        await evaluate_all_candidates(
            candidates, playwright_mcp, evaluator_prompt, profile_block, stage_stats,
            funnel=funnel, audit=audit, triage_enabled=triage_enabled, browser=browser,
        )
        if audit_opus:
            console.print(f'[bold magenta]Opus audit: sampling up to {audit_opus} un-surfaced job(s) per pool ...[/bold magenta]')
            audit_findings = await audit_unsurfaced_with_opus(
                playwright_mcp, evaluator_prompt, stage_stats, audit_opus
            )
            funnel['audit_opus_false_negatives'] = sum(
                1 for f in audit_findings if f['verdict'] == 'FALSE NEGATIVE'
            )
    finally:
        tools_module.set_card_rejection(None)
        if _prefetcher is not None:
            await _prefetcher.stop()
            _prefetcher = None
        await browser.stop()

    chosen = job_audit.choose_job(candidates, job_audit_job_id, seed=int(start_time)) if job_audit_enabled else None
    if chosen and (audit_pdf := await job_audit.render(chosen, datetime.fromtimestamp(start_time))):
        funnel['job_audit'] = str(audit_pdf)

    elapsed_mins = (time.time() - start_time) / SECONDS_PER_MINUTE
    num_evaluated, num_high_rated = count_new_jobs(jobs_before)
    total_cost = sum(s['cost'] for s in stage_stats.values())

    check_status_counts = dict(tools_module._check_status_counts)
    if guess_rows := await resolve_location_guesses(stage_stats.get('location_review')):
        preferences.append_not_yet_bucketed(guess_rows)
        await _send_pipeline_notification(location_guess_notification(guess_rows))
        tools_module._ui_alerts.append({
            'kind': 'location_recommendations', 'query': '', 'region': '',
            'detail': f'{len(guess_rows)} location guess(es) appended to not_yet_bucketed: '
                      + ', '.join(f'{p} -> {g}' for p, g, _r in guess_rows),
        })

    if detail := await location_review.review_location_lists(stage_stats.get('location_review')):
        tools_module._ui_alerts.append(
            {'kind': 'location_recommendations', 'query': '', 'region': '', 'detail': detail}
        )

    funnel_summary = {
        'queries_generated': len(queries),
        'listings_seen': sum(check_status_counts.values()),
        'listings_distinct': _listings_distinct(),
        'region_overlap': tools_module.region_overlap_report(),
        'ui_alerts': list(tools_module._ui_alerts),
        'check_status': check_status_counts,
        'check_status_per_query': dict(tools_module._check_status_per_query),
        'listings_distinct_per_query': _listings_distinct_per_query(),
        'queries_failed': dict(tools_module._query_errors),
        'queue_skipped': dict(tools_module._queue_skipped_counts),
        'duplicate_listings': {rep: list(ids) for rep, ids in tools_module._duplicate_listings.items()},
        'candidates_queued': len(candidates),
        'scrape_per_query': dict(tools_module._scrape_per_query),
        'company_overlap': dict(company_overlap.counts),
        **funnel,
    }
    logger.debug(f'Run funnel: {json.dumps(funnel_summary)}')

    # Discovery-health alerts. A run that finds nothing because the page changed, because a region
    # collapsed, or because the pool is exhausted must not look the same as a healthy quiet run.
    health_alerts = attach_run_health(funnel_summary)

    audit_log_path = tools_module.write_run_audit_log(
        queries=queries,
        applied_jobs_in_horizon=len(tools_module._applied_jobs),
        applied_jobs_total=len(list(tools_module.APPLIED_JOBS_DIR.glob('*.pdf'))),
        funnel=funnel_summary,
        audit_findings=audit_findings,
    )
    console.print(f'[dim]Run audit log: {audit_log_path}[/dim]')
    if audit:
        logger.info(f"AUDIT summary: {funnel.get('audit_false_negatives', 0)} false negative(s) "
                    "(gate-dropped but strong rater >=3)")

    query_lines = '\n'.join(
        f'  - "{q}": {candidates_per_query.get(q, 0)} jobs' + (' ⚠' if candidates_per_query.get(q, 0) == 0 else '')
        for q in queries
    )
    stage_cost_lines = '\n'.join(
        f'  - {name}: ${stats["cost"]:.4f}' for name, stats in stage_stats.items()
    )
    stats_lines = [
        f'✅ Run complete - Jobs ≥ 4: {num_high_rated} '
        f'in {elapsed_mins / MINUTES_PER_HOUR:.2f}h',
        f'• Queries ({len(queries)}):\n{query_lines}',
        f'• Candidates found: {len(candidates)}',
        f'• Jobs saved: {num_evaluated}',
        f'• Cost by stage:\n{stage_cost_lines}',
        f'• Total cost: ${total_cost:.4f}',
    ]
    if overlap_line := company_overlap.summary_line(funnel_summary['company_overlap']):
        stats_lines.append(f'• {overlap_line}')
    stats_lines += audit_summary_lines(funnel, audit)
    if block := health_alert_block(health_alerts):
        stats_lines.insert(1, block)
        if history := recent_yield_history():
            stats_lines.append('• Recent yield:\n' + '\n'.join(f'  - {h}' for h in history))
    stats_msg = '\n'.join(stats_lines)
    console.print(f'\n[dim]{stats_msg}[/dim]')
    await _send_pipeline_notification(stats_msg)
    log_run_cost({
        'timestamp': datetime.now().isoformat(),
        'mode': 'non-interactive',
        'status': 'complete',
        'stage_stats': public_stage_stats(stage_stats),
        'total_cost': total_cost,
        'candidates_found': len(candidates),
        'jobs_saved': num_evaluated,
        'jobs_rated_high': num_high_rated,
        'funnel': funnel_summary,
        'elapsed_minutes': elapsed_mins,
    })


def read_job_ids_file(path: Path) -> list[dict]:
    '''Parse a --job-ids file: one LinkedIn job per line, `job_id[<TAB>title<TAB>company]`.

    Blank lines and lines starting with `#` are skipped. Title and company are optional: the page
    extract supplies the real ones, and these only label the job until it is read.
    '''
    jobs: list[dict] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = [field.strip() for field in line.split('\t')]
        job_id = fields[0]
        if not job_id.isdigit():
            raise ValueError(f'{path}:{line_number}: expected a numeric LinkedIn job id first, got {line!r}')
        if job_id in seen:
            continue
        seen.add(job_id)
        title = fields[1] if len(fields) > 1 else ''
        company = fields[2] if len(fields) > 2 else ''
        jobs.append({
            'site': 'linkedin', 'job_id': job_id, 'url': job_url('linkedin', job_id),
            'title': title or f'({job_reference(JOB_REFERENCE_DEFAULT_SITE, job_id)})', 'company': company or '(unknown company)',
            'date_posted': '', 'snippet': '',
        })
    return jobs


async def run_job_ids_replay(job_ids_path: Path, browser_mode: str = 'headless') -> Path:
    '''Diagnostic: rate the given LinkedIn jobs through Stage 2 as a real run would, changing nothing.

    Answers "would the pipeline have recommended this job?" for jobs Stage 1 never found, such as
    the ones LinkedIn recommends by email. Stage 1 is skipped. The title screen and the
    already-applied check that Stage 1 applies are reported, and those jobs are not opened. Saved
    postings and the notifications a real run would send go to a new directory under
    run_dir/replays/; processed_jobs/, eval_error_releases.yaml, recruiter_notifications.yaml and
    Telegram are untouched (see `tools_generic._replay_dir`). Returns the replay directory.
    '''
    jobs = read_job_ids_file(job_ids_path)
    replay_dir = RUN_DIR / 'replays' / f"job-ids-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    replay_dir.mkdir(parents=True)
    _reset_run_state()
    tools_module._replay_dir = replay_dir
    console.print(f'[bold magenta]Replay of {len(jobs)} job(s) from {job_ids_path} into {replay_dir}[/bold magenta]')

    # Before screening: the already-applied check below makes one model call per company it has
    # not identified before, and those should go to this run's endpoint like every later call.
    await endpoint_pin.pin_single_turn_endpoints(MODEL_NAME_SINGLE_TURN)
    screened: dict[str, str] = {}
    candidates: list[dict] = []
    for position, job in enumerate(jobs, start=1):
        tools_module._listing_records[('linkedin', job['job_id'])] = {
            'site': 'linkedin', 'job_id': job['job_id'], 'company': job['company'], 'title': job['title'],
            'date_posted': '', 'check_status': 'replay', 'url': job['url'],
            'queued': True, 'outcome': 'replay', 'rating': None, 'summary': '',
        }
        if reason := title_rejection_reason(job['title']):
            screened[job['job_id']] = f'queue_skipped: {reason}'
        elif matched_pdf := await company_matches_applied(job['company']):
            screened[job['job_id']] = f'already_applied: {matched_pdf}'
        else:
            candidates.append(job)
        # One line per job: an unidentified company costs a model call, so screening 73 jobs took
        # minutes, and with DEBUG-only logging it looked hung (2026-10-22).
        verdict = (f'not opened, as Stage 1 would have dropped it — {screened[job["job_id"]]}'
                   if job['job_id'] in screened else 'queued for Stage 2')
        logger.info(f"Replay screen [{position}/{len(jobs)}]: {candidate_reference(job)} {job['company']} — {verdict}")

    stage_stats = {name: new_stage_stats() for name in (
        'reference_summary', 'extraction', 'rating', 'recruiter_repost', 'salary', 'salary_estimate')}
    funnel: dict[str, int] = {}
    try:
        if candidates:
            browser = BrowserServer(browser_mode)
            await browser.start()
            try:
                reference_block = await build_reference_summary(stage_stats['reference_summary'])
                triage_enabled = True
                if TRIAGE_ENABLED and (preflight_problem := await preflight_local_model()):
                    triage_enabled = False
                    logger.error(f'Local triage disabled for this replay: {preflight_problem}')
                await evaluate_all_candidates(
                    candidates, browser.mcp, build_evaluator_prompt(reference_block),
                    build_profile_block(reference_block), stage_stats,
                    funnel=funnel, triage_enabled=triage_enabled, browser=browser,
                )
            finally:
                await browser.stop()
    finally:
        tools_module._replay_dir = None

    rows = ['job_id\ttitle\tcompany\toutcome\trating\tsummary']
    for job in jobs:
        record = tools_module._listing_records[('linkedin', job['job_id'])]
        outcome = screened.get(job['job_id'], record['outcome'])
        rating = '' if record['rating'] is None else str(record['rating'])
        rows.append('\t'.join([job['job_id'], job['title'], job['company'], outcome, rating,
                               ' '.join(str(record['summary']).split())]))
    summary_path = replay_dir / REPLAY_SUMMARY_FILENAME
    summary_path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    total_cost = sum(stats['cost'] for stats in stage_stats.values())
    logger.info(f'Replay complete: {len(jobs)} job(s), {len(screened)} screened out, '
                f'{len(candidates)} evaluated, ${total_cost:.4f}; funnel {json.dumps(funnel)}; summary {summary_path}')
    console.print(f'[bold magenta]Replay summary: {summary_path} (cost ${total_cost:.4f})[/bold magenta]')
    return replay_dir


async def main() -> None:
    # Console + persistent per-run file log (triage/hard-rule rejections, extract sizes,
    # ratings — everything logged via the logging module lands in both). Written to
    # run_dir/logs/run-<YYYY-MM-DD>_<HHMMSS>.log via the shared logging setup.
    setup_logging('run', RUN_DIR, level=os.environ.get('LOG_LEVEL', 'INFO'))
    parser = argparse.ArgumentParser(description='Job Search Agent')
    parser.add_argument(
        '--non-interactive', '-n',
        action='store_true',
        help='Run autonomously: search LinkedIn, rate jobs, notify on 4+, no user interaction',
    )
    parser.add_argument(
        '--browser',
        choices=['headless', 'minimized', 'visible'],
        default='headless',
        help='Browser display mode for non-interactive runs (default: headless)',
    )
    parser.add_argument(
        '--status',
        action='store_true',
        help='Report whether a job search run is currently active, then exit',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help="Start even if another run holds the run lock (concurrent runs steal each other's jobs)",
    )
    parser.add_argument(
        '--no-version-check',
        action='store_true',
        help='Skip the startup check for a newer @playwright/mcp than the pinned version',
    )
    parser.add_argument(
        '--rating-model',
        metavar='MODEL',
        default=None,
        help='Run-scoped test: rate jobs with MODEL as the PRIMARY rater this run '
             '(the MODEL_NAME_RATING_FALLBACKS chain stays as the safety net, and '
             "'rated_by' in each Job Trace names the model that answered). Route follows "
             "the model value's shape, e.g. an 'mlx-lm-server:<org>/<repo>' name rides the "
             'local LLM MCP server to the mlx-lm sidecar.',
    )
    parser.add_argument(
        '--scraper-snapshot-prune',
        choices=['off', *SNAPSHOT_PRUNE_LEVELS],
        default=None,
        help='Run-scoped: how much of each search-page snapshot the Stage 1b model is shown '
             '(default SCRAPER_SNAPSHOT_PRUNE_LEVEL). chrome drops navigation; cards also makes each '
             'job card one line with no ref; no_cards replaces the list with a count; off shows it whole.',
    )
    parser.add_argument(
        '--scraper-model',
        metavar='MODEL',
        default=None,
        help='Run-scoped: drive Stage 1b with MODEL instead of MODEL_NAME_SCRAPER. An OpenRouter id, '
             'or a local Ollama tag (tool calling through tools_llm_local, $0, much slower). Its '
             'failure still falls back to the Anthropic scraper. Compare models with '
             'scripts/compare_scraper_models.py.',
    )
    parser.add_argument(
        '--shadow-model',
        metavar='MODEL',
        default=None,
        help='Run-scoped data collection: ask local MODEL every single-turn remote question too, in the '
             'background, and record both answers (each with a 1-5 confidence) in '
             'run_dir/shadow_calls/. The pipeline only ever uses the remote answer. Local routes only, '
             "e.g. an 'mlx-lm-server:<org>/<repo>' name. Compare with scripts/shadow_report.py.",
    )
    parser.add_argument(
        '--job-and-company-pages-via',
        choices=LINKEDIN_PAGE_READERS,
        default=LINKEDIN_PAGE_READER_DEFAULT,
        help='How Stage 2 reads each job page and company page (the search itself always uses the '
             f'signed-in browser). {LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER} (default): the public page '
             "fetched by OpenRouter's web fetch tool with the Exa engine, from Exa's servers, so nothing "
             "reaches LinkedIn from this machine (about $0.001 a page); the company page is then Exa's "
             'profile (website, no affiliated pages). '
             f'{LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET}: one plain HTTP '
             'GET of the public page, no browser, no cookies, never touching the account, paced and '
             'refused by LinkedIn after about 50 requests; the public job '
             'page has no Remote/Hybrid badge, so the workplace comes from the search card. '
             f'{LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER}: the job page through the signed-in browser, with '
             'the badge; company pages are then not read and the company is identified by name',
    )
    parser.add_argument(
        '--audit-opus',
        nargs='?',
        type=int,
        const=AUDIT_OPUS_SAMPLE_SIZE,
        default=0,
        metavar='N',
        help=f'Diagnostic: sample N jobs (default {AUDIT_OPUS_SAMPLE_SIZE}) from each un-surfaced pool '
             '(filtered at Stage 1 / seen but never queued / rated 2-3) and re-rate them with Opus '
             'to find jobs the funnel should have delivered',
    )
    parser.add_argument(
        '--job-ids',
        type=Path,
        metavar='FILE',
        help='Diagnostic: rate the LinkedIn jobs listed in FILE (job_id[<TAB>title<TAB>company] per line) '
             'through Stage 2 with no search, no Telegram and no dedup records; results go to run_dir/replays/',
    )
    parser.add_argument(
        '--audit',
        action='store_true',
        help='Diagnostic: re-rate gate-killed jobs with the strong rater to detect false negatives '
             '(non-interactive mode only; saving/notification behaviour unchanged)',
    )
    parser.add_argument(
        '--job-audit', metavar='JOB_ID', default=None,
        help='Render the end-of-run Job Audit PDF for this job instead of a randomly chosen rated one',
    )
    parser.add_argument(
        '--local', metavar='TASKS', default='',
        help='Run-scoped: put these model tasks on their local option (comma-separated task names, or all). '
             'Each task has a remote and a local option; the side not chosen is never asked in its place. '
             'See --print-models for the tasks.',
    )
    parser.add_argument(
        '--remote', metavar='TASKS', default='',
        help='Run-scoped: put these model tasks on their remote option (comma-separated task names, or all).',
    )
    parser.add_argument(
        '--print-models', action='store_true',
        help='Print the model each task would use with the other flags given, then exit (no run, no cost)',
    )
    parser.add_argument(
        '--no-job-audit', action='store_true',
        help='Skip the end-of-run Job Audit PDF (one rated job, every step that decided its rating)',
    )
    args = parser.parse_args()
    interactive = not (args.non_interactive or args.job_ids)
    global _job_and_company_pages_via
    _job_and_company_pages_via = args.job_and_company_pages_via
    logger.info(f'Stage 2 reads job and company pages via {_job_and_company_pages_via} (--job-and-company-pages-via)')

    if args.status:
        console.print(tools_module.describe_run_status())
        return

    # Choose Model Per Task: refused here, before the run lock, when a task is unknown or has no such side.
    try:
        switched_tasks = model_roles.set_sides(
            local=model_roles.parse_task_list(args.local) if args.local else [],
            remote=model_roles.parse_task_list(args.remote) if args.remote else [],
            explicit_all=model_roles.ALL_TASKS not in (args.local, args.remote))
    except ValueError as ex:
        logger.error(f'--local/--remote rejected before the run: {ex}')
        console.print(f'[red]--local/--remote: {ex}[/red]')
        sys.exit(1)
    if args.print_models:
        import agentic_job_search.config as _config
        _config.SCRAPER_MODEL_OVERRIDE = args.scraper_model or None
        _config.RATING_MODEL_OVERRIDE = args.rating_model or None
        console.print('\n'.join(model_roles.model_role_lines()), markup=False, soft_wrap=True)
        return

    # Before the run lock, the processed-job load, and any npx spawn: choosing to upgrade here
    # costs nothing to unwind. The browser server does not start until run_non_interactive (or,
    # interactively, until ClaudeSDKClient spawns the stdio server) far below.
    if not args.no_version_check:
        prompt_playwright_mcp_upgrade(interactive=interactive)

    # Concurrent runs share processed_jobs/ and one browser profile: the first run to see a
    # listing marks it processed, so the second dedups it away and neither evaluates it.
    conflict = tools_module.acquire_run_lock(
        mode='interactive' if interactive else 'non-interactive', force=args.force,
    )
    if conflict:
        # Logged as well: the run log is otherwise one line with no reason (2026-10-26).
        logger.error(f"Not starting: a job search run is already active (pid {conflict['pid']}, started "
                     f"{conflict['started_at']}, {conflict['mode']}, command {conflict['argv']!r})")
        console.print(
            f"[red]A job search run is already active (pid {conflict['pid']}, started "
            f"{conflict['started_at']}, {conflict['mode']}).[/red]\n"
            f"[red]Command: {conflict['argv']}[/red]\n"
            "[yellow]Concurrent runs steal each other's jobs via processed_jobs/ and fight over "
            "the browser. Wait for it to finish, or re-run with --force to override.[/yellow]"
        )
        sys.exit(1)

    if args.rating_model:
        # Fail fast, before the run lock or the browser: a typo'd model name should cost
        # nothing. The route check catches a name that would silently bill OpenRouter;
        # LOCAL routes only — a typo'd OpenRouter-looking name cannot be caught cheaply
        # before a live call (this exact mistake started a real run on 2026-11-03 and
        # marked one posting processed without rating it; the record had to be removed by
        # hand). Other routes stay a config.py edit, which is reviewable before a run.
        from agentic_job_search.triage import preflight_local_model, probe_local_rater
        if args.rating_model in MODEL_NAME_RATING_FALLBACKS:
            console.print(f'[red]--rating-model {args.rating_model} is already in the '
                          'fallback chain; the primary must differ from every fallback '
                          '(a same-model retry is the failure mode the chain exists to avoid).[/red]')
            sys.exit(1)
        if route_for(args.rating_model) != 'ollama':
            console.print(f"[red]--rating-model supports local routes only "
                          f"({args.rating_model!r} routes "
                          f"{route_for(args.rating_model)!r}). Use an Ollama tag or an "
                          "'mlx-lm-server:<org>/<repo>' sidecar name; for OpenRouter/"
                          'Anthropic raters edit MODEL_NAME_RATING in config.py instead — '
                          'a typo there fails over to the proven chain.[/red]')
            sys.exit(1)
        preflight = await preflight_local_model(args.rating_model)
        if not preflight:
            console.print(f'Asking {args.rating_model} for one probe rating before the run…')
            preflight = await probe_local_rater(args.rating_model)
        if preflight:
            logger.error(f'--rating-model {args.rating_model} rejected before the run: {preflight}')
            console.print(f'[red]--rating-model {args.rating_model}: {preflight}[/red]')
            sys.exit(1)
        import agentic_job_search.config as _config
        _config.RATING_MODEL_OVERRIDE = args.rating_model
        logger.warning(f'Rating override active for this run: primary rater '
                       f'{args.rating_model} (route ollama); fallbacks unchanged '
                       f'{MODEL_NAME_RATING_FALLBACKS}')

    if args.scraper_snapshot_prune:
        import agentic_job_search.config as _config
        _config.SCRAPER_SNAPSHOT_PRUNE_LEVEL = None if args.scraper_snapshot_prune == 'off' else args.scraper_snapshot_prune
        logger.warning(f'Snapshot prune override for this run: {args.scraper_snapshot_prune} '
                       f'(default {SCRAPER_SNAPSHOT_PRUNE_LEVEL!r})')

    if args.scraper_model:
        if problem := await scraper_model_preflight(args.scraper_model):
            logger.error(f'--scraper-model {args.scraper_model} rejected before the run: {problem}')
            console.print(f'[red]--scraper-model {args.scraper_model}: {problem}[/red]')
            sys.exit(1)
        import agentic_job_search.config as _config
        _config.SCRAPER_MODEL_OVERRIDE = args.scraper_model
        logger.warning(f'Scraper override active for this run: Stage 1b on {args.scraper_model} '
                       f'(route {route_for(args.scraper_model)}) instead of {MODEL_NAME_SCRAPER}')

    if args.shadow_model:
        from agentic_job_search.triage import preflight_local_model
        if route_for(args.shadow_model) != 'ollama':
            console.print(f'[red]--shadow-model supports local routes only ({args.shadow_model!r} routes '
                          f'{route_for(args.shadow_model)!r}).[/red]')
            sys.exit(1)
        preflight = await preflight_local_model(args.shadow_model)
        if preflight:
            logger.error(f'--shadow-model {args.shadow_model} rejected before the run: {preflight}')
            console.print(f'[red]--shadow-model {args.shadow_model}: {preflight}[/red]')
            sys.exit(1)
        shadow_path = shadow.activate(args.shadow_model, datetime.now().strftime('%Y-%m-%d_%H%M%S'))
        logger.warning(f'Shadow mode active for this run: {args.shadow_model} answers every single-turn '
                       f'remote call too, both with a confidence line; pairs go to {shadow_path}')

    for local_model in dict.fromkeys(model_roles.model_for(task) for task in switched_tasks
                                     if model_roles.side_of(task) == model_roles.SIDE_LOCAL):
        from agentic_job_search.triage import preflight_local_model
        if problem := await preflight_local_model(local_model):
            logger.error(f'--local {args.local}: {local_model} rejected before the run: {problem}')
            console.print(f'[red]--local {args.local}: {local_model}: {problem}[/red]')
            sys.exit(1)
    model_roles.log_model_roles()

    if not interactive and not JOB_REQUIREMENTS_PATH.exists():
        console.print('[red]Error: JOB_REQUIREMENTS.md not found. Non-interactive mode requires it.[/red]')
        sys.exit(1)

    # Release on every exit path — a lock left behind by a crash would block the next run
    # until someone noticed the stale file (read_run_lock also treats a dead PID as stale).
    awake = system_sleep.hold_awake()
    sleep_watch = asyncio.create_task(system_sleep.watch_for_sleep())
    try:
        load_processed_jobs()
        await tools_module.categorize_save_dir_pdfs()
        await tools_module.ingest_save_dir_applied_pdfs()
        await tools_module.load_applied_jobs()
        applied_stats: dict = {}
        await tools_module.build_applied_organizations(
            applied_stats, lambda slug, company: read_applied_company_page(slug, company, applied_stats),
            lambda url, job_id, company: read_recommended_job_company_slug(url, job_id, company, applied_stats))
        if applied_stats.get('cost'):
            logger.info(f"Applied organizations: built this run for ${applied_stats['cost']:.4f}")

        if args.job_ids:
            await run_job_ids_replay(args.job_ids, browser_mode=args.browser)
        elif interactive:
            options = ClaudeAgentOptions(
                setting_sources=[],
                strict_mcp_config=True,
                skills=[],
                system_prompt=build_system_prompt(interactive=True),
                mcp_servers={
                    'playwright': {
                        'type': 'stdio',
                        'command': 'npx',
                        'args': [
                            '--yes',
                            PLAYWRIGHT_MCP_PACKAGE,
                            '--user-data-dir', str(BROWSER_PROFILE_DIR),
                            '--output-dir', str(PLAYWRIGHT_OUTPUT_DIR),
                        ],
                    },
                    'job_search': make_job_search_server(interactive=True),
                },
                permission_mode='acceptEdits',
                cwd=str(PROJECT_DIR),
            )
            async with ClaudeSDKClient(options) as client:
                await run_interactive(client)
        else:
            await run_non_interactive(
                browser_mode=args.browser, audit=args.audit, audit_opus=args.audit_opus,
                job_audit_enabled=JOB_AUDIT_ENABLED and not args.no_job_audit, job_audit_job_id=args.job_audit,
            )
    except BaseException as ex:
        # Without this the cause of a dead run reached only the terminal. On 2026-09-21 the log just
        # stopped at "Released run lock", with no hint that cleanup had raised ProcessLookupError.
        logger.exception(f'Run aborted by {type(ex).__name__}: {ex}')
        raise
    finally:
        try:
            await shadow.finish()
        except Exception as ex:
            logger.error(f'Shadow: finishing the shadow queue failed; unanswered calls are not recorded: '
                         f'{unwrap_exception(ex)}')
        sleep_watch.cancel()
        system_sleep.release_awake(awake)
        tools_module.release_run_lock()


def cli() -> None:
    asyncio.run(main())
