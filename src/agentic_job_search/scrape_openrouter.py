"""Stage 1b scraper driven by an OpenRouter function-calling loop instead of the Claude Agent SDK.

Why this exists: Stage 1b reached 86.9% of total run cost ($48.24 of $55.52 over ten runs, peaking
at $10.06). Cost is `sum over turns of context_size`, and ~90% of it was cache traffic. A flash-tier
model with implicit caching prices the same traffic ~9x cheaper -- measured, not projected.

Two design rules hold this file together, both learned the hard way (see AGENTS.md):

1. **The model chooses ACTIONS; code moves DATA.** No tool here accepts a page or job payload. A
   model relaying data cannot distinguish copying from producing, so when it has none it emits a
   plausible object rather than failing. Removing the argument removes the opportunity.
2. **Nothing in the job results list is ever clicked.** Enforced in `_guard_call` below, not merely
   prompted -- the accessibility tree disguises each card's Dismiss button as the card itself, and
   that already destroyed three real jobs.
"""
import asyncio
import contextlib
import json
import logging
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from utils_tools_n_agents_common.mcp_client import call_mcp_tool
from utils_tools_n_agents_common.models import route_for

import agentic_job_search.config as _config
from agentic_job_search import tools_generic
from agentic_job_search.config import (
    FIND_CAPTURE_MAX_FILES,
    LLM_LOCAL_MCP_URL,
    LLM_LOCAL_PURPOSE_SCRAPER,
    LLM_LOCAL_SERVICE_NAME,
    LLM_MCP_CALL_TIMEOUT_SECONDS,
    LLM_OPENROUTER_MCP_URL,
    LOCAL_LLM_TEMPERATURE,
    OPENROUTER_TOOL_DESCRIPTION_MAX_CHARS,
    SCRAPER_CACHED_PROMPT_SHARE,
    SCRAPER_COMPLETION_TOKENS_PER_PROMPT_TOKEN,
    SCRAPER_DISALLOWED_BROWSER_TOOLS,
    SCRAPER_DROP_SLOWEST_SHARE,
    SCRAPER_ELIDED_RESULT_HEAD_CHARS,
    SCRAPER_FIND_RESULT_MAX_CHARS,
    SCRAPER_INTER_ACTION_DELAY_SECONDS,
    SCRAPER_LOCAL_CHARS_PER_TOKEN,
    SCRAPER_LOCAL_CONTEXT_FULL_SHARE,
    SCRAPER_LOCAL_NUM_CTX,
    SCRAPER_LOCAL_PAGE_RESULTS_KEPT,
    SCRAPER_LOCAL_SLOW_CALL_SECONDS,
    SCRAPER_LOCAL_TOOL_CALL_PARSE_RETRIES,
    SCRAPER_MAX_COMPLETION_TOKENS_PER_ITERATION,
    SCRAPER_MAX_PAGES_PER_SEARCH,
    SCRAPER_MIN_BITS_PER_WEIGHT,
    SCRAPER_NO_TOOL_NUDGES,
    SCRAPER_OPENROUTER_MAX_ITERATIONS,
    SCRAPER_OPENROUTER_PAGE_RESULTS_KEPT,
    SCRAPER_PAGE_2_MAX_SHARED_SHARE,
    SCRAPER_PAGE_2_MIN_NEW_LISTINGS,
    SCRAPER_PAGE_RESULT_MIN_CHARS,
    SCRAPER_PAGE_TURN_WAIT_SECONDS,
    SCRAPER_PROGRESS_LOG_SECONDS,
    SCRAPER_PROVIDER_MAX_SWITCHES,
    SCRAPER_SNAPSHOT_RESULT_MAX_CHARS,
    SCRAPER_STEP_ARG_MAX_CHARS,
    SCRAPER_STUCK_SNAPSHOT_COUNT,
    SCRAPER_TOOL_RESULT_MAX_CHARS,
    SCRAPER_VERBOSE_MIN_ITERATIONS,
    SCRAPER_WHAT_HAPPENED_MAX_CHARS,
    SECONDS_PER_MINUTE,
    UI_BLOCK_SIGNATURES,
)
from agentic_job_search.endpoint_pin import http_status_of, is_rate_limited, price_text, provider_of
from agentic_job_search.model_roles import model_for
from agentic_job_search.preferences import RUN_DIR
from agentic_job_search.snapshot_prune import (
    drop_job_detail_pane,
    drop_snapshot_changes,
    line_of_ref,
    note_pending_selection,
    pending_panel,
    prune_search_snapshot,
    refs_one_character_off,
)
from agentic_job_search.text_budget import format_compact_count, quote_for_error, snippet, truncate_reported
from agentic_job_search.triage import provider_error

logger = logging.getLogger(__name__)

_DIGITS_RE = re.compile(r'\d+')
# What differs between two snapshots of the same page: the refs, and which element has the focus.
_SNAPSHOT_REF_RE = re.compile(r' \[(?:ref=[^\]]+|active)\]')
_NOTE_TARGET_RE = re.compile(r'\(target [^)]+\)')   # the ref in note_pending_selection's line
_YAML_BLOCK_RE = re.compile(r'```yaml\n(.*?)\n```', re.DOTALL)
_FIND_TOOL_NAME = 'browser_find'
_SNAPSHOT_TOOL_NAME = 'browser_snapshot'
_SNAPSHOT_TARGET_ARG = 'target'   # narrows a snapshot to one element (a ref or a CSS selector)
_FILENAME_ARG = 'filename'
# Browser tools that leave the page as it was, so the refs of the last full snapshot stay valid.
# Every other browser tool (click, type, select, key press, navigate, wait) may re-render it.
_REF_PRESERVING_TOOL_NAMES = frozenset({_SNAPSHOT_TOOL_NAME, _FIND_TOOL_NAME, 'browser_evaluate'})
FIND_CAPTURE_DIR = RUN_DIR / 'find_captures'
_CLICK_TOOL_NAME = 'browser_click'
_WAIT_TOOL_NAME = 'browser_wait_for'
_REF_NOT_FOUND_RE = re.compile(r'Ref ([A-Za-z0-9]+) not found')
_CARDLESS_PRUNE_LEVEL = 'cards'   # the mildest SNAPSHOT_PRUNE_LEVELS that keeps no card ref

# Choose Chip Option (2026-11-13): the date filter's radio input is hidden and its rows share hashed
# class names, so the model clicked `input[aria-label="Past week"]` (not visible) or a class
# selector (matched every row) until "Principal AI Engineer" hit the iteration cap with its EU
# search unrun. Code recognises the two errors and names the click that works; the model still
# chooses every action.
# 2026-11-16: also a selector that matched nothing (`button:has([aria-label="Filter by Date posted"])`
# on a chip that is a div, `input[aria-label="Location"]`), and the same for browser_type.
_HINTED_TOOL_NAMES = frozenset({'browser_click', 'browser_type'})
_SELECTOR_ERRORS = (
    'element is not visible',         # the radio input under an option row is hidden
    'strict mode violation',          # a shared hashed class matched every row
    'does not match any elements',    # a guessed tag or aria-label the page does not have
)
CLICK_FAILURE_HINT = (
    '\nHint: that selector matched a hidden element, several elements, or none. Take a fresh full '
    'snapshot and use the bare ref it shows for the element (for an option, the ref of its own line). '
    'Do not guess another selector. An option is clicked once, then "Show results": a panel may not '
    'show which option is selected.')


def click_failure_hint(tool_name: str, error_text: str) -> str:
    '''CLICK_FAILURE_HINT for a click or type whose selector matched a hidden element, several or none, else ''.'''
    if tool_name in _HINTED_TOOL_NAMES and any(error in error_text for error in _SELECTOR_ERRORS):
        return CLICK_FAILURE_HINT
    return ''


def near_ref_hint(error_text: str, page: str) -> str:
    '''For a ref the page does not have: the refs one character off it, with their lines; else ''.

    On 2026-11-30 qwen3.6:35b-mlx (Ollama MLX) sent f28e2831 for f38e2831. The model still chooses.
    Result cards are left out whatever SCRAPER_SNAPSHOT_PRUNE_LEVEL is: nothing in the job results
    list is ever offered as a click.
    '''
    missing = _REF_NOT_FOUND_RE.search(error_text)
    if not missing or not page:
        return ''
    cardless = prune_search_snapshot(page, _CARDLESS_PRUNE_LEVEL, 'page searched for a near ref')
    near = refs_one_character_off(cardless, missing.group(1))
    if not near:
        return ''
    named = '; '.join(f'{ref} ({line_of_ref(cardless, ref)})' for ref in near)
    return (f'\nHint: {missing.group(1)} is not on the newest snapshot. Refs there that differ from it by one '
            f'character: {named}. If one of these is the element you meant, use it exactly as written.')


def _capture_oversized_find(out: str, query: str | None) -> None:
    '''TEMPORARY: save a large raw browser_find result for inspection (see FIND_CAPTURE_MAX_FILES).'''
    if len(out) <= SCRAPER_TOOL_RESULT_MAX_CHARS:
        return
    FIND_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(FIND_CAPTURE_DIR.glob('*.txt'))) >= FIND_CAPTURE_MAX_FILES:
        return
    path = FIND_CAPTURE_DIR / f'{datetime.now():%Y-%m-%d_%H%M%S}.txt'
    path.write_text(out, encoding='utf-8')
    try:
        shown = path.relative_to(RUN_DIR.parent)     # run_dir/find_captures/…, not the absolute path
    except ValueError:
        shown = path                                 # only if the capture dir was relocated
    logger.info(f'Stage 1b: saved a {round(len(out) / 1000)}k char query: {query!r} to {shown}')
_FINISH_REASON_STOP = 'stop'


def _result_cap(tool_name: str) -> int:
    '''The char budget for one tool result.

    browser_find returns only matches, and a snapshot arrives with its job detail pane removed and
    must keep every result card, so both get more room than the shared cap.
    '''
    if tool_name == _FIND_TOOL_NAME:
        return SCRAPER_FIND_RESULT_MAX_CHARS
    if tool_name == _SNAPSHOT_TOOL_NAME:
        return SCRAPER_SNAPSHOT_RESULT_MAX_CHARS
    return SCRAPER_TOOL_RESULT_MAX_CHARS

# A @playwright/mcp error is Markdown: an `### Error` section, then `### Page` (URL, title, console
# count) and `### Events` (a console-log path). The model is handed all of it; the log keeps the
# error itself, since the rest doubled a one-line failure to eight lines on 2026-10-14.
_PLAYWRIGHT_SECTION_RE = re.compile(r'### (\w+)[ \t]*$', re.MULTILINE)


def browser_error_for_log(error: object) -> str:
    '''One line for the log: the `### Error` section of a browser-tool error, its other sections named.'''
    text = str(error)
    headers = list(_PLAYWRIGHT_SECTION_RE.finditer(text))
    if not headers:
        return ' '.join(text.split())
    kept, dropped = [text[:headers[0].start()]], []
    for header, following in zip(headers, [*headers[1:], None], strict=True):
        body = text[header.end():following.start() if following else len(text)]
        if header[1] == 'Error':
            kept.append(body)
        else:
            dropped.append(header[1])
    line = ' '.join(' '.join(kept).split())
    return f'{line} [{", ".join(dropped)} section(s) not shown]' if dropped else line


# requests words a dropped connection as a tuple repr wrapping the OS error:
# "('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))".
_WRAPPED_OS_ERROR_RE = re.compile(r"^\(.*?\b(\w+Error)\(\d+, '([^']*)'\)\)*$", re.DOTALL)


def compact_error(error: object) -> str:
    '''"ConnectionResetError: Connection reset by peer" for a wrapped OS error; else a snippet.'''
    text = str(error)
    if match := _WRAPPED_OS_ERROR_RE.match(text.strip()):
        return f'{match[1]}: {match[2]}'
    return snippet(text)


# Gateway/server errors worth one retry of the same chat call. Deliberately disjoint from
# PROVIDER_UNAVAILABLE_STATUSES (401/402/403/429): those break every query and must abort at once.
TRANSIENT_HTTP_STATUSES = frozenset({500, 502, 503, 504})
TRANSIENT_RETRY_DELAY_SECONDS = 5
# How utils_tools_n_agents_common.mcp_client words a call that outran its timeout; it raises a plain
# RuntimeError, so the wording is the only thing that tells a timeout from any other failure.
MCP_TIMEOUT_MARKER = 'timed out after'
# Sent when the model answers with text alone before recording anything (SCRAPER_NO_TOOL_NUDGES).
NO_TOOL_NUDGE = (
    'You replied without calling a tool, and no listings have been recorded for this query yet. '
    'Describing a step does not perform it. Continue now by calling the tools, as instructed. '
    'If something is missing, unreadable, or blocking you, call report_problem instead and stop.'
)
# Failures that belong to the ACCOUNT (auth, credits), not to the endpoint serving the call: moving
# to another provider cannot help, so these still abort the OpenRouter scraper at once. A 429 is
# not among them once an endpoint is pinned with fallbacks off — it is that provider's rate limit.
ACCOUNT_LEVEL_HTTP_STATUSES = frozenset({401, 402, 403})
PER_MILLION = 1_000_000


def parse_chat_reply(raw: str, query: str) -> dict:
    '''The OpenRouter MCP server's `chat` reply as a dict. Raises, naming the query and quoting the reply.'''
    try:
        data = json.loads(raw)
    except ValueError as ex:
        raise ValueError(f'OpenRouter chat reply for query {query!r} is not JSON ({ex}): '
                         f'{quote_for_error(raw, "OpenRouter chat reply")!r}') from ex
    if not isinstance(data, dict):
        raise ValueError(f'OpenRouter chat reply for query {query!r} is not an object '
                         f'({type(data).__name__}): {quote_for_error(raw, "OpenRouter chat reply")!r}')
    return data


# The route a local scraper model takes (models.route_for); the loop below serves it and 'openrouter'.
LOCAL_ROUTE = 'ollama'
# The provider a local reply names, as an OpenRouter reply names its endpoint's provider.
LOCAL_PROVIDER = _config.LLM_LOCAL_PROVIDER
# Names that route 'ollama' but reach the mlx sidecar, which has no tool calling (tools_llm_local refuses).
_SIDECAR_PREFIXES = ('mlx-lm-server:', 'mtplx:')


class ScraperContextOverflowError(RuntimeError):
    '''A local scraper conversation outgrew SCRAPER_LOCAL_NUM_CTX: stopped, never sent to be cut silently.'''


def scraper_model_problem(model: str) -> str | None:
    '''None when the function-calling loop can drive `model`, otherwise why it cannot.'''
    if model.startswith(_SIDECAR_PREFIXES):
        return (f'{model!r} is an mlx sidecar model, and the sidecar has no tool calling; '
                'use an Ollama tag')
    if route_for(model) not in ('openrouter', LOCAL_ROUTE):
        return (f'{model!r} routes {route_for(model)!r}; the scraper loop takes an OpenRouter id '
                'or a local Ollama tag (an Anthropic name is the MODEL_NAME_SCRAPER rollback in config.py)')
    return None


def ollama_messages(messages: list[dict]) -> list[dict]:
    '''The loop's OpenAI-shaped conversation in the shape Ollama's /api/chat takes.

    Ollama wants a tool call's arguments as an object, not a JSON string, and names the tool on a
    tool result instead of a call id. Arguments that are not a JSON object (the loop already told
    the model they were invalid) are carried under `_unparsed_arguments`, so the model's own text is
    neither dropped nor replaced.
    '''
    names_by_call_id: dict[str, str] = {}
    out: list[dict] = []
    for message in messages:
        role = message.get('role')
        if role == 'assistant' and message.get('tool_calls'):
            calls = []
            for call in message['tool_calls']:
                function = call.get('function') or {}
                raw = function.get('arguments')
                if isinstance(raw, str):
                    try:
                        arguments = json.loads(raw or '{}')
                    except json.JSONDecodeError:
                        arguments = {'_unparsed_arguments': raw}
                else:
                    arguments = raw or {}
                if not isinstance(arguments, dict):
                    arguments = {'_unparsed_arguments': raw}
                names_by_call_id[str(call.get('id', ''))] = str(function.get('name', ''))
                calls.append({'function': {'name': function.get('name', ''), 'arguments': arguments}})
            out.append({'role': 'assistant', 'content': message.get('content') or '', 'tool_calls': calls})
        elif role == 'tool':
            out.append({'role': 'tool', 'content': message.get('content') or '',
                        'tool_name': names_by_call_id.get(str(message.get('tool_call_id', '')), '')})
        else:
            out.append({'role': role, 'content': message.get('content') or ''})
    return out


def estimated_prompt_tokens(messages: list[dict], tools: list[dict]) -> int:
    '''A deliberately high token estimate of a prompt (see SCRAPER_LOCAL_CHARS_PER_TOKEN).'''
    chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
    return int(chars / SCRAPER_LOCAL_CHARS_PER_TOKEN)


def local_reply_as_chat_reply(raw: str, model: str, query: str, call_id_prefix: str) -> dict:
    '''tools_llm_local's chat reply (Ollama's shape) in the shape the loop reads from OpenRouter's.

    Tool calls get ids here (`call_id_prefix` + index) because Ollama's carry none, and arguments go
    back to a JSON string. Raises with the whole reply quoted when it is not a usable chat reply.
    '''
    where = f'local chat reply ({model}) for query {query!r}'
    try:
        data = json.loads(raw)
    except ValueError as ex:
        raise ValueError(f'{where} is not JSON ({ex}): {quote_for_error(raw, where)!r}') from ex
    if not isinstance(data, dict):
        raise ValueError(f'{where} is not an object ({type(data).__name__}): {quote_for_error(raw, where)!r}')
    if data.get('error') or data.get('ok') is False:
        raise RuntimeError(f'{where} reported an error: {quote_for_error(raw, where)!r}')
    message = data.get('message')
    if not isinstance(message, dict):
        raise ValueError(f'{where} has no message object: {quote_for_error(raw, where)!r}')
    tool_calls = []
    for index, call in enumerate(message.get('tool_calls') or []):
        function = call.get('function') if isinstance(call, dict) else None
        if not isinstance(function, dict) or not function.get('name'):
            raise ValueError(f'{where} has a tool call with no function name (#{index}): '
                             f'{quote_for_error(raw, where)!r}')
        arguments = function.get('arguments')
        tool_calls.append({
            'id': str(call.get('id') or f'{call_id_prefix}{index}'), 'type': 'function',
            'function': {'name': function['name'],
                         'arguments': arguments if isinstance(arguments, str)
                         else json.dumps(arguments or {}, ensure_ascii=False)},
        })
    return {
        'ok': True,
        'content': message.get('content') or None,
        'tool_calls': tool_calls or None,
        'finish_reason': data.get('done_reason'),
        # prompt_eval_count is the whole prompt, its reused prefix included (measured 2026-11-25);
        # the reused part is prompt_eval_cached_count, reported as OpenRouter reports cached tokens.
        'usage': {'prompt_tokens': data.get('prompt_eval_count') or 0,
                  'completion_tokens': data.get('eval_count') or 0,
                  'prompt_tokens_details': {'cached_tokens': data.get('prompt_eval_cached_count') or 0}},
        'cost_usd': 0.0,
        'provider': LOCAL_PROVIDER,
        'notices': data.get('notices') or [],
    }


# Starts every stub left in place of an elided page result; a message starting with it is not elided again.
ELIDED_RESULT_MARKER = '[Elided from the conversation:'
# A tool-call parse failure as Ollama words it (HTTP 500 body), retried by ScrapeSession._chat_local.
OLLAMA_TOOL_CALL_PARSE_ERROR = 'error parsing tool call'
TOOL_CALL_PARSE_RETRY_NOTE = (
    'Your last reply could not be read as a tool call: text was written into the call itself '
    '(Ollama: {error}). Reply again with exactly one tool call whose arguments are a single JSON '
    'object, with no other text inside the call.')


def page_results_kept_for(model: str) -> int | None:
    '''How many page results a scraper conversation on `model` keeps whole; None keeps all.'''
    return SCRAPER_LOCAL_PAGE_RESULTS_KEPT if route_for(model) == LOCAL_ROUTE else SCRAPER_OPENROUTER_PAGE_RESULTS_KEPT


def elide_superseded_page_results(messages: list[dict], keep: int) -> list[tuple[int, str, int, int]]:
    '''Replace every browser page result but the newest `keep` with a stub.

    Returns (message index, tool name, chars before, chars of the stub) for each result replaced.

    A page result is a browser-tool result (not one of LOCAL_TOOL_NAMES, whose short replies carry
    the loop's own guidance) of at least SCRAPER_PAGE_RESULT_MIN_CHARS. The stub keeps the result's
    start (SCRAPER_ELIDED_RESULT_HEAD_CHARS: the URL and title lead it), its size, and tells the
    model the refs in it are stale, so nothing is cut without the model being told. Mutates
    `messages` in place: an elided message stays elided, so the prompt prefix before it is stable
    from then on, which is what lets Ollama reuse it.
    '''
    names_by_call_id = {str(call.get('id', '')): str((call.get('function') or {}).get('name', ''))
                        for message in messages if message.get('role') == 'assistant'
                        for call in message.get('tool_calls') or []}
    page_results = [index for index, message in enumerate(messages)
                    if message.get('role') == 'tool'
                    and names_by_call_id.get(str(message.get('tool_call_id', ''))) not in LOCAL_TOOL_NAMES
                    and len(message.get('content') or '') >= SCRAPER_PAGE_RESULT_MIN_CHARS
                    and not str(message.get('content')).startswith(ELIDED_RESULT_MARKER)]
    elided = []
    for index in page_results[:max(len(page_results) - keep, 0)]:
        content = str(messages[index]['content'])
        name = names_by_call_id.get(str(messages[index].get('tool_call_id', '')), 'browser tool')
        messages[index]['content'] = (
            f'{ELIDED_RESULT_MARKER} this {name} result ({len(content):,} chars) was replaced by this note '
            f'because a later page read supersedes it; every ref in it is stale. It began: '
            f'{content[:SCRAPER_ELIDED_RESULT_HEAD_CHARS]!r} … Call browser_snapshot to see the page as it is now.]')
        elided.append((index, name, len(content), len(messages[index]['content'])))
    return elided


def min_bits_for(model: str) -> int:
    '''The lowest bits-per-weight the scraper accepts for this model. Raises when it has no entry.'''
    try:
        return SCRAPER_MIN_BITS_PER_WEIGHT[model]
    except KeyError as ex:
        raise KeyError(
            f'Scraper model {model!r} has no entry in SCRAPER_MIN_BITS_PER_WEIGHT (config.py), which has '
            f'entries for {sorted(SCRAPER_MIN_BITS_PER_WEIGHT)}. Add the lowest precision this model '
            f'is acceptable at before running it: without one, the endpoint list could fall to a '
            f'4-bit quantization no one chose.'
        ) from ex


@dataclass
class ProviderPin:
    """The one OpenRouter endpoint every scraper call of this run is served on.

    Chosen once per run by effective price, then passed as chat(provider=...) with fallbacks off,
    so each query's prompt cache stays on one provider and the bill cannot drift to a provider
    charging 40x more for cache reads. `tag` None means unpinned: the old behaviour.
    """
    model: str
    tag: str | None = None
    quantization: str | None = None
    estimate_per_million: float | None = None
    failed: list[str] = field(default_factory=list)
    # A 429 is the provider's limit, shared by all its endpoints (see endpoint_pin.is_rate_limited).
    rate_limited_providers: set[str] = field(default_factory=set)
    # A first 429 sidelines its provider for the rest of that query only (2026-11-09): on 2026-11-07
    # one 429 from morph/fp8 in the first query kept all six on baidu/fp8 at ~1.7x the price, and
    # scraping cost $0.27 instead of ~$0.09. Provider -> the endpoint tags it failed with, which
    # start_query takes back out of `failed`. A provider let back that answers 429 again stays out.
    sidelined_for_query: dict[str, list[str]] = field(default_factory=dict)
    let_back: set[str] = field(default_factory=set)
    switches: int = 0

    async def choose(self, announce: bool = True) -> bool:
        '''Pin the cheapest usable endpoint not yet failed. Raises when the ranking fails.'''
        raw = await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'rank_providers', {
            'model': self.model,
            'min_bits': min_bits_for(self.model),
            'cached_prompt_share': SCRAPER_CACHED_PROMPT_SHARE,
            'completion_tokens_per_prompt_token': SCRAPER_COMPLETION_TOKENS_PER_PROMPT_TOKEN,
            'drop_slowest_share': SCRAPER_DROP_SLOWEST_SHARE,
            'exclude': self.failed,
        }, timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
        try:
            ranking = json.loads(raw)
        except ValueError as ex:
            raise ValueError(f'rank_providers reply for {self.model} is not JSON ({ex}): '
                             f'{quote_for_error(raw, "rank_providers reply")!r}') from ex
        if not isinstance(ranking, dict):
            raise ValueError(f'rank_providers reply for {self.model} is {type(ranking).__name__}, '
                             f'expected an object: {quote_for_error(raw, "rank_providers reply")!r}')
        if not ranking.get('ok'):
            raise RuntimeError(f'rank_providers failed for {self.model}: {ranking.get("error") or snippet(raw)}')
        # The tool server owns the ranking rule; the pin only walks the list it returns. Each entry
        # carries the price the server ranked it by, so the estimate and the order cannot disagree.
        ranked = [(e['effective_price_per_million'], e) for e in ranking.get('ranked') or []
                  if provider_of(e['tag']) not in self.rate_limited_providers]
        if not ranked:
            self.tag, self.quantization, self.estimate_per_million = None, None, None
            return False
        self.estimate_per_million, best = ranked[0]
        self.tag, self.quantization = best['tag'], best.get('quantization')
        runners_up = [f"{e['tag']} {price_text(price)}" for price, e in ranked[1:]]
        # A re-choose after a failure is announced by switch()'s own WARNING, which names the new
        # endpoint and its estimate; the pin line beside it said the same thing again.
        logger.log(
            logging.INFO if announce else logging.DEBUG,
            f'Stage 1b: pinned {self.model} to {self.tag} — est. {price_text(self.estimate_per_million)} prompt '
            f'tokens at the scraper\'s token mix (next: {runners_up[0] if runners_up else "none"})'
        )
        logger.debug(f'Stage 1b: all ranked endpoints after {self.tag}: {", ".join(runners_up) or "none"}')
        return True

    async def switch(self, error: str, query: str) -> bool:
        '''After a failure on the pinned endpoint, move to the next-cheapest. False when none is left.'''
        if self.tag is None:
            return False
        failed_tag = self.tag
        self.failed.append(failed_tag)
        scope = 'for the rest of the run'
        if is_rate_limited(error):
            provider = provider_of(failed_tag)
            self.rate_limited_providers.add(provider)
            if provider not in self.let_back:
                self.sidelined_for_query.setdefault(provider, []).append(failed_tag)
                scope = 'for the rest of this query'
        if self.switches >= SCRAPER_PROVIDER_MAX_SWITCHES:
            logger.warning(f'Stage 1b: {failed_tag} failed and the {SCRAPER_PROVIDER_MAX_SWITCHES}-switch '
                           f'cap is used up: {compact_error(error)}')
            return False
        self.switches += 1
        try:
            chose = await self.choose(announce=False)
        except Exception as ex:
            logger.warning(f'Stage 1b: could not re-choose a provider after {failed_tag} failed: '
                           f'{type(ex).__name__}: {ex}')
            return False
        if not chose:
            logger.warning(f'Stage 1b: {failed_tag} failed and no other usable endpoint is left: {compact_error(error)}')
            return False
        detail = (f'{failed_tag} failed ({compact_error(error)}); switched to {self.tag} '
                  f'(est. {price_text(self.estimate_per_million)}) {scope}')
        logger.warning(f'Stage 1b: {detail}')
        tools_generic._ui_alerts.append({'kind': 'provider_switch', 'query': query, 'region': '(all)', 'detail': detail,
                                         'from': failed_tag, 'to': self.tag, 'reason': compact_error(error)})
        return True


    async def start_query(self) -> None:
        '''At the start of a query, let back the providers a first 429 sidelined, and re-pin the cheapest.

        A query starts a fresh conversation, so moving endpoints here loses no prompt cache. When the
        ranking fails or finds nothing, the current endpoint is kept.
        '''
        if not self.sidelined_for_query:
            return
        returning = sorted(self.sidelined_for_query)
        released = {tag for tags in self.sidelined_for_query.values() for tag in tags}
        self.failed = [tag for tag in self.failed if tag not in released]
        self.rate_limited_providers.difference_update(returning)
        self.let_back.update(returning)
        self.sidelined_for_query.clear()
        previous = (self.tag, self.quantization, self.estimate_per_million)
        try:
            chose = await self.choose(announce=False)
        except Exception as ex:
            logger.warning(f'Stage 1b: could not re-rank after letting {", ".join(returning)} back from a 429; '
                           f'staying on {previous[0]}: {type(ex).__name__}: {ex}')
            return
        if not chose:
            self.tag, self.quantization, self.estimate_per_million = previous
            logger.warning(f'Stage 1b: no usable endpoint after letting {", ".join(returning)} back from a 429; '
                           f'staying on {previous[0]}')
            return
        logger.info(f'Stage 1b: {", ".join(returning)} let back after a 429 in an earlier query; pinned {self.tag} '
                    f'(est. {price_text(self.estimate_per_million)}'
                    + (f', was {previous[0]})' if self.tag != previous[0] else ', unchanged)'))


async def pin_scraper_provider(model: str) -> ProviderPin:
    """Choose this run's scraper endpoint. A failure to choose is logged and leaves the run unpinned."""
    pin = ProviderPin(model)
    # Outside the try below: a model with no precision floor is a configuration error to fix,
    # not a provider hiccup to run unpinned through.
    min_bits_for(model)
    try:
        if not await pin.choose():
            logger.warning(f'Stage 1b: no usable endpoint to pin {model} to — running unpinned')
    except Exception as ex:
        logger.warning(f'Stage 1b: could not choose a provider for {model} ({type(ex).__name__}: {ex}) — '
                       f"running unpinned, so the provider and its price are OpenRouter's choice")
        tools_generic._ui_alerts.append({
            'kind': 'provider_unpinned', 'query': '(all)', 'region': '(all)', 'detail': f'{type(ex).__name__}: {ex}'})
    return pin

# Substrings that mean a click would land inside the results list. `Dismiss` is the dangerous one:
# it is the only real <button> in a card and removes the job from the user's feed permanently.
# The pagination footer's page-2 button as @playwright/mcp writes it in a snapshot:
# `- button "Page 2" [ref=f38e4026] [cursor=pointer]:` (run_dir/replay_corpus, 2026-11-30).
PAGE_TWO_BUTTON_RE = re.compile(r'^\s*- button "Page 2" \[ref=(?P<ref>[\w-]+)\]', re.MULTILINE)
FORBIDDEN_CLICK_SUBSTRINGS = ('job-card-component-ref', 'SearchResultsMainContent', 'Dismiss')
# @playwright/mcp 0.0.84 lets `target` be a JavaScript/Python/Java/C# locator ("getByRole('link',
# {name: ...})"), which names a node by its text and so passes every substring above. Only the
# forms 0.0.83 accepted -- a snapshot ref or a CSS selector -- may be clicked (2026-11-06).
LOCATOR_TARGET_RE = re.compile(r'\b(?:get_?by_?\w+|locator|frame_?locator|nth)\s*\(|\bBy\.\w+\(|\bpage\.', re.IGNORECASE)

# Tools the model may call that are ours rather than the browser's. Every parameter is a DECISION;
# none carries page or job data. Adding one that does reintroduces the fabrication failure mode and
# is guarded by a unit test.
LOCAL_TOOL_DEFS: list[dict] = [
    {'type': 'function', 'function': {
        'name': 'run_ui_contract',
        'description': (
            'Check that the current results page is sound, and report it. Takes NO page data: the '
            'system runs the exact contract JavaScript, reads the result and judges it. Returns '
            '"ok ..." or an instruction telling you what to do. Call this before harvesting.'),
        'parameters': {'type': 'object', 'properties': {
            'region': {'type': 'string', 'description': 'Which configured region this search is for'},
        }, 'required': ['region'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'harvest_listings',
        'description': (
            'Harvest every job card on the current results page. Takes NO arguments. The system runs '
            'the exact harvest JavaScript and KEEPS the listings; you get back only a count. You '
            'never handle job data.'),
        'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'record_listings',
        'description': (
            'Record everything the most recent harvest_listings call returned. Takes NO arguments: '
            'the system records from its own copy. Deduplication, the age check, the already-applied '
            'blocklist, title screening and queueing all happen in code. Call harvest_listings first.'),
        'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'open_next_results_page',
        'description': (
            'Open page 2 of the current search, ONLY when record_listings asks you to. Takes NO '
            'arguments: the system finds the "Page 2" button of the pagination footer below the results '
            'and clicks it once. Then call harvest_listings and record_listings. Never click the page '
            'buttons yourself.'),
        'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'report_problem',
        'description': (
            'Say that you cannot proceed, and why. Use this whenever you do not have real data: a '
            'call failed, a result was missing or unreadable, the page is not what you expected, or '
            'you hit a challenge or verification page. Stopping and saying so is a SUCCESSFUL '
            'outcome. Never guess or reconstruct something you did not actually see.'),
        'parameters': {'type': 'object', 'properties': {
            'what_happened': {'type': 'string'},
        }, 'required': ['what_happened'], 'additionalProperties': False}}},
]

LOCAL_TOOL_NAMES = {t['function']['name'] for t in LOCAL_TOOL_DEFS}


def _guard_call(name: str, args: dict) -> str | None:
    '''Refuse anything that would touch the job results list. Returns a refusal, or None to allow.

    Code-enforced rather than prompted: to the model a card and its Dismiss button are the same
    node, so wording cannot prevent this (AGENTS.md, Account safety).
    '''
    if name in ('browser_click', 'browser_hover') and LOCATOR_TARGET_RE.search(str(args.get('target', ''))):
        logger.error(f"Stage 1b: REFUSED {name} with a locator target {args.get('target')!r}")
        return ('REFUSED: target must be a snapshot ref (e.g. e1202) or a CSS selector, not a locator '
                'expression. Take a snapshot and pass the ref of a filter chip above the results.')
    if name in ('browser_click', 'browser_hover'):
        blob = ' '.join(str(args.get(k, '')) for k in ('target', 'element', 'ref', 'selector'))
        for bad in FORBIDDEN_CLICK_SUBSTRINGS:
            if bad.lower() in blob.lower():
                logger.error(f'Stage 1b: REFUSED {name} naming {bad!r} — that is inside the results list')
                tools_generic._ui_alerts.append({
                    'kind': 'blocked_click', 'query': tools_generic._current_query or '',
                    'region': tools_generic._current_region or '',
                    'detail': f'refused {name} naming {bad!r} (results-list click)'})
                return (f'REFUSED: "{bad}" is inside the job results list. Clicking a result card hits '
                        'its Dismiss button and permanently destroys a real job. Filter chips are ABOVE '
                        'the results — click those, or use harvest_listings to read the list.')
    if name == 'browser_evaluate':
        body = str(args.get('function', ''))
        if '.click(' in body or 'dispatchEvent' in body:
            logger.error(f'Stage 1b: REFUSED browser_evaluate that drives the page, for query '
                         f'{tools_generic._current_query!r}: {snippet(body)}')
            return 'REFUSED: JavaScript may read the page, never drive it. No .click() or dispatchEvent.'
    return None


def _schema_without_filename(schema: dict | None) -> dict:
    '''A tool's input schema with no `filename` property, so the model is never offered it.'''
    schema = dict(schema or {'type': 'object', 'properties': {}})
    if isinstance(schema.get('properties'), dict) and _FILENAME_ARG in schema['properties']:
        schema['properties'] = {k: v for k, v in schema['properties'].items() if k != _FILENAME_ARG}
    if isinstance(schema.get('required'), list):
        schema['required'] = [k for k in schema['required'] if k != _FILENAME_ARG]
    return schema


def browser_tool_defs(mcp_tools: list[dict]) -> list[dict]:
    """Convert the Playwright server's own schemas (mcp_client.list_tools dicts:
    name / description / inputSchema) into OpenAI-style function definitions.

    `filename` is taken out of every schema (2026-11-12). It diverts a result to disk, so run()
    already drops it from every call, but the model kept offering it: 43 times in one run, each a
    WARNING burying the ones that matter. Not offered, it is not sent; the drop stays as backstop.
    """
    disallowed = {t.replace('mcp__playwright__', '') for t in SCRAPER_DISALLOWED_BROWSER_TOOLS}
    return [
        {'type': 'function', 'function': {
            'name': t['name'],
            'description': truncate_reported(
                t['description'] or '', OPENROUTER_TOOL_DESCRIPTION_MAX_CHARS,
                f"description of browser tool {t['name']}"),
            'parameters': _schema_without_filename(t['inputSchema'])}}
        for t in mcp_tools if t['name'] not in disallowed
    ]


def parse_evaluate_result(raw: str) -> dict | None:
    '''Pull the object out of a browser_evaluate response.

    playwright-mcp answers with a `### Result` section followed by `### Ran Playwright code`, and
    that trailing block ECHOES THE SCRIPT, braces included. Scanning to the last `}` therefore runs
    past the JSON into the echoed source -- which silently returned None on every real harvest while
    passing against hand-written fixtures. Isolate the Result section, then take the outermost
    balanced object.
    '''
    body = raw
    if '### Ran Playwright code' in body:
        body = body.split('### Ran Playwright code', 1)[0]
    if '### Result' in body:
        body = body.split('### Result', 1)[1]
    start = body.find('{')
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(body)):
        ch = body[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(body[start:i + 1])
                except Exception as ex:
                    logger.warning(f'Stage 1b: evaluate result did not parse as JSON: {ex}')
                    return None
    return None


def _step_detail(args: dict) -> str:
    '''The argument that says what a browser call acted on, for a log line.'''
    detail = next((str(args[key]) for key in ('element', 'url', 'text', 'query', 'target') if args.get(key)), '')
    return snippet(detail, SCRAPER_STEP_ARG_MAX_CHARS) if detail else ''


# Verify Source Reference: exempt — the scraper model takes decisions only; every listing it harvests is read by code.
class ScrapeSession:
    """One query's scraping run: holds the browser, the harvest, and the conversation.

    The harvest lives HERE, in code. It is handed to `do_record_listings` directly and never passes
    through the model in either direction.
    """

    def __init__(self, browser_call: Callable, query: str, model: str | None = None,
                 provider_pin: ProviderPin | None = None):
        self._browser = browser_call
        self.query = query
        self.model = model or model_for('scraper')
        self.pin = provider_pin
        self.served_by: set[str] = set()
        self._harvest: list[dict] | None = None
        self.region = ''
        self.problems: list[str] = []
        self.blocked = False
        self.records = 0          # completed record_listings calls
        self.nudges = 0
        self._notice_kinds_logged: set[str] = set()   # _log_notices
        # Turns and completion tokens on the endpoint currently pinned, for _drop_verbose_endpoint.
        self._endpoint_turns = 0
        self._endpoint_completion = 0
        self.iterations = 0
        self.cost = 0.0
        self.usage = {'prompt': 0, 'completion': 0, 'cached': 0}
        self.model_seconds = 0.0   # waiting on the model, apart from the browser and the pacing
        self.elided_results = 0    # page results replaced by a stub (elide_superseded_page_results)
        self.elided_chars = 0      # chars those stubs saved
        self.call_seconds: list[float] = []   # each model call's wait, failed ones included
        self._last_page = ''       # _warn_when_stuck: the newest full snapshot without its refs...
        self._same_page_count = 0  # ...and how many times in a row it was read
        self._last_step = 'nothing yet'
        self._shown_page = ''      # the newest full snapshot as the model read it
        self._clicked_line = ''    # line_of_ref of the last click that worked, see _refuse_repeat_click
        self._started_at = time.monotonic()
        self._last_info_at = self._started_at
        # True until a full snapshot is taken and again after any page-changing browser tool:
        # a snapshot narrowed to a ref is then sent without its target (_call_browser_tool).
        self._refs_stale = True
        self._last_browser_tool = ''
        # Read Results Page 2: which page of the current search is shown, page 1's job ids (to
        # check that page 2 really turned), and whether record_listings asked for page 2.
        self._page = 1
        self._page_one_ids: set[str] = set()
        self._page_two_asked = False

    async def _call_browser_tool(self, name: str, args: dict) -> str:
        '''One browser tool call's result for the model, or its error as text.

        A snapshot of one element (`target`) that fails is answered with a full snapshot instead
        (2026-11-09). Once browser_find was taken away (7b539a3), the model narrowed snapshots to a
        ref from before its last click, which the re-rendered page no longer has: 31 failed calls
        on 2026-11-07, each one an iteration re-sending ~60k prompt tokens only to be told to
        snapshot again. Code takes that snapshot; the model still chooses every action.

        Since 2026-11-11 code does not wait for that failure. The prompt tells the model refs go
        stale after every action, yet it still narrowed to old refs 13 times in one run. Code knows
        when the page may have changed (any tool outside _REF_PRESERVING_TOOL_NAMES since the last
        full snapshot), so such a snapshot is sent whole from the start. The fallback stays for a
        ref that went stale without an action, and its INFO line names the tool before it.
        '''
        if name == _CLICK_TOOL_NAME and (refusal := self._refuse_repeat_click(args)):
            return refusal
        page_if_fresh = '' if self._refs_stale else self._shown_page
        previous_tool = self._last_browser_tool
        self._last_browser_tool = name
        if name not in _REF_PRESERVING_TOOL_NAMES:
            self._last_step = f'{name} {_step_detail(args)}'.rstrip()
        target = args.get(_SNAPSHOT_TARGET_ARG) if name == _SNAPSHOT_TOOL_NAME else None
        if target and self._refs_stale:
            whole_page = {k: v for k, v in args.items() if k != _SNAPSHOT_TARGET_ARG}
            try:
                out = await self._browser(name, whole_page)
            except Exception as ex:
                logger.warning(
                    f'Stage 1b: browser tool {name} failed for query {self.query!r} (args {snippet(whole_page)}, '
                    f'target {target!r} dropped as stale after {previous_tool or "no snapshot yet"}): '
                    f'{type(ex).__name__}: {browser_error_for_log(ex)}'
                )
                return f'ERROR calling {name}: {ex}'
            self._refs_stale = False
            logger.debug(f'Stage 1b: browser_snapshot target {target!r} for query {self.query!r} sent as a '
                         f'full snapshot: the page may have changed since ({previous_tool or "no snapshot yet"})')
            return self._full_snapshot_reply(
                name, target, 'the page may have changed since that ref was shown (an action ran after '
                'the last full snapshot)', out)
        try:
            out = await self._browser(name, args)
        except Exception as ex:
            if name not in _REF_PRESERVING_TOOL_NAMES:
                self._refs_stale = True
            if not target:
                logger.warning(
                    f'Stage 1b: browser tool {name} failed for query {self.query!r} '
                    f'(args {snippet(args)}): {type(ex).__name__}: {browser_error_for_log(ex)}'
                )
                return (f'ERROR calling {name}: {ex}{click_failure_hint(name, str(ex))}'
                        f'{near_ref_hint(str(ex), page_if_fresh)}')
            whole_page = {k: v for k, v in args.items() if k != _SNAPSHOT_TARGET_ARG}
            try:
                out = await self._browser(name, whole_page)
            except Exception as retry_ex:
                logger.warning(
                    f'Stage 1b: browser tool {name} failed for query {self.query!r} (args {snippet(args)}): '
                    f'{type(ex).__name__}: {browser_error_for_log(ex)}; the full snapshot instead failed too: '
                    f'{type(retry_ex).__name__}: {browser_error_for_log(retry_ex)}'
                )
                return f'ERROR calling {name}: {ex}\nA full snapshot (no target) also failed: {retry_ex}'
            self._refs_stale = False
            logger.info(f'Stage 1b: browser_snapshot target {target!r} failed for query {self.query!r} '
                        f'({browser_error_for_log(ex)}) with no page-changing action since the last full '
                        f'snapshot (previous tool: {previous_tool}); returned a full snapshot instead')
            return self._full_snapshot_reply(name, target, f'failed ({browser_error_for_log(ex)})', out)
        if name == _CLICK_TOOL_NAME:
            self._clicked_line = line_of_ref(self._shown_page, str(args.get('target', '')))
        elif name not in _REF_PRESERVING_TOOL_NAMES and name != _WAIT_TOOL_NAME:
            self._clicked_line = ''
        if name not in _REF_PRESERVING_TOOL_NAMES:
            self._refs_stale = True
        elif name == _SNAPSHOT_TOOL_NAME and not target:
            self._refs_stale = False
        if name == _FIND_TOOL_NAME:
            _capture_oversized_find(out, self.query)
        if name in (_SNAPSHOT_TOOL_NAME, _FIND_TOOL_NAME):
            out = self._prune_page(name, out)
        if name == _SNAPSHOT_TOOL_NAME and not target:
            self._shown_page = out
            self._warn_when_stuck(out)
        return out

    def _refuse_repeat_click(self, args: dict) -> str | None:
        '''Refuse Repeated Chip Option: the refusal for clicking again the option just clicked in a panel
        that shows a selection, else None.

        The note alone was not enough: on 2026-11-30 the "AI Architect" search read it five times and
        clicked "Past week" again each time. Nothing is clicked by code. Only the option of the last
        click that worked is refused, only inside the open panel, and only on a fresh snapshot, so
        another option, the chip, "Reset" and the same option after "Show results" stay clickable.
        '''
        if self._refs_stale or not self._clicked_line or not (panel := pending_panel(self._shown_page)):
            return None
        show_results_ref, refs_inside = panel
        target = str(args.get('target', ''))
        if target not in refs_inside or line_of_ref(self._shown_page, target) != self._clicked_line:
            return None
        logger.info(f'Stage 1b: refused a repeated click on {self._clicked_line!r} for query {self.query!r}: '
                    f'the open panel already has a selection; told to click "Show results" ({show_results_ref})')
        return (f'REFUSED, nothing was clicked: you clicked this option just before and the open panel has a '
                f'selection ("Reset" is enabled). Click "Show results" (target {show_results_ref}) now, then take '
                f"a snapshot and check the chip's label.")

    def _prune_page(self, name: str, out: str) -> str:
        '''A page read as the model is shown it: no job detail pane, then SCRAPER_SNAPSHOT_PRUNE_LEVEL,
        then Note Pending Chip Selection.'''
        what = f'{name} result for query {self.query!r}'
        out = drop_job_detail_pane(out, what)
        level = _config.SCRAPER_SNAPSHOT_PRUNE_LEVEL   # read per call: --scraper-snapshot-prune sets it
        if level:
            out = prune_search_snapshot(out, level, what)
        return note_pending_selection(out)

    def _full_snapshot_reply(self, name: str, target: str, why: str, out: str) -> str:
        '''A full snapshot given in place of one narrowed to `target`, with a note telling the model so.'''
        note = (f'NOTE: browser_snapshot with target {target!r} was not used: {why}. '
                f'Here is a full snapshot instead. Only refs from this snapshot are valid now.\n\n')
        self._shown_page = self._prune_page(name, out)
        return note + self._shown_page

    def _log_step(self, name: str, args: dict) -> None:
        '''One DEBUG line naming the step just taken, if SCRAPER_PROGRESS_LOG_SECONDS passed in silence.

        DEBUG, not INFO (2026-10-13): at a 30-second interval this was ~10 lines per query and ~60 a
        run, every one of them saying a filter was being clicked — routine success, which this
        project logs briefly or at DEBUG. `LOG_LEVEL=DEBUG` brings it back, which is when a query
        that has stopped moving needs it. The default run log is therefore silent while a search
        sets its filters, the state this line was added to fix on 2026-10-12.
        '''
        if time.monotonic() - self._last_info_at < SCRAPER_PROGRESS_LOG_SECONDS:
            return
        shown = _step_detail(args)
        logger.debug(f'Stage 1b: "{self.query}" / {self.region or "?"} — {name} {shown}'.rstrip()
                     + self._progress())
        self._last_info_at = time.monotonic()

    def _progress(self) -> str:
        '''Where the query is, for the harvest line: ' (iteration 14, 1m52s into the query)'.

        Empty on the Anthropic path, whose one long-lived session never counts iterations.
        '''
        if not self.iterations:
            return ''
        minutes, seconds = divmod(int(time.monotonic() - self._started_at), SECONDS_PER_MINUTE)
        return f' (iteration {self.iterations}, {minutes}m{seconds:02d}s into the query)'

    def cost_summary(self) -> str:
        '''What the query's model calls cost, for the per-query Stage 1b line.

        A local model costs nothing, so its throughput is shown instead: output tokens over the
        whole wait on the model (prefill included), not the decode speed alone. Anything else is
        remote and shows its dollar cost.
        '''
        if self.served_by != {LOCAL_PROVIDER}:
            return f'remote ${self.cost:.4f}'
        if not self.model_seconds:
            return 'local ? tok/s'
        return f'local {self.usage["completion"] / self.model_seconds:.1f} tok/s'

    def timing_summary(self) -> str:
        '''The model calls' waits and the page results shortened, for the per-query Stage 1b line.'''
        summary = ''
        if self.call_seconds:
            mean = sum(self.call_seconds) / len(self.call_seconds)
            summary = f'; model calls: mean {mean:.1f}s, slowest {max(self.call_seconds):.1f}s'
        if self.elided_results:
            summary += (f'; {self.elided_results} outdated page result(s) shortened, '
                        f'{format_compact_count(self.elided_chars)} chars saved')
        return summary

    async def _evaluate(self, js: str) -> dict | None:
        return parse_evaluate_result(await self._browser('browser_evaluate', {'function': js}))

    async def dispatch_local(self, name: str, args: dict) -> str:
        '''Run one of our tools. Every branch obtains its own data.'''
        from agentic_job_search.agent import SCRAPER_HARVEST_JS, SCRAPER_UI_CONTRACT_JS

        if name == 'run_ui_contract':
            self.region = str(args.get('region') or self.region)
            tools_generic._current_region = self.region
            self._page, self._page_one_ids, self._page_two_asked = 1, set(), False
            report = await self._evaluate(SCRAPER_UI_CONTRACT_JS)
            if report is None:
                logger.warning('Stage 1b: UI contract evaluate returned no readable object')
                return ('could not read the page structure (the contract evaluate returned no '
                        'object). Do NOT guess what the page contained — call report_problem and stop.')
            if any(sig in str(report.get('body_sample', '')).lower() for sig in UI_BLOCK_SIGNATURES):
                self.blocked = True
            result = await tools_generic.report_search.handler(
                {'query': self.query, 'region': self.region, 'report': report})
            return result['content'][0]['text']

        if name == 'harvest_listings':
            harvest = await self._evaluate(SCRAPER_HARVEST_JS)
            if harvest is None:
                self._harvest = None
                return ('the harvest returned no readable object. Do NOT invent listings — call '
                        'report_problem and stop.')
            if harvest.get('error'):
                self._harvest = None
                logger.warning(f'Stage 1b: harvest error: {harvest["error"]}')
                tools_generic._ui_alerts.append({
                    'kind': 'empty_harvest', 'query': self.query, 'region': self.region,
                    'detail': str(harvest['error'])})
                return (f'harvest error: {harvest["error"]}. The markup has changed. Do NOT fall back '
                        'to clicking the results list and do NOT invent listings — call report_problem '
                        'and stop.')
            jobs = [j for j in (harvest.get('jobs') or []) if isinstance(j, dict)]
            ids = {str(j.get('id') or '') for j in jobs} - {''}
            if self._page == 1:
                self._page_one_ids = ids
            elif ids and len(ids & self._page_one_ids) > SCRAPER_PAGE_2_MAX_SHARED_SHARE * len(ids):
                self._harvest = None
                self._page_two_asked = False
                logger.warning(f'Stage 1b: "{self.query}" / {self.region} — page 2 did not load: '
                               f'{len(ids & self._page_one_ids)} of its {len(ids)} cards were on page 1')
                tools_generic._ui_alerts.append({
                    'kind': 'page_two_not_loaded', 'query': self.query, 'region': self.region,
                    'detail': f'{len(ids & self._page_one_ids)} of {len(ids)} cards repeated page 1'})
                return ('page 2 did not load: the page still shows the page-1 cards. Do NOT try again '
                        'and do not record them. Continue with the next search.')
            self._harvest = jobs
            if not jobs:
                tools_generic._ui_alerts.append({
                    'kind': 'empty_harvest', 'query': self.query, 'region': self.region,
                    'detail': 'harvest returned zero listings'})
                return ('harvested 0 listings. If the page visibly shows results then the markup has '
                        'changed — call report_problem and stop. Do NOT invent listings.')
            # The one line a healthy search logs before its listings are recorded: without it the
            # run log was silent from the provider pin to the first listing (2026-10-10).
            logger.info(f'Stage 1b: "{self.query}" / {self.region}'
                        f'{" page 2" if self._page == 2 else ""} — harvested {len(jobs)} listing(s)'
                        f'{self._progress()}')
            self._last_info_at = time.monotonic()
            return f'harvested {len(jobs)} listing(s); the system is holding them. Call record_listings next.'

        if name == 'record_listings':
            if not self._harvest:
                return ('nothing harvested yet, or the last harvest failed. Call harvest_listings '
                        'first — do not describe listings yourself.')
            seen_before = set(tools_generic._distinct_listing_ids)
            summary = await tools_generic.do_record_listings(self._harvest, query=self.query)
            new_to_run = len({f'linkedin/{j.get("id")}' for j in self._harvest} - seen_before)
            self.records += 1
            self._harvest = None      # consumed, so each search must re-harvest
            return summary + self._page_two_step(new_to_run)

        if name == 'open_next_results_page':
            return await self._open_page_two()

        if name == 'report_problem':
            what = truncate_reported(
                str(args.get('what_happened', '')), SCRAPER_WHAT_HAPPENED_MAX_CHARS,
                'report_problem what_happened')
            self.problems.append(what)
            logger.warning(f'Stage 1b: model reported a problem: {what}')
            tools_generic._ui_alerts.append({
                'kind': 'model_reported', 'query': self.query, 'region': self.region, 'detail': what})
            return 'Understood — recorded. Stopping is the right call; do not continue guessing.'

        return f'ERROR: unknown tool {name}'

    def _page_two_step(self, new_to_run: int) -> str:
        '''After a record: record this page's yield, and ask for page 2 when page 1 added little.

        Read Results Page 2 (2026-12-04): the decision is code's. The model only carries it out,
        through open_next_results_page, which refuses unless asked here.
        '''
        tools_generic.record_page_yield(self.query, self.region, self._page, new_to_run)
        if self._page == 1 and new_to_run < SCRAPER_PAGE_2_MIN_NEW_LISTINGS and SCRAPER_MAX_PAGES_PER_SEARCH > 1:
            self._page_two_asked = True
            logger.info(f'Stage 1b: "{self.query}" / {self.region} — page 1 added {new_to_run} listing(s) new to '
                        f'this run (below SCRAPER_PAGE_2_MIN_NEW_LISTINGS); asking for page 2')
            return (f' Only {new_to_run} of these were new to this run, so read page 2 of THIS search before '
                    'the next one: call open_next_results_page, then harvest_listings, then record_listings. '
                    'Change no filter and do not navigate.')
        if self._page == 2:
            self._page_two_asked = False
            logger.info(f'Stage 1b: "{self.query}" / {self.region} — page 2 added {new_to_run} listing(s) new to this run')
            return ' That was page 2; this search is done.'
        return ''

    async def _open_page_two(self) -> str:
        '''Click the pagination footer's "Page 2" button once, by the ref a fresh snapshot gives it.

        Code finds the button by its accessible name in the UNPRUNED snapshot and clicks it with a
        Playwright click, paced like a person; the guard that keeps every click out of the results
        list (`_guard_call`) still runs on it. The page buttons sit in their own list below the
        results, not in a card, and no card is ever named "Page 2" (Account safety).
        '''
        if not self._page_two_asked:
            return ('REFUSED: open page 2 only when record_listings asks for it. Continue with the next '
                    'search.')
        self._page_two_asked = False
        try:
            page = await self._browser(_SNAPSHOT_TOOL_NAME, {})
        except Exception as ex:
            logger.warning(f'Stage 1b: "{self.query}" / {self.region} — snapshot for page 2 failed: '
                           f'{type(ex).__name__}: {browser_error_for_log(ex)}')
            return f'could not read the page to find page 2 ({ex}). Continue with the next search.'
        match = PAGE_TWO_BUTTON_RE.search(page)
        if not match:
            logger.info(f'Stage 1b: "{self.query}" / {self.region} — no "Page 2" button; the search has one page')
            return 'This search has no page 2. Continue with the next search.'
        args = {'element': 'Page 2 button in the pagination footer', 'target': match.group('ref')}
        if refusal := _guard_call(_CLICK_TOOL_NAME, args):
            return refusal
        await asyncio.sleep(random.uniform(*SCRAPER_INTER_ACTION_DELAY_SECONDS))
        self._last_browser_tool = _CLICK_TOOL_NAME
        self._refs_stale = True
        try:
            await self._browser(_CLICK_TOOL_NAME, args)
        except Exception as ex:
            logger.warning(f'Stage 1b: "{self.query}" / {self.region} — the page 2 click failed: '
                           f'{type(ex).__name__}: {browser_error_for_log(ex)}')
            return f'the page 2 click failed ({ex}). Do not retry; continue with the next search.'
        await asyncio.sleep(random.uniform(*SCRAPER_PAGE_TURN_WAIT_SECONDS))
        self._page = 2
        self._last_step = 'opened page 2'
        return 'Opened page 2 of this search. Call harvest_listings, then record_listings.'

    async def _chat(self, chat_args: dict) -> str:
        '''One chat call. A timeout on a pinned endpoint drops that endpoint and asks the next.

        A timeout used to fail the query and leave the run pinned where it was, so the next query
        met the same endpoint: three timeouts on one endpoint on 2026-10-02.
        '''
        if route_for(self.model) == LOCAL_ROUTE:
            return await self._chat_local(chat_args)
        try:
            return await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'chat', chat_args,
                                       timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
        except RuntimeError as ex:
            if (MCP_TIMEOUT_MARKER not in str(ex) or 'provider' not in chat_args
                    or not await self.pin.switch(str(ex), self.query)):
                raise
            self._endpoint_turns = self._endpoint_completion = 0
            chat_args['provider'] = self.pin.tag
            chat_args['quantization'] = self.pin.quantization
            return await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'chat', chat_args,
                                       timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)

    async def _chat_local(self, chat_args: dict) -> str:
        '''One turn on tools_llm_local, returned as the JSON text of an OpenRouter-shaped reply.

        Free, so no cost; the time is what it spends, kept in `model_seconds`. Raises
        ScraperContextOverflowError before sending a prompt that may not fit SCRAPER_LOCAL_NUM_CTX.
        '''
        messages, tools = chat_args['messages'], chat_args.get('tools') or []
        estimate = estimated_prompt_tokens(messages, tools)
        if estimate > SCRAPER_LOCAL_NUM_CTX:
            raise ScraperContextOverflowError(
                f'Stage 1b: local scraper prompt for query {self.query!r} is ~{estimate:,} tokens at turn '
                f'{self.iterations}, over SCRAPER_LOCAL_NUM_CTX ({SCRAPER_LOCAL_NUM_CTX:,}); stopped, so '
                f'Ollama does not cut it from the front')
        args = {'messages': ollama_messages(messages), 'model': self.model, 'tools': tools,
                'num_ctx': SCRAPER_LOCAL_NUM_CTX, 'temperature': LOCAL_LLM_TEMPERATURE,
                'service_name': LLM_LOCAL_SERVICE_NAME, 'purpose_slug': LLM_LOCAL_PURPOSE_SCRAPER}
        for attempt in range(SCRAPER_LOCAL_TOOL_CALL_PARSE_RETRIES + 1):
            try:
                with self._warn_when_slow(estimate):
                    raw = await call_mcp_tool(LLM_LOCAL_MCP_URL, 'chat', args,
                                              timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
                break
            except RuntimeError as ex:
                if OLLAMA_TOOL_CALL_PARSE_ERROR not in str(ex) or attempt == SCRAPER_LOCAL_TOOL_CALL_PARSE_RETRIES:
                    raise
                logger.warning(f'Stage 1b: {self.model} wrote an unparsable tool call at turn {self.iterations} '
                               f'for query {self.query!r}; asking again ({attempt + 1} of '
                               f'{SCRAPER_LOCAL_TOOL_CALL_PARSE_RETRIES}): {snippet(str(ex))}')
                # Appended to this request only: the conversation, and Ollama's cached prefix, stay as they were.
                note = {'role': 'user', 'content': TOOL_CALL_PARSE_RETRY_NOTE.format(error=snippet(str(ex)))}
                args = {**args, 'messages': [*ollama_messages(messages), note]}
        reply = local_reply_as_chat_reply(raw, self.model, self.query, f'call_{len(messages)}_')
        self._log_notices(reply['notices'], estimate)
        prompt_tokens = reply['usage']['prompt_tokens']
        if prompt_tokens >= SCRAPER_LOCAL_NUM_CTX * SCRAPER_LOCAL_CONTEXT_FULL_SHARE:
            raise ScraperContextOverflowError(
                f'Stage 1b: local scraper prompt for query {self.query!r} filled {prompt_tokens:,} of '
                f'SCRAPER_LOCAL_NUM_CTX ({SCRAPER_LOCAL_NUM_CTX:,}) tokens at turn {self.iterations} '
                f'(estimated ~{estimate:,}, over SCRAPER_LOCAL_CONTEXT_FULL_SHARE); Ollama may have cut it '
                f'from the front, so the reply is not used')
        logger.debug(f'Stage 1b: local turn {self.iterations}: {prompt_tokens:,} prompt tokens '
                     f'({reply["usage"]["prompt_tokens_details"]["cached_tokens"]:,} reused, ~{estimate:,} estimated)')
        return json.dumps(reply)

    @contextlib.contextmanager
    def _warn_when_slow(self, estimate: int) -> Iterator[None]:
        '''A WARNING while a local call is still unanswered after SCRAPER_LOCAL_SLOW_CALL_SECONDS,
        and an INFO line with its duration when it ends.'''
        what = (f'{self.model} call at turn {self.iterations} for query {self.query!r} '
                f'(~{estimate:,} prompt tokens estimated)')
        warned = False

        def warn() -> None:
            nonlocal warned
            warned = True
            logger.warning(f'Stage 1b: {what} still unanswered after {SCRAPER_LOCAL_SLOW_CALL_SECONDS}s; '
                           f'it is given up at {LLM_MCP_CALL_TIMEOUT_SECONDS:.0f}s')

        started = time.monotonic()
        timer = asyncio.get_running_loop().call_later(SCRAPER_LOCAL_SLOW_CALL_SECONDS, warn)
        try:
            yield
        finally:
            timer.cancel()
            if warned:
                logger.info(f'Stage 1b: slow {what} ended after {time.monotonic() - started:.0f}s')

    def _warn_when_stuck(self, page: str) -> None:
        '''A WARNING when full snapshots keep showing the same page, at SCRAPER_STUCK_SNAPSHOT_COUNT
        in a row and at each doubling of it.

        `page` is what the model reads. A selection the page does not show (Note Pending Chip
        Selection) was re-clicked for most of three searches on 2026-11-27 with nothing in the log.
        '''
        # The tree only: the sections around it count console messages and name files, which change.
        block = _YAML_BLOCK_RE.search(page)
        page = _NOTE_TARGET_RE.sub('', _SNAPSHOT_REF_RE.sub('', block.group(1) if block else page))
        self._same_page_count = self._same_page_count + 1 if page == self._last_page else 1
        self._last_page = page
        times, rest = divmod(self._same_page_count, SCRAPER_STUCK_SNAPSHOT_COUNT)
        if times and not rest and times & (times - 1) == 0:   # 1, 2, 4, 8, ... times the count
            logger.warning(f'Stage 1b: "{self.query}" / {self.region or "?"} looks stuck: the last '
                           f'{self._same_page_count} snapshots show the same page; last action: '
                           f'{self._last_step}{self._progress()}')

    def _log_notices(self, notices: list[str], estimate: int) -> None:
        '''Log the server's notices (a capped or filled context window) as WARNINGs.

        A notice repeats on every turn with other token counts, so each kind (its text with the
        numbers taken out) is logged once per query. 2026-11-27: the server cut the window asked for
        on every turn and said so here; nobody read it, and the context guard checked the wrong window.
        '''
        for notice in notices:
            kind = _DIGITS_RE.sub('#', str(notice))
            if kind in self._notice_kinds_logged:
                continue
            self._notice_kinds_logged.add(kind)
            logger.warning(f'Stage 1b: {self.model} for query {self.query!r} at turn {self.iterations} '
                           f'(num_ctx={SCRAPER_LOCAL_NUM_CTX:,} asked, ~{estimate:,} prompt tokens estimated): '
                           f'{notice} (logged once per query)')

    async def _drop_verbose_endpoint(self, completion_tokens: int) -> None:
        '''Switch off an endpoint whose turns are far longer than this job needs.

        See SCRAPER_MAX_COMPLETION_TOKENS_PER_ITERATION. Counted per endpoint, so the one switched
        to starts clean; when no endpoint is left to switch to, the pass carries on where it is and
        ProviderPin.switch has already logged why.
        '''
        if self.pin is None or not self.pin.tag:
            return
        self._endpoint_turns += 1
        self._endpoint_completion += completion_tokens
        if self._endpoint_turns < SCRAPER_VERBOSE_MIN_ITERATIONS:
            return
        per_turn = self._endpoint_completion / self._endpoint_turns
        if per_turn <= SCRAPER_MAX_COMPLETION_TOKENS_PER_ITERATION:
            return
        reason = (f'averaged {per_turn:.0f} completion tokens per turn over {self._endpoint_turns} turns, '
                  f'above the {SCRAPER_MAX_COMPLETION_TOKENS_PER_ITERATION} a working scraper endpoint stays under')
        self._endpoint_turns = self._endpoint_completion = 0
        await self.pin.switch(reason, self.query)

    async def run(self, system_prompt: str, user_prompt: str, tools: list[dict]) -> None:
        '''Drive the conversation until the model stops, it is blocked, or iterations run out.'''
        messages: list[dict[str, Any]] = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ]
        keep = page_results_kept_for(self.model)
        for i in range(SCRAPER_OPENROUTER_MAX_ITERATIONS):
            self.iterations = i + 1
            if keep is not None:
                for _, name, chars_before, chars_after in elide_superseded_page_results(messages, keep):
                    self.elided_results += 1
                    self.elided_chars += chars_before - chars_after
                    reduction_percent = round(100 * (1 - chars_after / chars_before))
                    # DEBUG: the window is by design (SCRAPER_*_PAGE_RESULTS_KEPT) and the model is told
                    # in the stub. At INFO it was 176 of a run's 364 lines (2026-11-27); the query's
                    # total is on its per-query Stage 1b line.
                    logger.debug(f'Stage 1b: "{self.query}" turn {self.iterations}: shortened an outdated {name} result '
                                f'in the conversation sent to {self.model}, to save context: '
                                f'{format_compact_count(chars_before)} -> {format_compact_count(chars_after)} chars '
                                f'(-{reduction_percent}%); page results still sent in full: {keep} (the newest)')
            chat_args = {'messages': messages, 'model': self.model, 'tools': tools}
            if self.pin is not None and self.pin.tag:
                chat_args['provider'] = self.pin.tag
                chat_args['quantization'] = self.pin.quantization
            turn_started = time.monotonic()
            try:
                raw = await self._chat(chat_args)
            finally:   # a call that timed out counts: it is the slowest of its query
                self.call_seconds.append(time.monotonic() - turn_started)
                self.model_seconds += self.call_seconds[-1]
            data = parse_chat_reply(raw, self.query)
            if not data.get('ok') and http_status_of(str(data.get('error') or '')) in TRANSIENT_HTTP_STATUSES:
                # A gateway hiccup is not this query failing. Without a retry one 502 discarded a
                # query's whole conversation 71 iterations in (2026-09-10), losing its second region.
                logger.warning(f'Stage 1b: transient OpenRouter error, retrying once in '
                               f'{TRANSIENT_RETRY_DELAY_SECONDS}s: {data.get("error")}')
                await asyncio.sleep(TRANSIENT_RETRY_DELAY_SECONDS)
                raw = await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'chat', chat_args,
                                          timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
                data = parse_chat_reply(raw, self.query)
            error = str(data.get('error') or snippet(raw))
            if (not data.get('ok') and 'provider' in chat_args
                    and http_status_of(error) not in ACCOUNT_LEVEL_HTTP_STATUSES
                    and await self.pin.switch(error, self.query)):
                # The pinned endpoint failed, not the account: carry on on the next-cheapest one.
                chat_args['provider'] = self.pin.tag
                chat_args['quantization'] = self.pin.quantization
                raw = await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'chat', chat_args,
                                          timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
                data = parse_chat_reply(raw, self.query)
            if not data.get('ok'):
                # A 402/401/403/429 is the PROVIDER refusing, not this query failing: every
                # remaining query would fail identically, so this must reach run_scraper as a
                # distinct type rather than be swallowed by its per-query handler.
                raise provider_error('OpenRouter chat failed',
                                     str(data.get('error') or snippet(raw)))

            usage = data.get('usage') or {}
            if data.get('provider'):
                self.served_by.add(str(data['provider']))
            self.cost += float(data.get('cost_usd') or 0.0)
            self.usage['prompt'] += usage.get('prompt_tokens', 0)
            self.usage['completion'] += usage.get('completion_tokens', 0)
            self.usage['cached'] += (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
            await self._drop_verbose_endpoint(usage.get('completion_tokens', 0))

            if text := data.get('content'):
                from agentic_job_search.agent import log_agent_text
                log_agent_text('Stage 1b', str(text))

            tool_calls = data.get('tool_calls')
            if (not tool_calls and not self.records and not self.blocked and not self.problems
                    and self.nudges < SCRAPER_NO_TOOL_NUDGES):
                # Text and no tool call, with nothing recorded: the model announced a step and
                # never took it. On 2026-09-28 "I'll start by navigating..." ended a query after
                # 2 iterations. Never after a block or a reported problem -- stopping there is
                # right, and pushing on is what Account safety forbids.
                self.nudges += 1
                logger.warning(
                    f'Stage 1b: model replied without a tool call after {self.iterations} '
                    f'iteration(s) for query {self.query!r} with nothing recorded '
                    f'(finish_reason={data.get("finish_reason")}) — nudging it to continue '
                    f'({self.nudges} of {SCRAPER_NO_TOOL_NUDGES})')
                messages.append({'role': 'assistant', 'content': data.get('content') or ''})
                messages.append({'role': 'user', 'content': NO_TOOL_NUDGE})
                continue
            if not tool_calls:
                # A normal stop is DEBUG: the iteration count is on the per-query Stage 1b line.
                finish_reason = data.get('finish_reason')
                logger.log(
                    logging.DEBUG if finish_reason == _FINISH_REASON_STOP else logging.INFO,
                    f'Stage 1b: model finished after {self.iterations} iteration(s) '
                    f'(finish_reason={finish_reason})')
                return
            messages.append({'role': 'assistant', 'content': data.get('content'), 'tool_calls': tool_calls})

            for call in tool_calls:
                name = call['function']['name']
                raw_args = call['function'].get('arguments') or '{}'
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError as ex:
                    # Calling the tool with {} instead would run it with arguments the model never
                    # chose. Tell the model, as the extractor loop does, and let it retry.
                    logger.warning(
                        f'Stage 1b: {name} called with invalid JSON arguments ({ex}) for query '
                        f'{self.query!r}: {snippet(raw_args)}'
                    )
                    retry_message = f'ERROR: invalid JSON arguments ({ex}). Retry the call with valid JSON.'
                    messages.append({'role': 'tool', 'tool_call_id': call.get('id', ''), 'content': retry_message})
                    continue
                if (refusal := _guard_call(name, args)) is not None:
                    out = refusal
                elif name in LOCAL_TOOL_NAMES:
                    out = await self.dispatch_local(name, args)
                else:
                    # `filename` diverts the result to disk, leaving the model with nothing to read
                    # -- the exact condition that produced a fabricated report on 2026-08-21. Dropped
                    # for EVERY browser tool, not a named few: the schemas come from the live
                    # server, and a release can add the argument to another tool with no change
                    # here (@playwright/mcp did, for browser_find).
                    if _FILENAME_ARG in args:
                        dropped = args.pop(_FILENAME_ARG)
                        logger.warning(f'Stage 1b: dropped filename={dropped!r} from {name} for query '
                                       f'{self.query!r} so the result is returned, not written to disk')
                    # Here, not per tool: any action's reply, failed ones too, can carry the section.
                    out = drop_snapshot_changes(await self._call_browser_tool(name, args))
                self._log_step(name, args)
                messages.append({'role': 'tool', 'tool_call_id': call.get('id', ''),
                                 'content': truncate_reported(out, _result_cap(name),
                                                              f'{name} result for query {self.query!r}')})

            if self.blocked:
                logger.error('Stage 1b: block signature detected — stopping this query, not retrying')
                return
        logger.warning(f'Stage 1b: hit the {SCRAPER_OPENROUTER_MAX_ITERATIONS}-iteration cap for '
                       f'"{self.query}" — it may not have finished every search')
