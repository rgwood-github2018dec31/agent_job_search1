"""OpenRouter job-page extractor: one posting's text in, one submit_job_extract call out.

Code reads the page (`linkedin_page.read_job_page`) and hands this loop the text; the model has
exactly one tool, `submit_job_extract`, and no browser. It used to navigate, snapshot and click
for itself (2026-09-24), which let a model decide what to read and gave it a click it did not need:
the description arrives complete without expanding "… more". The loop remains so a submit with
missing fields or invalid JSON can be retried, capped at `EXTRACTOR_OPENROUTER_MAX_ITERATIONS`.
The deterministic Haiku fallback in agent.py covers loop failures.
"""

import json
import logging
import time

from utils_tools_n_agents_common.local_llm_context import context_window_tokens
from utils_tools_n_agents_common.mcp_client import call_mcp_tool
from utils_tools_n_agents_common.models import route_for

from agentic_job_search import job_trace
from agentic_job_search.config import (
    EXTRACT_CITED_FIELDS,
    EXTRACT_RESUBMIT_UNGROUNDED,
    EXTRACT_TEMPERATURE,
    EXTRACTOR_OPENROUTER_MAX_ITERATIONS,
    LLM_LOCAL_MCP_URL,
    LLM_LOCAL_PURPOSE_EXTRACT,
    LLM_LOCAL_SERVICE_NAME,
    LLM_MCP_CALL_TIMEOUT_SECONDS,
    LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS,
    LLM_OPENROUTER_MCP_URL,
    LOCAL_LLM_NUM_CTX_MINIMUM,
    LOCAL_LLM_TEMPERATURE,
    LOCAL_LLM_UNCAPPED_ANSWER_TOKENS,
    LOG_TITLE_MAX_CHARS,
    SALARY_FIELD_DESCRIPTION,
    STATED_WORKING_LANGUAGE_FIELD_DESCRIPTION,
)
from agentic_job_search.endpoint_pin import endpoint_failed, routing_for
from agentic_job_search.evidence import CITATION_INSTRUCTION, QUOTE_SUFFIX, quotes_from, ungrounded_fields, with_quotes
from agentic_job_search.job_reference import candidate_reference
from agentic_job_search.model_roles import model_for
from agentic_job_search.scrape_openrouter import local_reply_as_chat_reply, ollama_messages
from agentic_job_search.text_budget import quote_for_error, snippet

logger = logging.getLogger(__name__)

# The separator after which a LinkedIn title carries extras: "Forward Deployed AI Engineer - LLMs, Agentic AI, Python".
TITLE_EXTRAS_SEPARATOR = ' - '


def title_main_part(title: str) -> str:
    '''The title up to its first TITLE_EXTRAS_SEPARATOR, for the Extract log line (the user's choice, 2026-12-16).

    The whole title stays in the job's trace and its saved posting.'''
    return title.split(TITLE_EXTRAS_SEPARATOR, 1)[0]

_SUBMIT_TOOL_NAME = 'submit_job_extract'
# The system prompt and the page; a conversation reset after an endpoint defect keeps only these.
_INITIAL_MESSAGE_COUNT = 2


# Each field's rule is stated ONCE, in its description here, and both extract schemas use these
# properties (agent.EXTRACT_OUTPUT_SCHEMA too). Until 2026-10-28 the rules were written out three
# times — the system prompt, the tool description and the field descriptions — so the prefix sent
# with every call was ~10.7k chars, ~2.6k tokens, and the copies had drifted apart.
# Title, company, posting date and closed are read by code off the page header (agent.read_header_fields).
# `location` is required because every job page states one. The model writes no description:
# until 2026-10-28 it condensed the page into one, the only output nothing checked against the
# page, and that condensation dropped stated salaries and stacks and wrote "remote in Canada" from
# a bare Remote badge. Code now cuts the posting's own text from the page (linkedin_page.job_description).
EXTRACT_REQUIRED_FIELDS = ('location',)
EXTRACT_PROPERTIES = with_quotes({
    'location': {'type': 'string', 'description': (
        'Location with the workplace type the page shows, e.g. "Bucharest, Romania (Remote within country)"')},
    'workplace_type': {'type': 'string', 'description': (
        '"remote", "hybrid" or "onsite", when the page states it. Any required office days ("2-3 days '
        'onsite") is "hybrid", even when a badge says Remote')},
    'salary': {'type': 'string', 'description': SALARY_FIELD_DESCRIPTION},
    'language_requirement': {'type': 'string', 'description': (
        'Languages the posting REQUIRES (not nice-to-haves), comma-separated lowercase, e.g. "english, german"')},
    'posting_language': {'type': 'string', 'description': (
        'Language the job description\'s own sentences are written in, lowercase, e.g. "french". Ignore '
        'LinkedIn\'s labels around them (posting age, applicant count, place name, "<title> at <company>"), '
        'which may be in another language; quote a sentence of the description')},
    'stated_working_language': {'type': 'string', 'description': STATED_WORKING_LANGUAGE_FIELD_DESCRIPTION},
    'residency_scope': {'type': 'string', 'enum': ['country_only', 'area_wide', ''], 'description': (
        '"country_only" if the holder must LIVE in the country the job is advertised in ("Remote within '
        'country", "must be based in Germany"); "area_wide" if any country of a multi-country area will '
        'do ("remote anywhere in the EU", "any EMEA country"); empty when not said ("Romania (Remote)" '
        'alone says nothing)')},
    'relocation': {'type': 'string', 'description': (
        'Country/city the candidate must relocate to or live in ("must be based in Portugal", '
        '"relocation to Madrid"); empty for work-from-anywhere roles')},
    'education_requirement': {'type': 'string', 'description': (
        '"master" or "phd" ONLY when an advanced degree is a hard requirement ("MSc required", "PhD is '
        'a must"); empty when preferred, when equivalent experience is accepted, or when a Bachelor\'s suffices')},
    'is_agency': {'type': 'boolean', 'description': (
        'True if the poster is a staffing firm, recruiting agency or job aggregator posting for another '
        'company that would actually hire')},
    'end_client': {'type': 'string', 'description': (
        'Only when is_agency: the company that would actually hire, if the posting names it; empty for '
        'a direct posting and when anonymous ("our client, a leading fintech")')},
}, EXTRACT_CITED_FIELDS)

_SUBMIT_REQUIRED_FIELDS = EXTRACT_REQUIRED_FIELDS
# Every other field, all optional, since a required field the model cannot observe pressures it to
# make one up (Anti-fabrication). A real page always carries some of these, at least a location.
# A submit with NONE of them is an endpoint defect, not a page: inference-net/us returned only
# title, company and closed (since read by code), 3 of 3 times on one page, while morph and deepinfra filled them
# (2026-10-26). Pinned there, the 2026-10-25 run rated 12 of 12 jobs with no location, language
# or salary, so no gate or warning saw them.
_SUBMIT_OPTIONAL_FIELDS = (
    'workplace_type', 'salary', 'language_requirement',
    'posting_language', 'stated_working_language', 'residency_scope', 'relocation',
    'education_requirement', 'is_agency', 'end_client',
)


# The extractor's own confidence in each field it filled (2026-11-04), recorded in the Job Trace as
# data for deciding which fields a cheaper or local model could be trusted with. This extractor
# only: the Haiku fallback's schema (agent.EXTRACT_OUTPUT_SCHEMA) shares EXTRACT_PROPERTIES and
# stays as it was. Nothing in the pipeline reads it — no gate, cap, warning or rater.
# Verify Source Reference: exempt — a self-report about the answer, not a fact about the page.
FIELD_CONFIDENCE_KEY = 'field_confidence'
FIELD_CONFIDENCE_MIN, FIELD_CONFIDENCE_MAX = 1, 5
_EXTRACT_FIELDS = (*_SUBMIT_REQUIRED_FIELDS, *_SUBMIT_OPTIONAL_FIELDS)
FIELD_CONFIDENCE_PROPERTY = {
    'type': 'object',
    'description': ('For each field you filled, how sure you are that it is right: 1 = a guess, 5 = the page '
                    'states it plainly. Fields you left empty need no entry.'),
    'properties': {name: {'type': 'integer', 'minimum': FIELD_CONFIDENCE_MIN, 'maximum': FIELD_CONFIDENCE_MAX}
                   for name in _EXTRACT_FIELDS},
}

OPENROUTER_EXTRACT_TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'submit_job_extract',
            'description': 'Submit the extract of the job posting, exactly once. ' + CITATION_INSTRUCTION,
            'parameters': {'type': 'object',
                           'properties': {**EXTRACT_PROPERTIES, FIELD_CONFIDENCE_KEY: FIELD_CONFIDENCE_PROPERTY},
                           'required': list(EXTRACT_REQUIRED_FIELDS)},
        },
    },
]

# The tool definition is sent with every call and counted in its tokens in; the Job Audit shows its size.
_TOOLS_CHARS = len(json.dumps(OPENROUTER_EXTRACT_TOOLS))

def field_confidence_from_args(args: dict) -> tuple[dict[str, int], dict]:
    '''(field -> 1-5 for the known fields with a valid level, the entries dropped as unusable).'''
    raw = args.get(FIELD_CONFIDENCE_KEY)
    if not isinstance(raw, dict):
        return {}, ({FIELD_CONFIDENCE_KEY: raw} if raw is not None else {})
    kept, dropped = {}, {}
    for name, level in raw.items():
        if (name in _EXTRACT_FIELDS and isinstance(level, int) and not isinstance(level, bool)
                and FIELD_CONFIDENCE_MIN <= level <= FIELD_CONFIDENCE_MAX):
            kept[name] = level
        else:
            dropped[name] = level
    return kept, dropped


def extract_from_args(args: dict) -> dict:
    '''The extract from submit_job_extract's arguments, or from the fallback's structured output.'''
    return {
        'location': args.get('location', ''), 'salary': args.get('salary', ''),
        'language_requirement': args.get('language_requirement', ''),
        'posting_language': str(args.get('posting_language') or '').strip().lower(),
        'stated_working_language': str(args.get('stated_working_language') or '').strip().lower(),
        'relocation': args.get('relocation', ''),
        'residency_scope': str(args.get('residency_scope') or '').strip().lower(),
        'workplace_type': str(args.get('workplace_type') or '').strip().lower(),
        'education_requirement': str(args.get('education_requirement') or '').strip().lower(),
        # None (not False) when the model said nothing, so derive_agency_posting() can tell
        # "judged not an agency" from "did not answer".
        'is_agency': args.get('is_agency'),
        'end_client': str(args.get('end_client') or '').strip(),
        # Checked against the page by agent.verify_extract before any field is used.
        'quotes': quotes_from(args, EXTRACT_CITED_FIELDS),
    }


async def _chat_turn(model: str, messages: list[dict], routing: dict, iteration: int) -> str:
    '''One turn of the extract conversation, as the JSON text of an OpenRouter-shaped chat reply.

    A local `model` (Choose Model Per Task) answers on tools_llm_local with the same tool, free; its reply is
    put in OpenRouter's shape (scrape_openrouter.local_reply_as_chat_reply), so the loop reads both alike.'''
    if route_for(model) != 'ollama':
        return await call_mcp_tool(
            LLM_OPENROUTER_MCP_URL, 'chat',
            {'messages': messages, 'model': model, 'tools': OPENROUTER_EXTRACT_TOOLS, **routing,
             **({'temperature': EXTRACT_TEMPERATURE} if EXTRACT_TEMPERATURE is not None else {})},
            timeout_seconds=LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS,
        )
    prompt_chars = len(json.dumps(messages, ensure_ascii=False)) + _TOOLS_CHARS
    raw = await call_mcp_tool(LLM_LOCAL_MCP_URL, 'chat', {
        'messages': ollama_messages(messages), 'model': model, 'tools': OPENROUTER_EXTRACT_TOOLS,
        'num_ctx': context_window_tokens(prompt_chars, LOCAL_LLM_UNCAPPED_ANSWER_TOKENS,
                                         minimum_tokens=LOCAL_LLM_NUM_CTX_MINIMUM),
        'temperature': LOCAL_LLM_TEMPERATURE if EXTRACT_TEMPERATURE is None else EXTRACT_TEMPERATURE,
        'service_name': LLM_LOCAL_SERVICE_NAME, 'purpose_slug': LLM_LOCAL_PURPOSE_EXTRACT,
    }, timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
    reply = local_reply_as_chat_reply(raw, model, 'job extract', f'call_extract_{iteration}_')
    for notice in reply.pop('notices', None) or ():
        logger.warning(f'Extract (local {model}, iteration {iteration + 1}): {notice}')
    return json.dumps(reply)


async def extract_job_page_openrouter(
    candidate: dict, page_text: str, stage_stats: dict, system_prompt: str
) -> dict | None:
    """Extract one posting's facts from its page text via submit_job_extract. Returns the extract dict, or None
    on failure (the caller falls back to the deterministic Haiku path).

    A submit with a cited field whose quote is missing or not in the page is sent back once
    (EXTRACT_RESUBMIT_UNGROUNDED), so the extract needs no separate passage-finding call
    (agent.verify_extract checks it by regex only). That first submit is kept and returned if the
    loop then fails."""
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': (
            # Only the page: the search card's title, company, date and snippet are on it already,
            # and code reads those itself (agent.read_header_fields).
            f'Extract this job posting:\n\n--- PAGE TEXT ---\n{page_text}\n--- END PAGE TEXT ---'
        )},
    ]
    model = model_for('extractor')
    total_cost = 0.0
    started = time.monotonic()
    retried = False   # a failed chat is asked once more when the pin moved (endpoint_failed)
    kept = None       # a submit sent back for its missing quotes, returned if no better one comes
    for iteration in range(EXTRACTOR_OPENROUTER_MAX_ITERATIONS):
        # A timeout or transport failure raises rather than returning ok=false. Until 2026-10-18 it
        # escaped to the Stage 2 error handler, skipping the Haiku fallback and dropping the job.
        routing = routing_for(model)
        call_started = time.monotonic()
        try:
            raw = await _chat_turn(model, messages, routing, iteration)
        except Exception as ex:
            job_trace.record('llm_call', transport=route_for(model), call_site='extract_job_page_openrouter',
                             model=model, routing=routing, iteration=iteration + 1, tools_chars=_TOOLS_CHARS,
                             messages=list(messages), error=f'{type(ex).__name__}: {ex}',
                             seconds=round(time.monotonic() - call_started, 2))
            logger.warning(
                f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                f"chat with {model} failed (iteration {iteration + 1}): {type(ex).__name__}: {ex}"
            )
            if endpoint_failed(model, routing, ex) and not retried:
                retried = True
                continue
            return kept
        # The whole exchange, raw: the tool spec is fixed (OPENROUTER_EXTRACT_TOOLS), so the
        # messages and the server's reply are everything that varied.
        job_trace.record('llm_call', transport=route_for(model), call_site='extract_job_page_openrouter',
                         model=model, routing=routing, iteration=iteration + 1, tools_chars=_TOOLS_CHARS,
                         messages=list(messages), raw_reply=raw, seconds=round(time.monotonic() - call_started, 2))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as ex:
            logger.warning(
                f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                f"chat with {model} (iteration {iteration + 1}) returned invalid JSON ({ex}): "
                f"{quote_for_error(raw, 'OpenRouter extract reply')}"
            )
            return kept
        if not data.get('ok'):
            logger.warning(
                f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                f"chat failed (iteration {iteration + 1}): {quote_for_error(raw, 'OpenRouter extract error reply')}"
            )
            if endpoint_failed(model, routing, str(data.get('error') or raw)) and not retried:
                retried = True
                continue
            return kept
        usage = data.get('usage') or {}
        stage_stats['cost'] += float(data.get('cost_usd') or 0.0)
        stage_stats['input_tokens'] += usage.get('prompt_tokens', 0)
        stage_stats['output_tokens'] += usage.get('completion_tokens', 0)
        total_cost += float(data.get('cost_usd') or 0.0)

        tool_calls = data.get('tool_calls')
        if not tool_calls:
            logger.warning(
                f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                f"model stopped without submitting (iteration {iteration + 1}, "
                f"finish_reason={data.get('finish_reason')})"
            )
            return kept

        messages.append({'role': 'assistant', 'content': data.get('content'), 'tool_calls': tool_calls})
        endpoint_defect = False
        for tool_call in tool_calls:
            name = tool_call['function']['name']
            call_id = tool_call.get('id', '')
            try:
                args = json.loads(tool_call['function'].get('arguments') or '{}')
            except json.JSONDecodeError as ex:
                logger.warning(
                    f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                    f"{name} called with invalid JSON arguments ({ex}): "
                    f"{quote_for_error(tool_call['function'].get('arguments'), 'OpenRouter extract tool arguments')}"
                )
                messages.append({
                    'role': 'tool', 'tool_call_id': call_id,
                    'content': f'Error: invalid JSON arguments ({ex}). Retry the call with valid JSON.',
                })
                continue

            if name != _SUBMIT_TOOL_NAME:
                messages.append({
                    'role': 'tool', 'tool_call_id': call_id,
                    'content': f'Error: unknown tool {name!r}. The page text is in the user message; '
                               f'the only tool is {_SUBMIT_TOOL_NAME}.',
                })
                continue
            missing = [f for f in _SUBMIT_REQUIRED_FIELDS if not args.get(f)]
            if missing:
                messages.append({
                    'role': 'tool', 'tool_call_id': call_id,
                    'content': f'Error: missing required field(s) {missing}. Call submit_job_extract again with them.',
                })
                continue
            if routing and not any(f in args for f in _SUBMIT_OPTIONAL_FIELDS):
                # Asking the same endpoint again does not help, so drop it for the run (every
                # single-turn call moves to the next-ranked endpoint) and ask afresh. Unpinned,
                # there is no other endpoint to try, so the thin extract is kept as before.
                defect = f'submit_job_extract carried none of the optional fields {list(_SUBMIT_OPTIONAL_FIELDS)}'
                logger.warning(
                    f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
                    f'{defect} (iteration {iteration + 1}, routing {routing}); dropping the endpoint and asking again'
                )
                endpoint_failed(model, routing, defect)
                endpoint_defect = True
                break
            ungrounded = (ungrounded_fields(args, EXTRACT_CITED_FIELDS, page_text)
                          if EXTRACT_RESUBMIT_UNGROUNDED and kept is None else [])
            if ungrounded:
                kept = extract_from_args(args)
                quotes = quotes_from(args, EXTRACT_CITED_FIELDS)
                unquoted = [f for f in ungrounded if not quotes[f]]
                not_found = [f for f in ungrounded if quotes[f]]
                logger.info(
                    f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — "
                    f"{snippet(candidate['title'], LOG_TITLE_MAX_CHARS)}: {len(ungrounded)} field(s) not grounded "
                    f'(no quote: {", ".join(unquoted) or "none"}; quote not in the page: '
                    f'{", ".join(f"{f}={quotes[f]!r}" for f in not_found) or "none"}); asking once more'
                )
                problems = ([f'{", ".join(unquoted)} filled without the matching <field>{QUOTE_SUFFIX}'] if unquoted else []) + (
                    [f'the quote for {", ".join(not_found)} is not in the PAGE TEXT'] if not_found else [])
                messages.append({
                    'role': 'tool', 'tool_call_id': call_id,
                    'content': (f'Not accepted yet: {"; ".join(problems)}. Call submit_job_extract again with '
                                'every field. For each of these, copy into its quote the words of the PAGE TEXT '
                                'that state it, exactly as written there, or leave the field empty if the page '
                                'does not state it.'),
                })
                continue
            extract = extract_from_args(args)
            extract[FIELD_CONFIDENCE_KEY], dropped = field_confidence_from_args(args)
            if dropped:
                logger.info(f'Extract/openrouter: {candidate_reference(candidate)}: field confidence entries not '
                            f'recorded (unknown field or not 1-5): {dropped!r}')
            logger.info(
                f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} "
                f'"{snippet(title_main_part(candidate["title"]), LOG_TITLE_MAX_CHARS)}": '
                f"{len(page_text)} page chars read in {time.monotonic() - started:.0f}s"
                + (f' over {iteration + 1} iterations' if iteration else '')
                + f', ${total_cost:.4f}'
            )
            return extract
        if endpoint_defect:
            del messages[_INITIAL_MESSAGE_COUNT:]

    logger.warning(
        f"Extract/openrouter: {candidate_reference(candidate)} {candidate['company']} — {candidate['title']}: "
        f"iteration cap ({EXTRACTOR_OPENROUTER_MAX_ITERATIONS}) reached without submit, ${total_cost:.4f} spent"
    )
    return kept
