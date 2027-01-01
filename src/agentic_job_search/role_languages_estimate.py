'''Estimate Role Languages: the languages the team works in, judged from the whole posting, with citations.

`likely_spoken_languages` is a fact about a PLACE (Paris: French). For a remote role it can be wrong about
the job: Moxie (4487061547, "France (Remote)") warned "french 100%" for a US-paid, English-language team
(2026-11-12). This call reads the whole page and says what the team most likely works in.

It does two things, both decided in code from its answer:

1. Warns. A verified estimate is shown next to the place's split, labelled a model estimate.
2. Decides one branch of the location gate (the user's rule, 2026-12-07). A remote job anchored in a place on
   `would_not_live_here`, whose posting does not say where the holder must live, is kept only when the team
   works in a language the user works in. Exadel (4498862369, "Poland (Remote)") was rated 4 on a bare
   "English level Professional proficiency / Fluent", which Polish employers ask of Polish-speaking teams.

The estimate stands only on quotes code finds in the page or the fact lines it was given (Verify Source
Reference). An unverified answer, or a failed call, gives no estimate: the place's split stands for the
warning, and the gate keeps the job and says so in a warning bullet.
'''
import logging
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from agentic_job_search import cache_io, evidence, job_trace
from agentic_job_search.config import (
    ROLE_LANGUAGES_ESTIMATE_ATTEMPTS,
    ROLE_LANGUAGES_ESTIMATE_TEMPERATURE,
    ROLE_LANGUAGES_ESTIMATE_TEXT_MAX_CHARS,
)
from agentic_job_search.job_reference import candidate_reference
from agentic_job_search.location import language_shares
from agentic_job_search.model_roles import model_for
from agentic_job_search.preferences import RUN_DIR
from agentic_job_search.text_budget import truncate_reported_middle
from agentic_job_search.triage import UnusableToolCallError, chat_openrouter_tool

logger = logging.getLogger(__name__)

CALL_SITE = 'role_languages_estimate'
ROLE_LANGUAGES_ESTIMATE_CACHE_PATH = RUN_DIR / 'role_languages_estimate_cache.yaml'
# Bumped when the question or the entry changes; an entry under an older schema is a miss.
CACHE_SCHEMA_VERSION = 1

STATUS_VERIFIED = 'verified'
STATUS_REJECTED = 'rejected'             # quotes missing or not found, also when asked again: no estimate
STATUS_CANNOT_ESTIMATE = 'cannot_estimate'
STATUS_FAILED = 'failed'                 # every attempt failed; never cached

SYSTEM = ('You read one job posting page and judge which languages the team this job belongs to works in. '
          'Answer only from the page and the facts given with it.')
TOOL_NAME = 'submit_role_languages'
TOOL_DESCRIPTION = 'Submit the languages the team works in, with the passages of the page that show it.'
SCHEMA = {
    'type': 'object',
    'properties': {
        'quotes': {'type': 'array', 'items': {'type': 'string'}},
        'reason': {'type': 'string'},
        'can_estimate': {'type': 'boolean'},
        'languages': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {'language': {'type': 'string'}, 'share': {'type': 'number'}},
            'required': ['language', 'share'],
        }},
    },
    'required': ['quotes', 'reason', 'can_estimate', 'languages'],
}
EVIDENCE_RULES = (
    'What counts as evidence of the language the team works in:\n'
    '- Strong: the posting says the team or company works in a language ("our working language is English", '
    '"international English-speaking team"); the team, colleagues or clients are spread over several countries; '
    'pay in a currency other than the local one.\n'
    '- Weak, never enough on its own: a requirement such as "English level: fluent" or "professional English" '
    '(employers routinely ask it of teams that work in the local language); the posting being written in a '
    'language; company boilerplate about offices, projects or culture in many countries, which describes the '
    'company and not this team.\n'
    '- The place a remote job lists is where the holder may live, not proof of where the team sits; with no strong '
    'evidence, the team most likely works in the language of business at that place.')


def fact_lines(extract: dict, location: str, workplace: str) -> list[str]:
    '''What code knows about the job, one fact per line so the model can quote it.'''
    salary = (extract.get('salary_facts') or {}).get('text') or str(extract.get('salary') or '')
    return [
        f'Header location: {location or "not shown"}',
        f'Workplace type: {workplace or "not shown"}',
        f'Posting written in: {extract.get("posting_language") or "not known"}',
        f'Languages the posting requires: {extract.get("language_requirement") or "none named"}',
        f'Salary as stated: {salary or "none stated"}',
    ]


def question(page_text: str, facts: list[str]) -> str:
    return (f'--- PAGE ---\n{page_text}\n--- END PAGE ---\n\nFacts read by code:\n' + '\n'.join(facts)
            + f'\n\n{EVIDENCE_RULES}\n\n'
            f'Answer by calling {TOOL_NAME} with "quotes", "reason", "can_estimate", "languages", in this order. '
            '"quotes" are the passages your answer rests on, each copied exactly from the page or a fact line; '
            '"reason" is one or two sentences weighing them by the rules above; "can_estimate" is false only when '
            'neither the page nor the facts say anything about the team or the place; "languages" is the share of '
            'the team\'s working time in each language, lowercase names ("english", "polish"), shares adding to 1, '
            '[] when "can_estimate" is false.')


def correction(rejected: 'RoleLanguagesEstimate') -> str:
    '''What is added to the question when an answer's quotes were missing or not found. The model answers the
    whole question again, so the new answer is weighed on the words that are really there.'''
    if rejected.quotes_not_found:
        problem = 'These quotes are not in the page or the facts word for word:\n' + '\n'.join(
            f'- {quote}' for quote in rejected.quotes_not_found)
    else:
        problem = 'It gave no quotes.'
    return (f'\n\nYour previous answer was not accepted. {problem}\n'
            'Answer the whole question again. Copy each quote word for word, in the same word order and starting '
            'anywhere in the sentence, or leave it out; rest the answer only on the quotes that remain.')


@dataclass
class RoleLanguagesEstimate:
    status: str
    languages: dict[str, float] = field(default_factory=dict)   # empty unless verified
    quotes: list[str] = field(default_factory=list)
    quotes_not_found: list[str] = field(default_factory=list)
    reason: str = ''
    model: str = ''
    error: str = ''

    @property
    def verified(self) -> bool:
        return self.status == STATUS_VERIFIED


def answer_from(arguments: dict, grounding_text: str) -> RoleLanguagesEstimate:
    '''The tool call's arguments as an estimate, grounded. Raises ValueError on a shape code cannot read.'''
    missing = [key for key in SCHEMA['required'] if key not in arguments]
    if missing:
        raise ValueError(f'arguments lack {missing}')
    if not isinstance(arguments['quotes'], list) or not isinstance(arguments['languages'], list):
        raise ValueError('quotes and languages must both be lists')
    quotes = [str(q) for q in arguments['quotes'] if str(q).strip()]
    reason = ' '.join(str(arguments['reason']).split())
    if arguments['can_estimate'] is not True:
        return RoleLanguagesEstimate(STATUS_CANNOT_ESTIMATE, quotes=quotes, reason=reason)
    raw: dict[str, float] = {}
    for item in arguments['languages']:
        if not isinstance(item, dict) or 'language' not in item or 'share' not in item:
            raise ValueError(f'languages item {item!r} is not {{language, share}}')
        share = item['share']
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            raise ValueError(f'languages item {item!r} has a share that is not a number')
        name = str(item['language'])
        raw[name] = raw.get(name, 0.0) + float(share)
    shares = language_shares(raw)
    if not shares:
        raise ValueError(f'languages {arguments["languages"]!r} hold no positive share')
    not_found = [q for q in quotes if evidence.find_quote(q, grounding_text) is None]
    status = STATUS_REJECTED if not quotes or not_found else STATUS_VERIFIED
    return RoleLanguagesEstimate(status, languages=shares if status == STATUS_VERIFIED else {},
                                 quotes=quotes, quotes_not_found=not_found, reason=reason)


async def _ask(prompt: str, grounding_text: str, subject: str, stage_stats: dict) -> RoleLanguagesEstimate:
    '''One answer, asked again on a failed or unreadable reply, and on quotes that are missing or not found.

    A quote not found is often a real sentence the model reworded (Deloitte 4490426681, 2026-12-31: "Darüber
    hinaus überzeugst du mit" cited as "Du überzeugst mit"), so the model is told which and answers again.
    Returns the rejected answer when no later attempt gave a better one; raises when every attempt failed.'''
    failures = []
    rejected: RoleLanguagesEstimate | None = None
    asked = prompt
    for attempt in range(1, ROLE_LANGUAGES_ESTIMATE_ATTEMPTS + 1):
        try:
            arguments, reply = await chat_openrouter_tool(
                asked, TOOL_NAME, TOOL_DESCRIPTION, SCHEMA, system=SYSTEM,
                model=model_for('role_languages_estimate'), temperature=ROLE_LANGUAGES_ESTIMATE_TEMPERATURE)
        except UnusableToolCallError as ex:   # already names the call, its metadata and its arguments
            stage_stats['cost'] = stage_stats.get('cost', 0.0) + ex.cost_usd
            failures.append(f'attempt {attempt}: unusable reply ({ex})')
            continue
        except Exception as ex:
            failures.append(f'attempt {attempt}: {type(ex).__name__}: {ex}')
            continue
        stage_stats['cost'] = stage_stats.get('cost', 0.0) + reply.cost_usd
        try:
            estimate = answer_from(arguments, grounding_text)
        except ValueError as ex:
            failures.append(f'attempt {attempt}: unusable reply ({ex}; {reply.describe()}): {arguments!r}')
            continue
        estimate.model = reply.model
        if estimate.status != STATUS_REJECTED:
            return estimate
        rejected = estimate
        if attempt < ROLE_LANGUAGES_ESTIMATE_ATTEMPTS:
            logger.info(f'Estimate Role Languages ({subject}): '
                        f"{'quote not word for word' if estimate.quotes_not_found else 'no quotes'}, asking again")
            asked = prompt + correction(estimate)
    if rejected is not None:
        if failures:
            logger.warning(f'Estimate Role Languages ({subject}): the rejected answer stands, another attempt failed: {failures}')
        return rejected
    raise RuntimeError(f'{model_for("role_languages_estimate")} {CALL_SITE}: every attempt failed: {failures}')


_cache: dict[str, Any] | None = None


def _load_cache() -> dict[str, Any]:
    global _cache
    if _cache is None:
        _cache = cache_io.load(ROLE_LANGUAGES_ESTIMATE_CACHE_PATH, 'role languages estimate cache')
    return _cache


def cache_key(candidate: dict) -> str:
    '''One entry per job, like salary_estimate: a job page's text never repeats exactly.'''
    return f"{candidate.get('site')}:{candidate.get('job_id')}"


def _from_entry(entry: dict) -> RoleLanguagesEstimate:
    return RoleLanguagesEstimate(
        status=str(entry.get('status') or ''), languages=dict(entry.get('languages') or {}),
        quotes=list(entry.get('quotes') or []), quotes_not_found=list(entry.get('quotes_not_found') or []),
        reason=str(entry.get('reason') or ''), model=str(entry.get('model') or ''))


async def estimate_role_languages(candidate: dict, extract: dict, page_text: str, location: str, workplace: str,
                                  stage_stats: dict) -> RoleLanguagesEstimate:
    '''The team's languages for this job, from the cache or one cited call. Never raises: a failure is
    returned as STATUS_FAILED, logged with every attempt's reason.'''
    subject = f"{candidate_reference(candidate)} {candidate.get('company')}"
    key = cache_key(candidate)
    cache = _load_cache()
    cached = cache.get(key)
    if isinstance(cached, dict) and cached.get('schema') == CACHE_SCHEMA_VERSION:
        estimate = _from_entry(cached)
        job_trace.record(CALL_SITE, source='cache', **asdict(estimate))
        return estimate
    facts = fact_lines(extract, location, workplace)
    prompt = question(truncate_reported_middle(page_text, ROLE_LANGUAGES_ESTIMATE_TEXT_MAX_CHARS,
                                               f'{CALL_SITE} page text for {subject}'), facts)
    grounding_text = '\n'.join([page_text, *facts])
    try:
        estimate = await _ask(prompt, grounding_text, subject, stage_stats)
    except Exception as ex:
        estimate = RoleLanguagesEstimate(STATUS_FAILED, error=f'{type(ex).__name__}: {ex}')
        logger.warning(f'Estimate Role Languages ({subject}) failed, no estimate: {estimate.error}')
        job_trace.record(CALL_SITE, source='llm', facts=facts, **asdict(estimate))
        return estimate
    if estimate.status == STATUS_REJECTED:
        evidence.count_rejection(CALL_SITE, 'languages')
        logger.warning(
            f'Citation not found, estimate dropped ({CALL_SITE}, {subject}): cited {estimate.quotes!r}; not in the page '
            f'({len(page_text)} chars) or the facts: {estimate.quotes_not_found!r}')
    entry = {'schema': CACHE_SCHEMA_VERSION, **asdict(estimate), 'estimated_on': date.today().isoformat()}
    entry.pop('error')
    cache[key] = entry
    cache_io.save(ROLE_LANGUAGES_ESTIMATE_CACHE_PATH, cache, 'role languages estimate cache')
    job_trace.record(CALL_SITE, source='llm', facts=facts, **asdict(estimate))
    logger.info(f'Estimate Role Languages ({subject}): {estimate.status} {estimate.languages or ""} — '
                f'{estimate.reason}')
    return estimate
