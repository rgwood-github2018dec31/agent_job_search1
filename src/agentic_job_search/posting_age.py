'''Read Posting Age: the posting's age when the strict regex cannot read it but the header mentions one.

The strict reading (linkedin_page.posted_age_from_page) accepts only the shapes known to be the
header's age line. When it finds none and the header region still mentions an age
(linkedin_page.posting_age_uncertain), a model is asked to quote the page's words for the age. Code,
not the model, makes the value:
  1. the quote must be found in the header text (Verify Source Reference), else it is a hallucination;
  2. the verified text must be exactly an age phrase (linkedin_page.posted_age_from_text), else no age.
The model never supplies a date or a year. A model once turned '17 hours ago' into
'2025-10-14 (posted 16-17 hours ago)' and the invented year hard-rated a fresh job as stale
(2026-10-16). Fails open to no age on any error.
'''
import logging

from agentic_job_search import evidence, job_trace
from agentic_job_search.config import POSTING_AGE_HEADER_MAX_CHARS, POSTING_AGE_TEMPERATURE
from agentic_job_search.job_reference import candidate_reference
from agentic_job_search.linkedin_page import posted_age_from_text
from agentic_job_search.model_roles import model_for
from agentic_job_search.triage import UnusableToolCallError, chat_openrouter_tool

logger = logging.getLogger(__name__)

CALL_SITE = 'posting_age'
TOOL_NAME = 'submit_posting_age'
TOOL_DESCRIPTION = 'Submit the words of the job page that state how long ago the job was posted.'
SYSTEM = 'You read the header of one job posting page and copy the words that state when it was posted.'
OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {
        'quote': {'type': 'string'},
        'reason': {'type': 'string'},
        'found': {'type': 'boolean'},
    },
    'required': ['quote', 'reason', 'found'],
}


def question(header_text: str) -> str:
    return (f'The text below is the first {POSTING_AGE_HEADER_MAX_CHARS} characters of the page, which hold its '
            'header; the rest of the page is not shown.\n\n'
            f'--- PAGE HEADER ---\n{header_text}\n--- END PAGE HEADER ---\n\n'
            'How long ago was this job posted, as the page header states it (for example "3 days ago" or '
            '"Reposted 2 weeks ago")? '
            f'Answer by calling {TOOL_NAME} with "quote", "reason", "found", in this order. "quote" is only the '
            'words that state the age, copied exactly from the header (no applicant count, no date you work '
            'out yourself), "" when the header does not state it; "reason" is one sentence on why; "found" is '
            'false when the header does not state the age.')


async def ask_posting_age(candidate: dict, page_text: str, stage_stats: dict) -> str:
    '''The posting age the page header states, as code read it from a verified quote, or ''.'''
    subject = f"{candidate_reference(candidate)} {candidate.get('company')}"
    # The header region by design, not a cap on content: the age sits in the header (posting_age_uncertain
    # looks only there too), and the question tells the model the rest is not shown.
    header_text = (page_text or '')[:POSTING_AGE_HEADER_MAX_CHARS]
    try:
        arguments, reply = await chat_openrouter_tool(
            question(header_text), TOOL_NAME, TOOL_DESCRIPTION, OUTPUT_SCHEMA,
            system=SYSTEM, model=model_for('posting_age'), temperature=POSTING_AGE_TEMPERATURE)
    except UnusableToolCallError as ex:   # already names the call, its metadata and its arguments
        stage_stats['cost'] = stage_stats.get('cost', 0.0) + ex.cost_usd
        logger.warning(f'Read Posting Age ({subject}): unusable reply ({ex}) — no posting age')
        job_trace.record('posting_age', source='none', error=str(ex))
        return ''
    except Exception as ex:
        logger.warning(f'Read Posting Age ({subject}): {model_for("posting_age")} {TOOL_NAME} failed: '
                       f'{type(ex).__name__}: {ex} — no posting age')
        job_trace.record('posting_age', source='none', error=f'{type(ex).__name__}: {ex}')
        return ''
    stage_stats['cost'] = stage_stats.get('cost', 0.0) + reply.cost_usd
    quote = str(arguments.get('quote') or '').strip()
    if not arguments.get('found') or not quote:
        logger.info(f'Read Posting Age ({subject}): the model found no age in the header '
                    f'({arguments.get("reason")!r}; {reply.describe()})')
        job_trace.record('posting_age', source='none', quote=quote, reason=arguments.get('reason'))
        return ''
    verdicts = await evidence.verify_claims(
        CALL_SITE, subject, [evidence.Claim('date_posted', quote, quote)], header_text,
        f'the first {POSTING_AGE_HEADER_MAX_CHARS} chars of the page text', stage_stats)
    verdict = verdicts['date_posted']
    if not verdict.accepted:
        job_trace.record('posting_age', source='none', quote=quote, rejected='quote not in the page')
        return ''
    age = posted_age_from_text(verdict.evidence)
    if not age:
        logger.warning(f'Read Posting Age ({subject}): the verified quote {verdict.evidence!r} is not an age '
                       f'phrase code accepts ({reply.describe()}) — no posting age')
        job_trace.record('posting_age', source='none', quote=verdict.evidence, rejected='not an age phrase')
        return ''
    logger.info(f'Read Posting Age ({subject}): {age!r} from the cited header text {verdict.evidence!r}')
    job_trace.record('posting_age', source='llm_cited', quote=verdict.evidence, age=age)
    return age
