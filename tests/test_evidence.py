'''Verify Source Reference: a prediction stands only on a citation code finds in the input.'''

import pytest
from agentic_job_search import evidence, job_trace
from agentic_job_search.evidence import Claim
from agentic_job_search.triage import UnusableToolCallError
from fakes import as_tool, chat_reply

# Imported before conftest's autouse stub replaces it.
_REAL_FIND_MISSING_CITED_PASSAGES = evidence._find_missing_cited_passages

# The page text of linkedin-4477326789 (2026-10-16), trimmed to its header.
OVERSTORY_PAGE = '''Overstory
Staff Machine Learning Engineer - Wildfire
Netherlands · 17 hours ago · Over 100 people clicked apply
Remote
Full-time
About the job
We’re looking for a Staff ML Engineer — someone who owns models end to end.'''


@pytest.fixture(autouse=True)
def _fresh():
    evidence.reset_rejections()
    yield
    evidence.reset_rejections()


@pytest.mark.parametrize('quote', [
    '17 hours ago',
    'NETHERLANDS · 17 HOURS AGO',
    "We're looking for a Staff ML Engineer - someone",  # straight quote and hyphen for curly and em dash
    'Staff Machine Learning   Engineer\n- Wildfire',
    'We’re looking for … owns models end to end.',
    '"Remote"',
])
def test_a_faithful_citation_is_found(quote):
    assert evidence.find_quote(quote, OVERSTORY_PAGE) is not None


@pytest.mark.parametrize('quote', [
    '2025-10-14',                       # the year the extractor invented
    '16-17 hours ago',
    'owns models end to end … We’re looking',   # ellipsis pieces out of order
    '',
    '...',
])
def test_an_invented_or_reordered_citation_is_not_found(quote):
    assert evidence.find_quote(quote, OVERSTORY_PAGE) is None


def test_a_short_citation_proves_nothing_unless_it_is_the_value():
    assert not evidence.quote_is_specific('EU', 'area_wide')
    assert evidence.quote_is_specific('PhD', 'phd')
    assert evidence.quote_is_specific('must be based in Germany', 'country_only')


async def test_regex_hit_needs_no_model(monkeypatch):
    async def no_model(*args, **kwargs):
        raise AssertionError('the relocation model must not be called when regex finds every citation')
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', no_model)
    verdicts = await evidence.verify_claims(
        'extract', 'job 1', [Claim('location', 'Netherlands (Remote)', 'Netherlands · 17 hours ago')],
        OVERSTORY_PAGE, 'page.txt')
    assert verdicts['location'].status == evidence.STATUS_REGEX


async def test_an_invented_date_is_rejected_and_counted(monkeypatch):
    async def finds_nothing(call_site, subject, claims, source, stage_stats):
        return {'0': ''}, 'fake reply'
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', finds_nothing)
    verdicts = await evidence.verify_claims(
        'extract', 'job 4477326789', [Claim('date_posted', '2025-10-14', '2025-10-14')], OVERSTORY_PAGE, 'page.txt')
    assert verdicts['date_posted'].status == evidence.STATUS_REJECTED
    assert evidence.rejection_counts() == {('extract', 'date_posted'): 1}


async def test_a_relocated_span_still_has_to_be_in_the_source(monkeypatch):
    async def relocates(call_site, subject, claims, source, stage_stats):
        # Claim 0: a real span the citing model paraphrased. Claim 1: the relocator invents one.
        return {'0': 'Over 100 people clicked apply', '1': 'Fluent Dutch required'}, 'fake reply'
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', relocates)
    verdicts = await evidence.verify_claims('extract', 'job 1', [
        Claim('applicants', 'over 100', 'more than a hundred applicants'),
        Claim('language_requirement', 'dutch', 'Dutch is a must'),
    ], OVERSTORY_PAGE, 'page.txt')
    assert verdicts['applicants'].status == evidence.STATUS_RELOCATED
    assert verdicts['language_requirement'].status == evidence.STATUS_REJECTED


async def test_a_failed_relocation_call_rejects_what_it_was_asked_about(monkeypatch):
    async def fails(*args, **kwargs):
        raise RuntimeError('timed out after 180.0s')
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', fails)
    verdicts = await evidence.verify_claims('extract', 'job 1', [
        Claim('location', 'Netherlands', 'Netherlands'),
        Claim('relocation', 'United Kingdom', 'Based in the United Kingdom'),
    ], OVERSTORY_PAGE, 'page.txt')
    assert verdicts['location'].accepted
    assert not verdicts['relocation'].accepted


async def test_verdicts_are_recorded_into_the_current_job_trace(tmp_path, monkeypatch):
    async def finds_nothing(call_site, subject, claims, source, stage_stats):
        return {}, 'fake reply'
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', finds_nothing)
    _trace, token = job_trace.start(tmp_path / 'linkedin-1.jsonl', 'linkedin', '1')
    try:
        await evidence.verify_claims('extract', 'job 1', [Claim('closed', True, 'No longer accepting applications')],
                                     OVERSTORY_PAGE, 'page.txt')
    finally:
        job_trace.finish(token)
    [step] = job_trace.load(tmp_path / 'linkedin-1.jsonl')
    assert step['kind'] == 'evidence'
    assert step['verdicts'][0]['status'] == evidence.STATUS_REJECTED


MARKDOWN_PAGE = '''## About the job
**Requirements**
- 5+ years of Python
- Fluent **German** required
**Nice to have**
- A master's degree'''
PLAIN_PAGE = MARKDOWN_PAGE.replace('## ', '').replace('**', '').replace('- ', '')


@pytest.mark.parametrize('quote', [
    "**Nice to have**\n- A master's degree",
    'Fluent **German** required',
    '## About the job',
    '- 5+ years of Python',
    'Requirements 5+ years of Python',
])
@pytest.mark.parametrize('source', [MARKDOWN_PAGE, PLAIN_PAGE], ids=['markdown', 'plain'])
def test_a_quote_copied_from_markdown_or_plain_text_is_found_in_either(quote, source):
    assert evidence.find_quote(quote, source) is not None


def test_markdown_folding_leaves_letters_digits_and_order_alone():
    assert evidence.find_quote('Fluent German **not** required', MARKDOWN_PAGE) is None
    assert evidence.find_quote('Python 5+ years', PLAIN_PAGE) is None


def test_a_quote_with_an_html_entity_is_found_in_the_text_it_was_copied_from():
    '''Talently (job 4463980329): the page read 'USA & Canada', the citation 'USA &amp; Canada' (2026-10-30).'''
    source = 'Remote (USA & Canada - PST preferred)'
    assert evidence.find_quote('Remote (USA &amp; Canada - PST preferred)', source) is not None
    assert evidence.find_quote('USA &amp; Mexico', source) is None


@pytest.mark.parametrize('quote', [
    'This is a Canada-based, full-time permanent position, with Remote / Hybrid options available.',
    'Hybrid/ In office: we are hybrid',
])
def test_a_space_at_punctuation_does_not_hide_a_faithful_quote(quote):
    '''Job 4457646614: the Markdown put the bold on a line of its own, so ', with' followed a line break (2026-10-30).'''
    source = ('This is a\n**Canada-based, full-time permanent position**\n, with Remote / Hybrid options available.\n'
              'Hybrid/In office: We are hybrid')
    assert evidence.find_quote(quote, source) is not None
    assert evidence.find_quote('This is a Canada-based, full-time temporary position', source) is None


@pytest.mark.parametrize('quote', ['Hybrid', 'Remote (Canada)Hybrid', 'Full-time'])
def test_a_quote_from_the_glued_header_card_is_found(quote):
    '''Cortexa (job 4495835900): the header read 'Remote (Canada)HybridFull-time', and a faithful
    'Hybrid' failed the word boundary before 'Full' (2026-12-02).'''
    source = 'Vancouver, British Columbia, Canada\n- Remote (Canada)HybridFull-time$160,000 – $210,000 CAD / year'
    assert evidence.find_quote(quote, source) is not None


def test_a_case_join_keeps_word_boundaries_elsewhere():
    assert evidence.find_quote('UK', 'Remote in Ukraine') is None
    assert evidence.find_quote('LinkedIn', 'Apply on LinkedIn today') is not None
    assert evidence.find_quote('Onsite', 'Hybrid or Remote') is None


async def test_the_relocation_call_is_a_forced_call_and_its_answer_is_checked(monkeypatch):
    '''2026-12-21: the passages come back as a forced call's arguments, checked against its schema.'''
    async def fake_chat(prompt, **kwargs):
        return chat_reply('{"passages": {"0": "We work in English."}}', 0.001)

    monkeypatch.setattr(evidence, '_find_missing_cited_passages', _REAL_FIND_MISSING_CITED_PASSAGES)
    monkeypatch.setattr(evidence, 'chat_openrouter_tool', as_tool(fake_chat))
    stats = {}
    claim = Claim('language', 'english', 'english only')
    passages, _note = await evidence._find_missing_cited_passages('site', 'job', [claim], 'src', stats)
    assert passages == {'0': 'We work in English.'} and stats['cost'] == pytest.approx(0.001)

    async def broken(prompt, **kwargs):
        return chat_reply('{"passages": ["not", "an object"]}', 0.001)

    monkeypatch.setattr(evidence, 'chat_openrouter_tool', as_tool(broken))
    with pytest.raises(UnusableToolCallError, match='passages'):
        await evidence._find_missing_cited_passages('site', 'job', [claim], 'src', stats)
