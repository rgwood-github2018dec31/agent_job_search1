'''Read Posting Age: strict regex first; when unsure, a cited model quote that code verifies and parses.'''
import logging

import pytest
from agentic_job_search import agent, evidence, linkedin_page, posting_age
from agentic_job_search.triage import UnusableToolCallError
from fakes import chat_reply

# The Exa text shape of job 4499278013 (2026-12-07): the age joined with the applicant count.
CREWLIA_PAGE_TEXT = '''Crewlia
Forward Deployed Engineer (Remote)
Canada
## About the job
Crewlia Canada
1 hour ago 26 applicants
See who Crewlia has hired for this role
Role: Forward Deployed Engineer Location: Remote travel required Type: Full-time
'''
# A header whose age is in a shape the strict regex does not accept.
ODD_HEADER_PAGE_TEXT = '''Acme
Staff AI Engineer
Canada · Reposted 3 days ago · 12 people clicked apply
## About the job
Build agentic AI systems in Python.
'''


@pytest.mark.parametrize(('line', 'age'), [
    ('1 hour ago 26 applicants', '1 hour ago'),
    ('Reposted 2 days ago · Over 100 applicants', 'Reposted 2 days ago'),
    ('21 hours ago 1,147 applicants', '21 hours ago'),
    ('17 hours ago', '17 hours ago'),
])
def test_the_strict_reading_takes_the_age_without_the_applicant_count(line, age):
    assert linkedin_page.posted_age_from_page(f'Acme\n{line}\nmore') == age


@pytest.mark.parametrize('text', [
    'We shipped this 3 days ago and it went well',
    '1 hour ago 26 applicants and growing',
    'Reposted 3 days ago · 12 people clicked apply',
])
def test_the_strict_reading_rejects_any_other_shape(text):
    assert linkedin_page.posted_age_from_page(f'Acme\n{text}\n') == ''


def test_an_age_mentioned_in_another_shape_is_uncertain():
    assert linkedin_page.posting_age_uncertain(ODD_HEADER_PAGE_TEXT)
    assert not linkedin_page.posting_age_uncertain(CREWLIA_PAGE_TEXT), 'read strictly, nothing to ask'
    assert not linkedin_page.posting_age_uncertain('Acme\nStaff AI Engineer\nCanada\nBuild things.')


@pytest.fixture
def model(monkeypatch):
    '''The submit_posting_age call answers with `model.arguments`, or raises `model.error`.'''
    class Model:
        arguments: dict = {}
        error: Exception | None = None
        calls = 0

        async def __call__(self, *args, **kwargs):
            self.calls += 1
            if self.error:
                raise self.error
            return self.arguments, chat_reply('', cost_usd=0.001)

    fake = Model()
    monkeypatch.setattr(posting_age, 'chat_openrouter_tool', fake)

    async def finds_nothing(call_site, subject, claims, source, stage_stats):
        return {}, 'fake relocation reply'
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', finds_nothing)
    return fake


async def test_a_verified_quote_gives_the_age(model):
    model.arguments = {'quote': 'Reposted 3 days ago', 'reason': 'the header says so', 'found': True}
    stats = {}
    assert await posting_age.ask_posting_age({'job_id': '1'}, ODD_HEADER_PAGE_TEXT, stats) == 'Reposted 3 days ago'
    assert stats['cost'] == pytest.approx(0.001)


async def test_a_quote_not_in_the_page_gives_no_age(model):
    model.arguments = {'quote': '2 days ago', 'reason': 'invented', 'found': True}
    assert await posting_age.ask_posting_age({'job_id': '1'}, ODD_HEADER_PAGE_TEXT, {}) == ''


async def test_a_verified_quote_that_is_not_an_age_gives_no_age(model, caplog):
    model.arguments = {'quote': 'Canada · Reposted 3 days ago', 'reason': 'the line', 'found': True}
    with caplog.at_level(logging.WARNING):
        assert await posting_age.ask_posting_age({'job_id': '1'}, ODD_HEADER_PAGE_TEXT, {}) == ''
    assert any('not an age phrase' in r.message for r in caplog.records)


async def test_not_found_gives_no_age(model):
    model.arguments = {'quote': '', 'reason': 'no age in the header', 'found': False}
    assert await posting_age.ask_posting_age({'job_id': '1'}, ODD_HEADER_PAGE_TEXT, {}) == ''


@pytest.mark.parametrize('error', [ConnectionError('reset'), UnusableToolCallError('no tool call', cost_usd=0.002)])
async def test_a_failed_call_gives_no_age_and_logs(model, caplog, error):
    model.error = error
    with caplog.at_level(logging.WARNING):
        assert await posting_age.ask_posting_age({'job_id': '1'}, ODD_HEADER_PAGE_TEXT, {}) == ''
    assert any('Read Posting Age' in r.message and 'no posting age' in r.message for r in caplog.records)


async def test_the_crewlia_page_is_dated_by_regex_without_a_model_call(model):
    '''2026-12-07: job 4499278013 was notified as "Posting date not shown"; its card had no date.'''
    extract = {'page_text': CREWLIA_PAGE_TEXT}
    statuses = await agent.read_header_fields({'job_id': '4499278013', 'date_posted': ''}, extract, {})
    assert (extract['date_posted'], statuses['date_posted']) == ('1 hour ago', 'read_by_code')
    assert model.calls == 0


async def test_an_uncertain_header_is_dated_by_the_cited_model_answer(model):
    model.arguments = {'quote': 'Reposted 3 days ago', 'reason': 'the header says so', 'found': True}
    extract = {'page_text': ODD_HEADER_PAGE_TEXT}
    statuses = await agent.read_header_fields({'job_id': '1', 'date_posted': ''}, extract, {})
    assert (extract['date_posted'], statuses['date_posted']) == ('Reposted 3 days ago', 'read_by_code')
    assert model.calls == 1
