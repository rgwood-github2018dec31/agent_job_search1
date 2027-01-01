'''Estimate Role Languages, and the location gate branch it decides (the user's rule, 2026-12-07).'''
from dataclasses import asdict

import pytest
from agentic_job_search import agent, evidence, role_languages_estimate
from agentic_job_search.linkedin_page import HeaderCard, JobPage
from agentic_job_search.triage import ChatReply

# Cut from job 4498862369 (Exadel, "Poland (Remote)"), rated 4 on 2026-12-07: the only language named is
# a requirement, which Polish employers ask of Polish-speaking teams.
EXADEL_PAGE = '''Exadel
Enterprise AI Architect
Poland
2 days ago
## About the job
- Design, implement, test, and maintain reusable Claude Code Skills
English level Professional proficiency / Fluent
Your Benefits At Exadel Exadel benefits vary by location and contract type.
- International projects'''
INTERNATIONAL_PAGE = '''Acme
Staff AI Engineer
Poland
## About the job
You will join our international English-speaking team spread across eight countries.'''


def _page(text: str) -> JobPage:
    return JobPage(text=text, source='dom', markdown=text, header=HeaderCard(location='Poland', workplace='remote'))


def _extract(**overrides) -> dict:
    extract = {
        'title': 'Enterprise AI Architect', 'company': 'Exadel', 'description': 'Build Claude Code Skills.',
        'location': 'Poland (Remote)', 'workplace_type': 'remote', 'date_posted': '2 days ago', 'closed': False,
        'salary': '', 'language_requirement': 'english', 'relocation': '', 'education_requirement': '',
        'posting_language': 'english', 'likely_spoken_languages': {}, 'residency_scope': '',
        'stated_working_language': '',
    }
    extract.update(overrides)
    return extract


def _candidate() -> dict:
    return {'site': 'linkedin', 'job_id': '4498862369', 'company': 'Exadel', 'title': 'Enterprise AI Architect',
            'date_posted': '', 'snippet': '', 'url': 'https://www.linkedin.com/jobs/view/4498862369/'}


def _answer(languages: list[tuple[str, float]], quotes: list[str], can_estimate: bool = True) -> dict:
    return {'quotes': quotes, 'reason': 'weighed by the rules', 'can_estimate': can_estimate,
            'languages': [{'language': name, 'share': share} for name, share in languages]}


def _model(monkeypatch, *answers) -> list[str]:
    '''chat_openrouter_tool answering each call with the next of `answers` (an exception is raised).'''
    prompts = []
    queue = list(answers)

    async def chat(prompt, tool_name, *args, **kwargs):
        prompts.append(prompt)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer, ChatReply(content='', cost_usd=0.001, requested_model='m', model='m', provider='P',
                                 served_quantization='', finish_reason='tool_calls')

    monkeypatch.setattr(role_languages_estimate, 'chat_openrouter_tool', chat)
    return prompts


@pytest.fixture(autouse=True)
def _fresh():
    evidence.reset_rejections()
    yield
    evidence.reset_rejections()


async def _estimate(extract: dict, page_text: str) -> role_languages_estimate.RoleLanguagesEstimate:
    return await role_languages_estimate.estimate_role_languages(
        _candidate(), extract, page_text, 'Poland', 'remote', {})


async def test_a_cited_estimate_is_verified_and_normalised(monkeypatch):
    prompts = _model(monkeypatch, _answer([('Polish', 3), ('english', 1)],
                                          ['English level Professional proficiency / Fluent', 'Header location: Poland']))
    estimate = await _estimate(_extract(), EXADEL_PAGE)
    assert estimate.verified
    assert estimate.languages == {'polish': 0.75, 'english': 0.25}
    assert 'Weak, never enough on its own' in prompts[0], 'the prompt says a requirement alone is weak'
    assert 'Languages the posting requires: english' in prompts[0]


async def test_an_estimate_citing_words_not_on_the_page_is_rejected(monkeypatch, caplog):
    prompts = _model(monkeypatch, *[_answer([('english', 1)], ['Our working language is English'])] * 2)
    with caplog.at_level('INFO', logger=role_languages_estimate.logger.name):
        estimate = await _estimate(_extract(), EXADEL_PAGE)
    assert len(prompts) == 2 and 'Citation not found, estimate dropped' in caplog.text
    assert evidence.rejection_counts() == {(role_languages_estimate.CALL_SITE, 'languages'): 1}, 'counted once per job'
    assert estimate.status == role_languages_estimate.STATUS_REJECTED
    assert estimate.languages == {}
    assert estimate.quotes_not_found == ['Our working language is English']


async def test_an_estimate_with_no_quotes_is_rejected(monkeypatch):
    prompts = _model(monkeypatch, *[_answer([('english', 1)], [])] * 2)
    assert (await _estimate(_extract(), EXADEL_PAGE)).status == role_languages_estimate.STATUS_REJECTED
    assert 'It gave no quotes.' in prompts[1]


# Job 4490426681 (Deloitte, 2026-12-31): the sentence as the page has it, and as the model cited it.
DELOITTE_PAGE = ('Deloitte\nBerlin\n## About the job\n- Darüber hinaus überzeugst du mit deiner ausgeprägten '
                 'Kommunikationsfähigkeit auf Deutsch und Englisch (mind. C1-Niveau)')
DELOITTE_REWORDED = 'Du überzeugst mit deiner ausgeprägten Kommunikationsfähigkeit auf Deutsch und Englisch (mind. C1-Niveau)'
DELOITTE_EXACT = 'überzeugst du mit deiner ausgeprägten Kommunikationsfähigkeit auf Deutsch und Englisch (mind. C1-Niveau)'


async def test_a_reworded_quote_is_asked_again_and_then_verified(monkeypatch, caplog):
    prompts = _model(monkeypatch, _answer([('german', 1)], [DELOITTE_REWORDED, 'Berlin']),
                     _answer([('german', 0.8), ('english', 0.2)], [DELOITTE_EXACT, 'Berlin']))
    with caplog.at_level('INFO', logger=role_languages_estimate.logger.name):
        estimate = await _estimate(_extract(), DELOITTE_PAGE)
    assert estimate.verified and estimate.languages == {'german': 0.8, 'english': 0.2}
    assert f'- {DELOITTE_REWORDED}' in prompts[1] and '- Berlin' not in prompts[1], 'only the quote not found is named'
    assert 'quote not word for word, asking again' in caplog.text
    assert not [r for r in caplog.records if r.levelname == 'WARNING'] and evidence.rejection_counts() == {}


async def test_a_failed_second_call_keeps_the_rejection(monkeypatch, caplog):
    _model(monkeypatch, _answer([('german', 1)], [DELOITTE_REWORDED]), RuntimeError('server down'))
    estimate = await _estimate(_extract(), DELOITTE_PAGE)
    assert estimate.status == role_languages_estimate.STATUS_REJECTED and estimate.languages == {}
    assert 'server down' in caplog.text


async def test_cannot_estimate_is_an_answer(monkeypatch):
    _model(monkeypatch, _answer([], [], can_estimate=False))
    assert (await _estimate(_extract(), EXADEL_PAGE)).status == role_languages_estimate.STATUS_CANNOT_ESTIMATE


async def test_a_malformed_reply_is_asked_again(monkeypatch):
    prompts = _model(monkeypatch, {'quotes': []}, _answer([('english', 1)], ['International projects']))
    estimate = await _estimate(_extract(), EXADEL_PAGE)
    assert estimate.verified and len(prompts) == 2


async def test_every_attempt_failing_gives_failed_and_is_not_cached(monkeypatch):
    _model(monkeypatch, RuntimeError('server down'), RuntimeError('server down'))
    estimate = await _estimate(_extract(), EXADEL_PAGE)
    assert estimate.status == role_languages_estimate.STATUS_FAILED and 'server down' in estimate.error
    assert role_languages_estimate._load_cache() == {}


async def test_a_cached_answer_is_reused(monkeypatch):
    _model(monkeypatch, _answer([('english', 1)], ['International projects']))
    first = await _estimate(_extract(), EXADEL_PAGE)
    second = await _estimate(_extract(), EXADEL_PAGE)   # the model would raise: nothing left to answer
    assert second.languages == first.languages == {'english': 1.0}


# The gate. The stubbed classifier (conftest) knows Poland, an EU member on the test deny list.

def _with_estimate(extract: dict, status: str, languages: dict[str, float]) -> dict:
    extract['role_languages_estimate'] = asdict(
        role_languages_estimate.RoleLanguagesEstimate(status, languages=languages))
    return extract


async def test_silent_remote_poland_with_a_polish_team_is_rejected():
    extract = _with_estimate(_extract(), 'verified', {'polish': 0.8, 'english': 0.2})
    reason = await agent.apply_hard_rules(_candidate(), extract)
    assert reason == 'located in an excluded region: Poland — remote, and the team does not work in English'
    assert agent._hard_rule_category(reason) == 'hard_ruled_location'


async def test_silent_remote_poland_with_an_english_team_is_kept():
    extract = _with_estimate(_extract(), 'verified', {'english': 0.7, 'polish': 0.3})
    assert await agent.location_rejection_reason(extract) == ''


async def test_a_stated_english_working_language_keeps_it_without_an_estimate():
    extract = _extract(stated_working_language='english')
    assert agent.team_speaks_user_language(extract) is True
    assert await agent.location_rejection_reason(extract) == ''


async def test_a_stated_foreign_working_language_rejects_it():
    assert await agent.location_rejection_reason(_extract(stated_working_language='polish')) != ''


async def test_an_english_requirement_alone_decides_nothing():
    '''Exadel: "English level Professional proficiency / Fluent" is not the team's language.'''
    extract = _extract(language_requirement='english')
    assert agent.team_speaks_user_language(extract) is None


async def test_no_estimate_keeps_the_job_and_warns():
    extract = _with_estimate(_extract(), 'failed', {})
    extract['location_gate_needs_team_language'] = True
    assert await agent.location_rejection_reason(extract) == ''
    assert any(w.startswith('Team language unknown') for w in agent.working_language_warnings(extract))


async def test_an_area_wide_posting_is_kept_whatever_the_team_speaks():
    extract = _with_estimate(_extract(residency_scope='area_wide'), 'verified', {'polish': 1.0})
    assert await agent.location_rejection_reason(extract) == ''


async def test_a_place_the_user_would_live_in_never_reads_the_team_language():
    '''Canada/French: the exempt list wins before any language is read (Reject Excluded Location).'''
    extract = _with_estimate(_extract(location='Canada (Remote)'), 'verified', {'french': 1.0})
    assert await agent.location_rejection_reason(extract) == ''
    assert not await agent.location_gate_needs_team_language(extract)


async def test_a_non_eu_deny_country_is_rejected_whatever_the_team_speaks():
    extract = _with_estimate(_extract(location='United Kingdom (Remote)'), 'verified', {'english': 1.0})
    assert await agent.location_rejection_reason(extract) == 'United Kingdom'


async def test_the_gate_needs_the_team_language_only_for_a_silent_remote_deny_country():
    assert await agent.location_gate_needs_team_language(_extract())
    assert not await agent.location_gate_needs_team_language(_extract(residency_scope='area_wide'))
    assert not await agent.location_gate_needs_team_language(_extract(location='Spain (Remote)'))


async def test_resolve_role_languages_asks_only_when_needed(monkeypatch):
    prompts = _model(monkeypatch, _answer([('polish', 1)], ['Header location: Poland']))
    stated = _extract(stated_working_language='english')
    await agent.resolve_role_languages(_candidate(), stated, _page(EXADEL_PAGE), {})
    assert prompts == [] and 'role_languages_estimate' not in stated

    extract = _extract()
    await agent.resolve_role_languages(_candidate(), extract, _page(EXADEL_PAGE), {})
    assert extract['location_gate_needs_team_language'] is True
    assert extract['role_languages_estimate']['languages'] == {'polish': 1.0}
    assert len(prompts) == 1
    assert (await agent.apply_hard_rules(_candidate(), extract)) is not None


def test_the_rater_is_told_a_required_language_is_only_required():
    extract = _with_estimate(_extract(likely_spoken_languages={'polish': 0.85, 'english': 0.15}),
                             'verified', {'polish': 0.8, 'english': 0.2})
    text = agent.format_extract_text(_candidate(), extract)
    assert 'posting requires: english' in text
    assert 'posting states working language' not in text
    assert 'Expected team languages: polish 80%, english 20% (model estimate' in text


def test_an_english_estimate_is_a_pro_and_relabels_the_local_split():
    extract = _with_estimate(_extract(likely_spoken_languages={'polish': 0.85, 'english': 0.15}),
                             'verified', {'english': 0.9, 'polish': 0.1})
    assert agent.deterministic_pros(extract) == ['Team likely works in English (model estimate)']
    warnings = agent.working_language_warnings(extract)
    assert any(w.startswith('Local language:') for w in warnings), warnings
    assert not any(w.startswith('Expected team languages') for w in warnings)
