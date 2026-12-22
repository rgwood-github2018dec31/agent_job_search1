import functools
import os
import re
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import agentic_job_search.preferences as preferences
import agentic_job_search.tools_generic as tools
import pytest
import requests
from agentic_job_search import (
    agent,
    applied_organizations,
    company_domain,
    company_overlap,
    evidence,
    fx,
    linkedin_exa,
    linkedin_page,
    linkedin_signed_out,
    location,
    location_review,
    model_roles,
    organization_search,
    posting_age,
    role_languages_estimate,
    salary,
    salary_estimate,
    scrape_openrouter,
    search_query_yield,
    triage,
    web_search,
)
from agentic_job_search.agent import load_env
from agentic_job_search.config import COMPANY_BLACKLIST_EXPIRY_DAYS

load_env()

# Fixed preferences for the whole suite. Tests must never read the real run_dir/preferences.yaml —
# that file is personal and machine-local, so depending on it would make results differ per
# developer and silently change when someone edits their own job-search settings.
TEST_PREFERENCES = {
    # Stage 2's stay on each page and its pause between jobs, zeroed so the suite does not sleep
    # (see _no_human_pacing for the Stage 1b delays).
    'pacing': {'page_dwell_seconds': [0, 0], 'inter_job_delay_seconds': [0, 0],
               'signed_out_request_interval_seconds': [0, 0]},
    # Deliberately nonexistent: every test passes an explicit directory, and this makes sure a
    # test that forgets to can never glob or rename PDFs in the developer's own ~/Downloads.
    'save_dir': '/nonexistent/test-save-dir',
    'search_regions': [
        {'name': 'Testland', 'linkedin_location': 'Testland'},
        {'name': 'Test Union', 'linkedin_location': 'Test Union'},
    ],
    'sponsorship_required_in': ['United States'],
    'languages': ['english'],
    'reject_required_degrees': ['master', 'phd'],
    # Fictional places, so no test can depend on the real classifier or on real geography.
    # 'Blockedland' is on the deny list; 'Testville'/'Exampleton' are exempt; anything else
    # reaches the classifier, which tests stub via the `stub_location_classifier` fixture.
    # PROPER NAMES, like the real config: these lists are matched case-sensitively, so a lowercase
    # fixture would test a matching rule production does not have.
    # Three lists plus the commute axis. Fictional places wherever the test is about the
    # MECHANISM; real countries only where a test is about geography the gate must actually know.
    'locations': {
        'would_live_here': ['Testville', 'Exampleton', 'Spain', 'Portugal', 'Italy', 'Greece', 'Canada'],
        'would_not_live_here': [
            'Blockedland', 'Germany', 'Ireland', 'Poland', 'Sweden', 'Romania', 'France',
            'Netherlands', 'United Kingdom', 'Serbia', 'Norway', 'Switzerland', 'Bulgaria',
            'Czechia', 'Lithuania', 'Austria', 'Estonia', 'Finland',
        ],
        'not_yet_bucketed': [],
        'would_commute_here': ['Testville', 'Exampleton', 'Barcelona'],
    },
    'hybrid': {
        'rating_cap': 3,
    },
    'titles': {
        'prefer': 'Prefer INDIVIDUAL CONTRIBUTOR titles (Principal / Staff / Lead / Senior).',
        'exclude': ['Manager', 'Head of', 'Director', 'VP'],
    },
    'relocation_note': 'Relocating within the EU is acceptable for a remote role.',
    'companies': {
        # Fake companies only. The `added` date is recomputed per run so the active entry never
        # ages past COMPANY_BLACKLIST_EXPIRY_DAYS and starts silently passing tests.
        'blacklist': [
            {'name': 'Blocked Corp', 'reason': 'test entry', 'added': date.today().isoformat()},
            {
                'name': 'Lapsed Corp', 'reason': 'expired test entry',
                'added': (date.today() - timedelta(days=COMPANY_BLACKLIST_EXPIRY_DAYS + 1)).isoformat(),
            },
        ],
    },
}


# Fictional-but-shaped geography for the location classifier. Unit tests must never reach the
# real MCP tool server: it costs money, needs a network, and would make the suite's verdict depend
# on a third party. Note the classifier fails OPEN, so an unstubbed test would have *passed* while
# silently making a live call on every job -- which is exactly the "a skip that never becomes a
# pass" shape docs/requirements.md (Tests must be able to fail) warns about, one layer down.
# Fictional-but-shaped geography for the location classifier. Unit tests must never reach the
# real MCP tool server: it costs money, needs a network, and would make the suite's verdict depend
# on a third party. Note the classifier fails OPEN, so an unstubbed test would have *passed* while
# silently making a live call on every job -- the "a skip that never becomes a pass" shape one
# layer down.
#
# Each entry maps a name to (country, region, local language). Cities resolve to their country,
# because the real classifier returns COUNTRIES -- a stub that returned 'berlin' as a country
# would let a test pass against behaviour the production path never produces.
FAKE_GEOGRAPHY = {
    'Canada': ('Canada', 'north_america', 'english'),
    'Quebec': ('Canada', 'north_america', 'french'),
    'Montreal': ('Canada', 'north_america', 'french'),
    'United States': ('United States', 'north_america', 'english'),
    'Germany': ('Germany', 'western_europe', 'german'),
    'Berlin': ('Germany', 'western_europe', 'german'),
    'Stuttgart': ('Germany', 'western_europe', 'german'),
    'Munich': ('Germany', 'western_europe', 'german'),
    'Netherlands': ('Netherlands', 'western_europe', 'dutch'),
    'Amsterdam': ('Netherlands', 'western_europe', 'dutch'),
    'Ireland': ('Ireland', 'western_europe', 'english'),
    'Dublin': ('Ireland', 'western_europe', 'english'),
    'United Kingdom': ('United Kingdom', 'western_europe', 'english'),
    'UK': ('United Kingdom', 'western_europe', 'english'),
    'France': ('France', 'western_europe', 'french'),
    'Paris': ('France', 'western_europe', 'french'),
    'Nice': ('France', 'southern_europe', 'french'),
    'Toulouse': ('France', 'southern_europe', 'french'),
    'Spain': ('Spain', 'southern_europe', 'spanish'),
    'Barcelona': ('Spain', 'southern_europe', 'spanish'),
    'Portugal': ('Portugal', 'southern_europe', 'portuguese'),
    'Greece': ('Greece', 'southern_europe', 'greek'),
    'Poland': ('Poland', 'eastern_europe', 'polish'),
    'Czechia': ('Czechia', 'eastern_europe', 'czech'),
    'Prague': ('Czechia', 'eastern_europe', 'czech'),
    'Sweden': ('Sweden', 'northern_europe', 'swedish'),
    # An exonym pair: the posting says one, the list may say the other.
    'Sevilla': ('Spain', 'southern_europe', 'spanish'),
    'Seville': ('Spain', 'southern_europe', 'spanish'),
    'Torino': ('Italy', 'southern_europe', 'italian'),
    # A rejected-region place whose exonym is the only thing that can rescue it.
    'München': ('Germany', 'western_europe', 'german'),
    'Bulgaria': ('Bulgaria', 'eastern_europe', 'bulgarian'),
    'Lithuania': ('Lithuania', 'eastern_europe', 'lithuanian'),
    'Romania': ('Romania', 'eastern_europe', 'romanian'),
    'Bucharest': ('Romania', 'eastern_europe', 'romanian'),
    'Italy': ('Italy', 'southern_europe', 'italian'),
    'Rome': ('Italy', 'southern_europe', 'italian'),
    # Non-EU countries in rejected regions. These are the four the "a silent remote posting in an
    # EU country is assumed remote-from-the-EU" default deliberately does NOT cover, so the stub
    # has to be able to name them or the counterpart test proves nothing.
    'Serbia': ('Serbia', 'eastern_europe', 'serbian'),
    'Belgrade': ('Serbia', 'eastern_europe', 'serbian'),
    'Norway': ('Norway', 'northern_europe', 'norwegian'),
    'Oslo': ('Norway', 'northern_europe', 'norwegian'),
    'Switzerland': ('Switzerland', 'western_europe', 'german'),
    'Zurich': ('Switzerland', 'western_europe', 'german'),
}

# Word boundaries, because 'nice' is inside 'Venice' and 'uk' is inside almost everything. The
# production classifier is an LLM and has no such problem; the stub must not invent one.
# Case-insensitive so the keys can stay proper names: folding happens at the comparison, and
# `_GEO_KEYS` maps a folded match back to the name as written.
_GEO_RE = re.compile(
    r'\b(' + '|'.join(sorted((re.escape(n) for n in FAKE_GEOGRAPHY), key=len, reverse=True)) + r')\b',
    re.IGNORECASE,
)
_GEO_KEYS = {name.casefold(): name for name in FAKE_GEOGRAPHY}


# Other names a place goes by, for the alias tier. The real classifier returns these for every
# location; the stub only needs them where a test turns on an exonym.
FAKE_EXONYMS = {
    'Sevilla': ['Seville', 'Sevilla'],
    'Seville': ['Seville', 'Sevilla'],
    'Torino': ['Turin', 'Torino'],
    'Munich': ['Munich', 'München'],
    'München': ['Munich', 'München'],
}


# Multi-country areas: an offer of one of these is an unrejected option in its own right.
FAKE_BROAD_AREAS = ('European Union', ' EU ', 'EMEA', 'anywhere', 'worldwide', 'across Europe')


def fake_classify(text):
    '''Every COUNTRY named in `text`, first mention first, deduped. Unmatched text names none.'''
    haystack = ' '.join(str(text or '').split())
    names = [_GEO_KEYS[match.group(1).casefold()] for match in _GEO_RE.finditer(haystack)]
    countries, regions, language = [], [], ''
    for name in names:
        country, region, place_language = FAKE_GEOGRAPHY[name]
        if not language:
            language = place_language
        if country in countries:
            continue
        countries.append(country)
        regions.append(region)
    # 'across europe' qualifies a single anchored country ("Berlin, Germany (Remote across
    # Europe)") rather than offering the whole area, so it only counts when no country is named.
    folded = f' {haystack.casefold()} '
    broad = any(area.casefold() in folded for area in FAKE_BROAD_AREAS[:4]) or (
        not countries and any(area.casefold() in folded for area in FAKE_BROAD_AREAS)
    )
    # `place_names` must be present, or every test exercises a contract production does not have.
    # The stub returns the matched names as written plus their country, which is enough shape for
    # the alias tier: a test wanting a real exonym pair adds it to FAKE_EXONYMS above.
    place_names = []
    for name in names:
        place_names += [name, FAKE_GEOGRAPHY[name][0]]
        place_names += FAKE_EXONYMS.get(name, [])
    return {
        'countries': countries, 'regions': regions, 'broad_area': broad,
        # The stub answers with a CERTAIN distribution. The split is exercised where it belongs --
        # against `language_shares` and the warning threshold -- not by faking one here.
        'likely_spoken_languages': {language: 1.0} if language else {},
        'place_names': list(dict.fromkeys(place_names)),
        'source': 'stub',
    }


@pytest.fixture(autouse=True)
def _no_archive_pacing(monkeypatch):
    '''The archive's own gap between requests, zeroed so the suite does not sleep; no refusal carried over.'''
    monkeypatch.setattr(linkedin_signed_out, 'archive_pacer', linkedin_signed_out.SignedOutPacer(lambda: (0, 0)))
    monkeypatch.setattr(linkedin_signed_out, '_archive_refused', '')


@pytest.fixture(autouse=True)
def _no_duplicate_listings_carried_over(monkeypatch):
    '''Collapse Duplicate Listings is per run: a listing queued in one test is not a twin in the next.'''
    monkeypatch.setattr(tools, '_queued_listing_keys', {})
    monkeypatch.setattr(tools, '_duplicate_listings', {})


@pytest.fixture(autouse=True)
def _every_model_task_on_its_default_side():
    '''Choose Model Per Task is run-scoped state: a side one test switches is back to its default for the next.'''
    model_roles.reset_sides()
    yield
    model_roles.reset_sides()


@pytest.fixture(autouse=True)
def _no_real_pdf_model_calls(monkeypatch, request):
    '''The two PDF tasks ask OpenRouter first (2026-12-16). Unit tests see that call fail, so the Anthropic
    path a test mocks is the one that answers; a test of the OpenRouter path patches the helper itself.'''
    if request.node.get_closest_marker('live_agent_claude') or request.node.get_closest_marker('live'):
        return

    async def refuse(prompt):
        raise RuntimeError('unit test: no real OpenRouter call for a PDF task')

    monkeypatch.setattr(tools, '_applied_metadata_openrouter', refuse)
    monkeypatch.setattr(tools, '_categorize_openrouter', refuse)


@pytest.fixture(autouse=True)
def _no_real_web_fetch(monkeypatch, request):
    '''No test may make a real (billed) web_fetch through the OpenRouter tool server unless marked network.'''
    if request.node.get_closest_marker('network'):
        return

    async def refuse(url, tool, args, timeout_seconds=None):
        raise AssertionError(f'test made a real {tool} call to {url} with {args}: patch linkedin_exa.call_mcp_tool')

    monkeypatch.setattr(linkedin_exa, 'call_mcp_tool', refuse)


@pytest.fixture(autouse=True)
def _no_real_linkedin_request(request, monkeypatch):
    '''A unit test never reaches LinkedIn or the archive. Job and company pages are read with a plain
    GET by default (2026-11-06), so a test that forgets to stub the read would otherwise fetch a real page.
    Other hosts pass through; `network`-marked tests are exempt.'''
    if request.node.get_closest_marker('network'):
        return
    real_get = requests.get

    def guarded_get(url, *args, **kwargs):
        if any(host in str(url) for host in ('linkedin.com', 'archive.org')):
            raise AssertionError(f'a unit test made a real LinkedIn or archive request: GET {url}')
        return real_get(url, *args, **kwargs)

    monkeypatch.setattr(requests, 'get', guarded_get)


@pytest.fixture(autouse=True)
def stub_location_classifier(monkeypatch):
    '''Autouse: no unit test may reach the real classifier. Returns the call log for assertions.

    Patches the binding the production path actually uses (agent imported the name at module
    load), and separately blocks the network underneath the real classifier so a test that calls
    `location.classify_location` directly still cannot escape. Tests exercising the real
    classifier monkeypatch `chat_openrouter` themselves, which wins over this.
    '''
    calls = []

    async def _fake(text):
        calls.append(text)
        return fake_classify(text)

    async def _no_network(*args, **kwargs):
        raise AssertionError('a unit test tried to reach the OpenRouter MCP server')

    monkeypatch.setattr(agent, 'classify_location', _fake)
    monkeypatch.setattr('agentic_job_search.location.chat_openrouter_tool', _no_network)
    return calls


_REAL_LOAD_PREFERENCES = preferences.load_preferences


@pytest.fixture
def real_load_preferences():
    '''The unpatched loader, for tests that exercise file loading itself.'''
    return _REAL_LOAD_PREFERENCES


@pytest.fixture(autouse=True)
def stub_evidence_relocation(monkeypatch):
    '''Autouse: no unit test may reach the real evidence relocation model.

    The stub is a faithful relocator for test fixtures that cite nothing: it points at the claimed
    VALUE itself when the value is written in the source, and at nothing otherwise. So a fake
    extract whose fields are on its fake page passes, and one whose fields are not is rejected,
    exactly as production would after regex search. Tests about relocation override this.
    '''
    async def relocate_by_value(call_site, subject, claims, source, stage_stats):
        found = {}
        for i, claim in enumerate(claims):
            value = str(claim.value)
            found[str(i)] = value if evidence.find_quote(value, source) else ''
        return found, 'conftest stub relocation'
    monkeypatch.setattr(evidence, '_find_missing_cited_passages', relocate_by_value)


@pytest.fixture(autouse=True)
def _fixed_preferences(monkeypatch):
    '''Pin preferences for every test, and block reads of the real preferences file.'''
    merged = preferences._deep_merge(preferences.DEFAULT_PREFERENCES, TEST_PREFERENCES)
    monkeypatch.setattr(preferences, '_cache', merged)
    monkeypatch.setattr(
        preferences, 'load_preferences',
        lambda force_reload=False: merged,
    )
    # Fresh per test: the warn-once set would otherwise make a warning assertion depend on
    # whether an earlier test happened to touch the same blacklist entry.
    monkeypatch.setattr(preferences, '_warned_blacklist_entries', set())
    yield


@pytest.fixture(autouse=True)
def _no_page_two_pacing_or_real_yield_history(monkeypatch, tmp_path):
    '''Read Results Page 2 waits like a person, and Search Query Yield reads and writes run_dir:
    neither may happen in a unit test.'''
    monkeypatch.setattr(scrape_openrouter, 'SCRAPER_INTER_ACTION_DELAY_SECONDS', (0.0, 0.0))
    monkeypatch.setattr(scrape_openrouter, 'SCRAPER_PAGE_TURN_WAIT_SECONDS', (0.0, 0.0))
    monkeypatch.setattr(search_query_yield, 'SEARCH_QUERY_YIELD_PATH', tmp_path / 'search_query_yield.yaml')
    monkeypatch.setattr(tools, '_page_yields', [])


@pytest.fixture(autouse=True)
def _no_human_pacing(monkeypatch):
    """Zero the scraper's human-emulation delays for every test.

    The real values are tens of seconds per query — deliberately, since they protect a live
    LinkedIn account — which would make the suite take minutes and look like a hang. Zeroing
    them here rather than in each test means a newly added pacing pause can never silently
    stall the suite.
    """
    for name in (
        'SCRAPER_INTER_SEARCH_DELAY_SECONDS',
        'SCRAPER_INTER_QUERY_DELAY_SECONDS',
        'COMPANY_ABOUT_PAGE_DELAY_SECONDS',
    ):
        monkeypatch.setattr(agent, name, (0.0, 0.0))
    yield


@pytest.fixture(autouse=True)
def _reset_countries_seen():
    """The run-scoped country accumulator must not leak between tests.

    Same shape as _reset_scraper_run_state below, and as the _startup_ui_alerts bug docs/requirements.md
    (Tests must be able to fail) calls the most-repeated one in this project: a module global that a run resets, but a test
    does not, so the second test sees the first one's data.
    """
    location.reset_countries_seen()
    yield
    location.reset_countries_seen()


@pytest.fixture(autouse=True)
def _isolated_location_cache(monkeypatch, tmp_path):
    """No test may read the developer's real run_dir/location_cache.yaml.

    Until `region_disagreements()` existed nothing read the cache in aggregate, so the real file
    leaking in was invisible; the moment something did, a unit test started asserting on whatever
    locations happened to be on this machine.
    """
    monkeypatch.setattr(location, 'LOCATION_CACHE_PATH', tmp_path / 'location_cache.yaml')
    monkeypatch.setattr(location, '_cache', {})


@pytest.fixture(autouse=True)
def _isolated_salary_cache(monkeypatch, tmp_path):
    """No test may read or write the developer's real run_dir/salary_cache.yaml.

    Same reasoning as the location cache: a leaked real cache makes a unit test assert on whatever
    salary strings this machine happened to see.
    """
    monkeypatch.setattr(salary, 'SALARY_CACHE_PATH', tmp_path / 'salary_cache.yaml')
    monkeypatch.setattr(salary, '_cache', {})


@pytest.fixture(autouse=True)
def stub_salary_classifier(monkeypatch):
    '''Autouse: no unit test may escalate a salary string to the real model.

    The classifier FAILS OPEN toward `unclassified`, so without this an unstubbed test would pass
    while making a live, paid call and nothing would look wrong — the same shape as the location
    stub below it. Tests exercising the escalation path patch `chat_openrouter` themselves, which
    wins over this.
    '''
    async def _no_network(*args, **kwargs):
        raise AssertionError('a unit test tried to reach the OpenRouter MCP server')

    monkeypatch.setattr('agentic_job_search.salary.chat_openrouter_tool', _no_network)
    monkeypatch.setattr('agentic_job_search.salary.chat_openrouter', _no_network)


@pytest.fixture(autouse=True)
def _isolated_fx_cache(monkeypatch, tmp_path):
    """No test may read or write the developer's real run_dir/fx_rates_cache.yaml, and none may
    inherit another test's loaded table or its once-per-run fetch attempt."""
    monkeypatch.setattr(fx, 'FX_RATES_CACHE_PATH', tmp_path / 'fx_rates_cache.yaml')
    fx.reset_run_state()
    yield
    fx.reset_run_state()


@pytest.fixture(autouse=True)
def _isolated_company_identities(monkeypatch, tmp_path):
    '''No test may read or write the real run_dir/company_identities.yaml, or ask the real model.

    The lookup FAILS OVER to the name match, so without the stub an unstubbed test would pass
    while making a live, paid call. Tests of the lookup patch `chat_openrouter` themselves.
    The run-scoped match state is cleared too, so one test's identities cannot reach the next.
    '''
    async def _no_network(*args, **kwargs):
        raise AssertionError('a unit test tried to reach the OpenRouter MCP server')

    monkeypatch.setattr(company_domain, 'COMPANY_IDENTITY_CACHE_PATH', tmp_path / 'company_identities.yaml')
    monkeypatch.setattr(linkedin_page, 'COMPANY_ABOUT_FAILURES_DIR', tmp_path / 'about_page_failures')
    monkeypatch.setattr(company_domain, '_cache', None)
    monkeypatch.setattr(company_domain, 'chat_openrouter_tool', _no_network)
    monkeypatch.setattr(tools, '_applied_records', {})
    monkeypatch.setattr(tools, '_applied_name_index', {})
    monkeypatch.setattr(tools, '_applied_titles', {})


@pytest.fixture(autouse=True)
def _isolated_organization_search(monkeypatch, tmp_path):
    '''No test may read or write the real applied_organizations.yaml or organization_matches.yaml,
    or run a real (paid) web search or org-search model call. Tests of them patch these themselves.'''
    async def _no_web_search(*args, **kwargs):
        raise AssertionError('a unit test tried to run a web search')

    async def _no_model(*args, **kwargs):
        raise AssertionError('a unit test tried to ask the OpenRouter MCP server')

    monkeypatch.setattr(applied_organizations, 'APPLIED_ORGANIZATIONS_PATH', tmp_path / 'applied_organizations.yaml')
    monkeypatch.setattr(applied_organizations, 'SAVED_POSTINGS_ROOT', tmp_path)
    monkeypatch.setattr(organization_search, 'ORGANIZATION_MATCHES_PATH', tmp_path / 'organization_matches.yaml')
    monkeypatch.setattr(web_search, 'call_mcp_tool', _no_web_search)
    monkeypatch.setattr(applied_organizations, 'chat_openrouter_tool', _no_model)
    monkeypatch.setattr(organization_search, 'chat_openrouter_tool', _no_model)
    monkeypatch.setattr(company_overlap, 'COMPANY_OVERLAP_VERDICTS_PATH', tmp_path / 'company_overlap_verdicts.yaml')
    monkeypatch.setattr(company_overlap, 'chat_openrouter_tool', _no_model)
    monkeypatch.setattr(posting_age, 'chat_openrouter_tool', _no_model)
    company_overlap.counts.clear()
    monkeypatch.setattr(tools, '_applied_overlap_index', {})


@pytest.fixture(autouse=True)
def _isolated_salary_estimate_cache(monkeypatch, tmp_path):
    """No test may read or write the developer's real run_dir/salary_estimate_cache.yaml."""
    monkeypatch.setattr(salary_estimate, 'SALARY_ESTIMATE_CACHE_PATH', tmp_path / 'salary_estimate_cache.yaml')
    monkeypatch.setattr(salary_estimate, '_cache', {})


@pytest.fixture(autouse=True)
def _isolated_role_languages_estimate(monkeypatch, tmp_path):
    '''No test may read or write run_dir/role_languages_estimate_cache.yaml, or ask the real model.

    The estimate fails open (no estimate), so a raising stub would pass quietly: a test that needs an
    answer replaces `chat_openrouter_tool` itself.'''
    async def _no_model(*args, **kwargs):
        raise AssertionError('a unit test tried to ask the OpenRouter MCP server for role languages')

    monkeypatch.setattr(role_languages_estimate, 'ROLE_LANGUAGES_ESTIMATE_CACHE_PATH',
                        tmp_path / 'role_languages_estimate_cache.yaml')
    monkeypatch.setattr(role_languages_estimate, '_cache', {})
    monkeypatch.setattr(role_languages_estimate, 'chat_openrouter_tool', _no_model)


@pytest.fixture(autouse=True)
def stub_fx_fetch(monkeypatch):
    '''Autouse: no unit test may fetch exchange rates from the real service.

    A call COUNT checked at teardown rather than a raising stub, deliberately: `fx.rates_for`
    fails open, so a stub that raised would be caught, logged, and the test would pass anyway.
    Tests exercising the fetch patch `fx._http_get` themselves, which wins over this.
    '''
    calls: list = []

    def _recorded(url, params):
        calls.append((url, params))
        raise ConnectionError('a unit test tried to reach the exchange-rate service')

    monkeypatch.setattr(fx, '_http_get', _recorded)
    yield calls
    assert calls == [], f'a unit test tried to reach the exchange-rate service: {calls}'


@pytest.fixture(autouse=True)
def stub_salary_estimator(monkeypatch):
    '''Autouse: no unit test may ask the real model for a pay estimate.

    Counted and checked at teardown for the same reason as `stub_fx_fetch`: `estimate_salary`
    fails open, so a raising stub alone cannot fail a test. Tests exercising the estimator patch
    `salary_estimate.chat_openrouter_tool` (or `agent.estimate_salary`) themselves.
    '''
    calls: list = []

    async def _recorded(prompt, *args, **kwargs):
        calls.append(prompt)
        raise ConnectionError('a unit test tried to reach the OpenRouter MCP server')

    monkeypatch.setattr(salary_estimate, 'chat_openrouter_tool', _recorded)
    yield calls
    assert calls == [], f'a unit test asked the real model for {len(calls)} pay estimate(s)'


@pytest.fixture(autouse=True)
def _isolated_raw_postings(monkeypatch, tmp_path):
    """No test may write into — or prune — the developer's real run_dir/raw_postings/.

    prune_raw_postings() deletes directories, so a test that forgot would delete real captures.
    """
    monkeypatch.setattr(tools, 'RAW_POSTINGS_DIR', tmp_path / 'raw_postings')


@pytest.fixture(autouse=True)
def _isolated_rating_inputs(monkeypatch, tmp_path):
    """No test may write the rater's inputs into the developer's real run_dir/rating_inputs/."""
    from agentic_job_search import agent, rating_inputs
    monkeypatch.setattr(agent, 'RATING_INPUTS_DIR', tmp_path / 'rating_inputs')
    monkeypatch.setattr(rating_inputs, '_saved', {})


# Markers whose tests are meant to reach the local LLM MCP servers.
LIVE_MARKERS = ('live', 'live_agent_claude', 'network')


@pytest.fixture(autouse=True)
def _no_llm_server(request, monkeypatch):
    '''No unit test may reach the LLM MCP servers, by any route: every chat_openrouter and
    generate_local call goes through triage.call_mcp_tool, so it is blocked there.

    The per-module guards above each cover one import of chat_openrouter. On 2026-10-28 a test of
    the applied-company match got past them all and made a real, paid OpenRouter call whenever
    :8006 was up; inside the sandbox the call failed instead, and the test passed by accident.
    Tests that patch triage.call_mcp_tool themselves win over this; live tests are exempt.
    '''
    if any(request.node.get_closest_marker(marker) for marker in LIVE_MARKERS):
        return

    async def _no_network(url, tool_name, *args, **kwargs):
        raise AssertionError(f'a unit test tried to reach the LLM MCP server: {tool_name} at {url}')

    monkeypatch.setattr(triage, 'call_mcp_tool', _no_network)


@pytest.fixture(autouse=True)
def _extractor_gate_fields(request, monkeypatch):
    '''The run loop's Ask Gate Fields leaves the extractor's values in place: a test of Stage 2 sets the gate
    fields in its canned extract and means them. tests/test_gate_fields.py tests the module itself, and a
    test of the wiring patches gate_fields.ask_gate_fields back in.'''
    if any(request.node.get_closest_marker(marker) for marker in LIVE_MARKERS):
        return

    async def _keep_extractor_values(candidate, extract, page, stage_stats):
        return {}

    monkeypatch.setattr(agent, 'ask_gate_fields', _keep_extractor_values)


@pytest.fixture(autouse=True)
def _unpinned_scraper_provider(monkeypatch):
    '''No test may reach the OpenRouter MCP server to choose a scraper endpoint: Stage 1b runs
    unpinned. Tests of the pin itself build a ProviderPin and patch call_mcp_tool.'''
    async def _unpinned(model):
        return scrape_openrouter.ProviderPin(model)

    monkeypatch.setattr(scrape_openrouter, 'pin_scraper_provider', _unpinned)


@pytest.fixture(autouse=True)
def _no_scraper_nudge(monkeypatch):
    '''A canned scraper conversation ends on a text-only reply; with the nudge on, every such test
    would need one more reply that says nothing about what it tests. Tests of the nudge itself set
    SCRAPER_NO_TOOL_NUDGES back.'''
    monkeypatch.setattr(scrape_openrouter, 'SCRAPER_NO_TOOL_NUDGES', 0)


@pytest.fixture(autouse=True)
def _isolated_linkedin_page(monkeypatch, tmp_path):
    '''No test may write the real company_assets/ or linkedin_page_sections.yaml, or fetch an asset
    or classify a page section over the network. Tests exercising those patch them themselves.'''
    monkeypatch.setattr(linkedin_page, 'COMPANY_ASSETS_DIR', tmp_path / 'company_assets')
    monkeypatch.setattr(linkedin_page, 'PAGE_SECTIONS_PATH', tmp_path / 'linkedin_page_sections.yaml')

    def _no_fetch(*args, **kwargs):
        raise AssertionError('a unit test tried to fetch a page asset over the network')

    async def _no_classifier(*args, **kwargs):
        raise AssertionError('a unit test tried to reach the page-section classifier')

    monkeypatch.setattr(linkedin_page, '_http_get', _no_fetch)
    monkeypatch.setattr(linkedin_page, 'chat_openrouter_tool', _no_classifier)


@pytest.fixture(autouse=True)
def _isolated_location_recommendations(monkeypatch, tmp_path):
    """No test may read or write the developer's real run_dir/location_recommendations.yaml.

    Autouse for the same reason `save_dir` points at /nonexistent above: a test that forgets would
    silently rewrite a file holding the user's own accept/reject decisions.
    """
    monkeypatch.setattr(
        location_review, 'LOCATION_RECOMMENDATIONS_PATH', tmp_path / 'location_recommendations.yaml'
    )


@pytest.fixture(autouse=True)
def _isolated_recruiter_notifications(monkeypatch, tmp_path):
    """No test may read or write the developer's real run_dir/recruiter_notifications.yaml.

    Autouse for the same reason as the two fixtures above: a test that forgot would decide whether
    a real posting is a repost from whatever happens to be on this machine, and a test that RECORDS
    would append to it. Both directions are silent.
    """
    monkeypatch.setattr(tools, 'RECRUITER_NOTIFICATIONS_PATH', tmp_path / 'recruiter_notifications.yaml')


@pytest.fixture(autouse=True)
def _isolated_eval_error_releases(monkeypatch, tmp_path):
    """No test may touch the developer's real run_dir/eval_error_releases.yaml or processed_jobs/.

    A Stage 2 test whose evaluation errors now RELEASES the job, which deletes its processed-job
    record: against the real directory that would un-process a real job with the same id.
    """
    monkeypatch.setattr(tools, 'EVAL_ERROR_RELEASES_PATH', tmp_path / 'eval_error_releases.yaml')
    monkeypatch.setattr(tools, 'PROCESSED_JOBS_DIR', tmp_path / 'processed_jobs')


@pytest.fixture(autouse=True)
def _isolated_notification_outbox(monkeypatch, tmp_path):
    '''No test may read or write the developer's real run_dir/notification_outbox.yaml.'''
    from agentic_job_search import agent
    monkeypatch.setattr(agent, 'NOTIFICATION_OUTBOX_PATH', tmp_path / 'notification_outbox.yaml')


@pytest.fixture(autouse=True)
def _reset_scraper_run_state(monkeypatch):
    '''Clear Stage 1b module state that run_scraper writes, so tests cannot leak into each other.

    run_scraper sets tools._current_query as it goes; a test that ran it left the last query set,
    and a later queue_candidate test then attributed its candidate to that stale value.
    '''
    monkeypatch.setattr(tools, '_current_query', None)
    yield


@functools.lru_cache(maxsize=1)
def _claude_available() -> bool:
    '''Whether a live Claude call can actually be made.

    ANTHROPIC_API_KEY alone is the wrong question: the Agent SDK authenticates through the
    logged-in Claude Code CLI, so a developer machine with no API key at all can still make live
    calls — and gating on the env var silently skipped every live test there. Probe the CLI the
    SDK would actually spawn instead, and fall back to the env var for API-key setups (CI).
    '''
    if os.environ.get('ANTHROPIC_API_KEY'):
        return True
    try:
        import claude_agent_sdk

        bundled = Path(claude_agent_sdk.__file__).parent / '_bundled' / 'claude'
        cli = str(bundled) if bundled.exists() else shutil.which('claude')
    except Exception:
        return False
    if not cli:
        return False
    # `--version` does not authenticate, so confirm the CLI can reach the API with a trivial
    # prompt. Cached, so this costs one short call per pytest session at most.
    try:
        completed = subprocess.run(
            [str(cli), '-p', 'hi', '--max-turns', '1'],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception:
        return False
    return completed.returncode == 0


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker('live_agent_claude') and not _claude_available():
        pytest.skip('Skipping: Claude not available (no API key and CLI cannot reach the API)')
