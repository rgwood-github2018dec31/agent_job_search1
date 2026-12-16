'''Job Reference (`linkedin:<id>[,<id>...]`) and the short run-log lines built on it (2026-12-16).'''
import ast
import logging
from pathlib import Path

import pytest
from agentic_job_search import job_page_prefetch, linkedin_exa
from agentic_job_search.company_domain import CompanyIdentity
from agentic_job_search.job_reference import candidate_reference, job_reference, site_job_references

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Lines that must keep the pre-2026-12-16 form: they read run logs written before Job Reference.
OLD_LOG_FORMAT_READERS = {
    ('scripts/job_trace_report.py', "f'job {job_id}:'"),
    ('scripts/job_trace_report.py', "f'Pay display: job {job_id}'"),
    ('scripts/job_trace_report.py', "f'Extract signal: job {job_id}'"),
}
# Text that is not a log line and keeps its words (the user asked for the logs, 2026-12-16): Telegram warnings
# the user reads, a placeholder URL, and the archived page's own <title>.
NOT_LOG_TEXT = {
    ('src/agentic_job_search/agent.py', 'f"Likely repost of job {repost.get(\'job_id\', \'\')}"'),
    ('src/agentic_job_search/agent.py', 'f"Same role as job {prior.get(\'job_id\', \'\')}, notified {prior.get(\'notified\', \'\')}"'),
    ('src/agentic_job_search/tools_generic.py', "f'({site} job {job_id})'"),
    ('src/agentic_job_search/minimal_archive.py', 'f\'{meta.get("company", "")} — job {meta.get("job_id", "")}\''),
}
# Text right before an interpolated job id that marks the old forms: `job 123`, `job(s) 123`, `linkedin=123`.
OLD_FORM_PREFIXES = ('job ', 'job(s) ', 'linkedin=', 'linkedin/')


def test_one_id():
    assert job_reference('linkedin', '4500848539') == 'linkedin:4500848539'
    assert job_reference('linkedin', 4500848539) == 'linkedin:4500848539'


def test_several_ids_share_the_source():
    assert job_reference('linkedin', ['4500848539', '4500824788']) == 'linkedin:4500848539,4500824788'


def test_a_record_with_no_site_is_linkedin():
    assert job_reference(None, '1') == 'linkedin:1'
    assert candidate_reference({'job_id': '7'}) == 'linkedin:7'
    assert candidate_reference({'site': 'indeed', 'job_id': '7'}) == 'indeed:7'


def test_pairs_group_by_site():
    assert site_job_references([('linkedin', '1'), ('indeed', '3'), ('linkedin', '2')]) == 'linkedin:1,2 indeed:3'


def _old_form_job_ids(path: Path) -> list[str]:
    '''Every f-string part that writes a job id the old way: `job {job_id}`, `linkedin={...ids}`.'''
    source = path.read_text(encoding='utf-8')
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.JoinedStr):
            continue
        for before, value in zip(node.values, node.values[1:], strict=False):
            if not (isinstance(before, ast.Constant) and isinstance(value, ast.FormattedValue)):
                continue
            expression = ast.unparse(value.value)
            if 'job_id' not in expression and 'ids' not in expression:
                continue
            if 'reference' in expression:
                continue
            if str(before.value).lower().endswith(OLD_FORM_PREFIXES):
                segment = ast.get_source_segment(source, node) or ''
                relative = str(path.relative_to(PROJECT_DIR)) if path.is_relative_to(PROJECT_DIR) else str(path)
                if (relative, segment) not in OLD_LOG_FORMAT_READERS | NOT_LOG_TEXT:
                    found.append(f'{relative}:{node.lineno}: {segment}')
    return found


def test_no_f_string_names_a_job_the_old_way():
    '''A job in a log line or message goes through job_reference / candidate_reference.'''
    files = [*(PROJECT_DIR / 'src').rglob('*.py'), *(PROJECT_DIR / 'scripts').rglob('*.py')]
    offenders = [hit for path in files for hit in _old_form_job_ids(path)]
    assert not offenders, 'write job ids as linkedin:<id> (job_reference):\n' + '\n'.join(offenders)


def test_the_scan_finds_an_old_form(tmp_path):
    '''The scan must be able to fail (NFR Tests must be able to fail).'''
    module = tmp_path / 'old_form_probe.py'
    module.write_text("def f(candidate, ids):\n"
                      "    a = f\"job {candidate['job_id']}: x\"\n"
                      "    b = f'queued linkedin={\",\".join(ids)}'\n", encoding='utf-8')
    assert len(_old_form_job_ids(module)) == 2


def test_company_identity_quotes_the_page_then_the_domain():
    '''The 2026-12-10 Mozilla line, approved 2026-12-16: the Website field as written -> its domain.'''
    mozilla = CompanyIdentity('Mozilla', domain='mozilla.org', source='linkedin', website='http://www.mozilla.org',
                              affiliated=tuple(f'Page {n}' for n in range(15)))
    assert mozilla.describe_quoted() == '"Mozilla", "http://www.mozilla.org" -> mozilla.org (15 affiliated)'


def test_company_identity_marks_what_the_model_filled():
    bip = CompanyIdentity('BIP Spain', domain='bip-group.com', parent_name='BIP - Business Integration Partners',
                          parent_domain='bipconsulting.com', source='linkedin+model',
                          website='https://www.bip-group.com/es/', model_filled=('parent_domain',))
    assert bip.describe_quoted() == ('"BIP Spain", "https://www.bip-group.com/es/" -> bip-group.com; '
                                     'parent BIP - Business Integration Partners (bipconsulting.com, model)')
    no_site = CompanyIdentity('Acme', domain='acme.com', source='linkedin+model', model_filled=('domain',))
    assert no_site.describe_quoted() == '"Acme" -> acme.com (model)', 'no quote: no document states the domain'


def test_the_display_fields_do_not_change_who_a_company_is():
    assert CompanyIdentity('Acme', domain='acme.com', website='https://acme.com/') == CompanyIdentity('Acme', domain='acme.com')


EXA_NOT_READY_REPLY = ('{"ok":false,"error":"web_fetch url=\'https://www.linkedin.com/jobs/view/4499335765/\' '
                       "failed: ValueError: the fetch did not complete (status='incomplete', "
                       'error=\'Exa returned no content for this URL.\'): {\\"id\\": \\"gen-1\\"}"}')


async def test_exa_not_ready_carries_its_short_reason(monkeypatch):
    async def call_mcp_tool(*_args, **_kwargs):
        return EXA_NOT_READY_REPLY

    monkeypatch.setattr(linkedin_exa, 'call_mcp_tool', call_mcp_tool)
    with pytest.raises(linkedin_exa.ExaPageNotReadyError) as raised:
        await linkedin_exa.fetch_page('https://www.linkedin.com/jobs/view/4499335765/', 'linkedin:4499335765', None,
                                      attempts=1)
    assert raised.value.reason == 'Exa returned no content for this URL.'
    assert 'gen-1' in str(raised.value), 'the whole reply stays in the message, for the line that gives up'


async def test_a_parked_page_logs_one_short_line(caplog):
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: [], None, 'Exa', retry_delays=(60,))
    error = linkedin_exa.ExaPageNotReadyError('the whole reply ' * 200, 'Exa returned no content for this URL.')
    with caplog.at_level(logging.INFO, logger='agentic_job_search.job_page_prefetch'):
        prefetcher._park('4499335765', 0, error)
    [line] = [r.getMessage() for r in caplog.records]
    assert line.startswith('Exa prefetch: linkedin:4499335765 not ready (wait 1 of 1), again after ')
    assert line.endswith(': Exa returned no content for this URL.')
    assert 'the whole reply' not in line
