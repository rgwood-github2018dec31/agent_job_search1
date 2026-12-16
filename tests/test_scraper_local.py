'''The local route of the Stage 1b function-calling loop, and the comparison's no-record guard.

A local scraper model (an Ollama tag) runs the same loop as the OpenRouter one, through
tools_llm_local's chat. What can go wrong is the translation between the two conversation shapes,
a prompt Ollama would cut from the front without saying so, and a local name quietly ending up on
the Anthropic scraper. Each test below fails if one of those comes back.
'''
import asyncio
import json
import math
from datetime import date

import pytest
from agentic_job_search import agent
from agentic_job_search import config as config_module
from agentic_job_search import scrape_openrouter as so
from agentic_job_search import tools_generic as tools
from agentic_job_search.config import (
    LLM_LOCAL_MCP_URL,
    LLM_LOCAL_PURPOSE_SCRAPER,
    LLM_LOCAL_SERVICE_NAME,
    SCRAPER_LOCAL_CHARS_PER_TOKEN,
    SCRAPER_LOCAL_NUM_CTX,
)
from agentic_job_search.text_budget import format_compact_count

LOCAL_MODEL = 'gpt-oss:20b'
TOOLS = [{'type': 'function', 'function': {'name': 'harvest_listings', 'description': 'd',
                                           'parameters': {'type': 'object', 'properties': {}}}}]


def test_ollama_messages_turns_argument_strings_into_objects_and_names_tool_results():
    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'go'},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call_a', 'type': 'function', 'function': {'name': 'browser_click', 'arguments': '{"ref": "e1"}'}},
            {'id': 'call_b', 'type': 'function', 'function': {'name': 'harvest_listings', 'arguments': 'not json'}},
        ]},
        {'role': 'tool', 'tool_call_id': 'call_a', 'content': 'clicked'},
        {'role': 'tool', 'tool_call_id': 'call_b', 'content': 'ERROR: invalid JSON'},
    ]
    out = so.ollama_messages(messages)
    assert out[0] == {'role': 'system', 'content': 'sys'}
    assert out[2]['tool_calls'][0] == {'function': {'name': 'browser_click', 'arguments': {'ref': 'e1'}}}
    assert out[2]['tool_calls'][1]['function']['arguments'] == {'_unparsed_arguments': 'not json'}
    assert out[3] == {'role': 'tool', 'content': 'clicked', 'tool_name': 'browser_click'}
    assert out[4]['tool_name'] == 'harvest_listings'


def test_local_reply_gets_call_ids_and_json_string_arguments():
    raw = json.dumps({'model': LOCAL_MODEL, 'done_reason': 'stop', 'prompt_eval_count': 900, 'eval_count': 12,
                      'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                          {'function': {'name': 'harvest_listings', 'arguments': {}}},
                          {'function': {'name': 'browser_click', 'arguments': {'ref': 'e9'}}}]}})
    reply = so.local_reply_as_chat_reply(raw, LOCAL_MODEL, 'Q', 'call_7_')
    assert reply['ok'] is True and reply['cost_usd'] == 0.0
    assert [c['id'] for c in reply['tool_calls']] == ['call_7_0', 'call_7_1']
    assert json.loads(reply['tool_calls'][1]['function']['arguments']) == {'ref': 'e9'}
    assert reply['usage'] == {'prompt_tokens': 900, 'completion_tokens': 12,
                              'prompt_tokens_details': {'cached_tokens': 0}}
    assert reply['content'] is None


def test_local_reply_without_tool_calls_reads_as_a_stop():
    raw = json.dumps({'done_reason': 'stop', 'message': {'role': 'assistant', 'content': 'done'}})
    reply = so.local_reply_as_chat_reply(raw, LOCAL_MODEL, 'Q', 'call_1_')
    assert reply['tool_calls'] is None and reply['content'] == 'done' and reply['finish_reason'] == 'stop'


@pytest.mark.parametrize('raw, match', [
    ('not json', 'is not JSON'),
    ('[1]', 'is not an object'),
    (json.dumps({'error': 'model not found'}), 'reported an error'),
    (json.dumps({'done': True}), 'has no message object'),
    (json.dumps({'message': {'tool_calls': [{'function': {'arguments': {}}}]}}), 'no function name'),
])
def test_unusable_local_reply_raises_with_the_body(raw, match):
    with pytest.raises((ValueError, RuntimeError), match=match) as info:
        so.local_reply_as_chat_reply(raw, LOCAL_MODEL, 'Q', 'call_1_')
    assert LOCAL_MODEL in str(info.value)


async def test_local_session_calls_the_local_server_with_tools_and_context(monkeypatch):
    sent = []

    async def fake_call(url, tool, args, timeout_seconds=None):
        sent.append((url, tool, args))
        return json.dumps({'done_reason': 'stop', 'message': {'role': 'assistant', 'content': 'nothing to do'}})

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    session.nudges = so.SCRAPER_NO_TOOL_NUDGES   # no nudge: one turn, then stop
    await session.run('sys', 'user', TOOLS)
    url, tool, args = sent[0]
    assert (url, tool) == (LLM_LOCAL_MCP_URL, 'chat')
    assert args['tools'] == TOOLS and args['num_ctx'] == SCRAPER_LOCAL_NUM_CTX
    assert args['service_name'] == LLM_LOCAL_SERVICE_NAME and args['purpose_slug'] == LLM_LOCAL_PURPOSE_SCRAPER
    assert 'provider' not in args
    assert session.cost == 0.0 and session.model_seconds >= 0.0


async def test_local_prompt_over_the_context_window_stops_before_sending(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError('an oversized prompt must not reach Ollama, which would cut it silently')

    monkeypatch.setattr(so, 'call_mcp_tool', must_not_call)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    huge = 'x' * int(SCRAPER_LOCAL_NUM_CTX * SCRAPER_LOCAL_CHARS_PER_TOKEN + 1)
    with pytest.raises(so.ScraperContextOverflowError, match='SCRAPER_LOCAL_NUM_CTX'):
        await session.run('sys', huge, TOOLS)


@pytest.mark.parametrize('model, ok', [
    (LOCAL_MODEL, True),
    ('hf.co/bartowski/nex-agi_Nex-N2.5-mini-GGUF:Q4_K_M', True),
    ('deepseek/deepseek-v4.1-flash-1214', True),
    ('mlx-lm-server:org/repo', False),
    ('claude-haiku-5-5', False),
])
def test_scraper_model_problem(model, ok):
    assert (so.scraper_model_problem(model) is None) is ok


async def test_a_local_scraper_model_runs_the_loop_not_the_anthropic_scraper(monkeypatch):
    monkeypatch.setattr(tools, '_ui_alerts', [])
    monkeypatch.setattr(tools, '_scrape_per_query', {})
    monkeypatch.setattr('agentic_job_search.config.MODEL_NAME_SCRAPER', LOCAL_MODEL)

    class _Ok:
        async def __aenter__(self):
            async def call(*a, **k):
                return ''

            async def list_tools():
                return []
            call.list_tools = list_tools
            return call

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(agent, 'mcp_session', lambda url: _Ok())

    async def must_not_pin(model):
        raise AssertionError('a local model has no OpenRouter endpoint to pin')

    passes = []

    def fake_run_pass(browser_call, tool_defs, stats, per_query, provider_pin=None, model=None):
        passes.append((provider_pin, model))
        return lambda instruction: None

    async def fake_run_scraper(run_pass, queries, stats, before_query=None):
        return None

    async def fake_anthropic(playwright_mcp, queries, stats):
        raise AssertionError('a local scraper model must not become a Haiku run')

    monkeypatch.setattr(so, 'pin_scraper_provider', must_not_pin)
    monkeypatch.setattr(agent, '_openrouter_run_pass', fake_run_pass)
    monkeypatch.setattr(agent, 'run_scraper', fake_run_scraper)
    monkeypatch.setattr(agent, '_run_anthropic_scraper', fake_anthropic)
    assert await agent.run_stage_1b(1234, {'type': 'http'}, ['Q1'], {'cost': 0.0}) is True
    assert passes == [(None, LOCAL_MODEL)]


async def test_without_fallback_a_failure_is_raised_not_replaced(monkeypatch):
    monkeypatch.setattr(tools, '_ui_alerts', [])
    monkeypatch.setattr('agentic_job_search.config.MODEL_NAME_SCRAPER', LOCAL_MODEL)

    class _Boom:
        async def __aenter__(self):
            raise RuntimeError('tools_llm_local down')

        async def __aexit__(self, *exc):
            return False

    async def fake_anthropic(playwright_mcp, queries, stats):
        raise AssertionError('fallback=False must not run the Anthropic scraper')

    monkeypatch.setattr(agent, 'mcp_session', lambda url: _Boom())
    monkeypatch.setattr(agent, '_run_anthropic_scraper', fake_anthropic)
    with pytest.raises(RuntimeError, match='tools_llm_local down'):
        await agent.run_stage_1b(1234, {'type': 'http'}, ['Q1'], {'cost': 0.0}, fallback=False)


def test_scraper_model_override_is_run_scoped(monkeypatch):
    import agentic_job_search.config as config
    monkeypatch.setattr(config, 'SCRAPER_MODEL_OVERRIDE', None)
    assert agent.scraper_model() == config_module.MODEL_NAME_SCRAPER
    monkeypatch.setattr(config, 'SCRAPER_MODEL_OVERRIDE', LOCAL_MODEL)
    assert agent.scraper_model() == LOCAL_MODEL


async def test_a_replay_records_no_processed_job(tmp_path, monkeypatch):
    '''A comparison sees jobs no Stage 2 rates; recording them would dedup them away from the next run.'''
    monkeypatch.setattr(tools, 'RUN_DIR', tmp_path)
    monkeypatch.setattr(tools, 'PROCESSED_JOBS_DIR', tmp_path / 'processed_jobs')
    monkeypatch.setattr(tools, '_processed_jobs', set())
    monkeypatch.setattr(tools, '_replay_dir', tmp_path / 'replay')
    first = await tools.do_check_and_record_job('linkedin', '1234567890', 'Shopify', 'Senior Engineer',
                                                date_posted=date.today().isoformat())
    second = await tools.do_check_and_record_job('linkedin', '1234567890', 'Shopify', 'Senior Engineer',
                                                 date_posted=date.today().isoformat())
    assert first['content'][0]['text'] == 'new'
    assert second['content'][0]['text'] == 'already_processed'
    assert not (tmp_path / 'processed_jobs').exists()


def _page_conversation(sizes: list[int]) -> list[dict]:
    '''A conversation with one browser_snapshot result of each size, plus one long local tool result.'''
    messages = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'go'}]
    for n, size in enumerate(sizes):
        messages.append({'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': f's{n}', 'type': 'function', 'function': {'name': 'browser_snapshot', 'arguments': '{}'}}]})
        messages.append({'role': 'tool', 'tool_call_id': f's{n}', 'content': f'- Page URL: page{n}\n' + 'x' * size})
    messages.append({'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'h', 'type': 'function', 'function': {'name': 'harvest_listings', 'arguments': '{}'}}]})
    messages.append({'role': 'tool', 'tool_call_id': 'h', 'content': 'y' * (so.SCRAPER_PAGE_RESULT_MIN_CHARS * 2)})
    return messages


def test_only_the_newest_page_results_stay_whole_and_each_stub_says_what_was_cut():
    big = so.SCRAPER_PAGE_RESULT_MIN_CHARS * 3
    messages = _page_conversation([big, big, so.SCRAPER_PAGE_RESULT_MIN_CHARS // 2, big])
    elided = so.elide_superseded_page_results(messages, keep=1)
    assert [(index, name) for index, name, _, _ in elided] == [(3, 'browser_snapshot'), (5, 'browser_snapshot')]
    stub = messages[3]['content']
    assert elided[0][3] == len(stub)
    assert stub.startswith(so.ELIDED_RESULT_MARKER) and 'stale' in stub and 'page0' in stub
    assert f'{len("- Page URL: page0") + 1 + big:,} chars' in stub
    assert len(stub) < big
    assert messages[7]['content'].endswith('x')                 # short: the model's record of a step, kept
    assert messages[9]['content'].startswith('- Page URL: page3')   # the newest page read, whole
    assert messages[-1]['content'].startswith('y')              # a local tool's reply is never elided
    assert so.elide_superseded_page_results(messages, keep=1) == []   # a stub stays a stub: the prefix is stable


def test_the_window_applies_to_local_models_and_leaves_openrouter_unchanged():
    assert so.page_results_kept_for(LOCAL_MODEL) == so.SCRAPER_LOCAL_PAGE_RESULTS_KEPT
    assert so.page_results_kept_for('deepseek/deepseek-v4.1-flash-1214') == so.SCRAPER_OPENROUTER_PAGE_RESULTS_KEPT


def _local_reply(tool_name: str | None, prompt_eval_count: int = 900) -> str:
    calls = [{'function': {'name': tool_name, 'arguments': {}}}] if tool_name else []
    return json.dumps({'done_reason': 'stop', 'prompt_eval_count': prompt_eval_count, 'prompt_eval_cached_count': 800,
                       'eval_count': 5, 'message': {'role': 'assistant', 'content': '' if calls else 'done',
                                                    'tool_calls': calls}})


@pytest.mark.parametrize('click_fails', [False, True])
async def test_the_model_never_reads_the_snapshot_changes_of_an_action(monkeypatch, click_fails):
    '''@playwright/mcp 0.0.87 lists a page's changed lines after an action, unpruned: a job card with its ref.'''
    replies = iter([_local_reply('browser_click'), _local_reply(None)])
    sent = []
    reply = ('### Page\n- Page URL: search\n### Snapshot changes since r1\n```diff\n'
             '+ - button "Acme Dismiss ML Lead job" [ref=e77] [cursor=pointer]\n```\n### Events\n- one')

    async def fake_call(url, tool, args, timeout_seconds=None):
        sent.append(json.loads(json.dumps(args['messages'])))
        return next(replies)

    async def browser(name, args):
        if click_fails:
            raise RuntimeError(f'### Error\nnot clickable\n{reply}')
        return reply

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    session.nudges = so.SCRAPER_NO_TOOL_NUDGES
    await session.run('sys', 'user', TOOLS)
    shown = next(m['content'] for m in sent[1] if m['role'] == 'tool')
    assert 'e77' not in shown and 'Snapshot changes' not in shown
    assert '- Page URL: search' in shown and '### Events' in shown


async def test_a_local_query_sends_each_old_snapshot_as_a_stub(monkeypatch, caplog):
    caplog.set_level('DEBUG')
    replies = iter([_local_reply('browser_snapshot'), _local_reply('browser_snapshot'), _local_reply(None)])
    sent = []

    async def fake_call(url, tool, args, timeout_seconds=None):
        sent.append(json.loads(json.dumps(args['messages'])))
        return next(replies)

    async def browser(name, args):
        return '- Page URL: search\n' + 'z' * (so.SCRAPER_PAGE_RESULT_MIN_CHARS * 2)

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    session.nudges = so.SCRAPER_NO_TOOL_NUDGES
    await session.run('sys', 'user', TOOLS)
    tool_results = [m['content'] for m in sent[2] if m['role'] == 'tool']
    assert len(tool_results) == 2
    assert tool_results[0].startswith(so.ELIDED_RESULT_MARKER)
    assert tool_results[1].startswith('- Page URL: search')
    assert session.elided_results == 1 and session.usage['cached'] == 800 * 3
    record = next(r for r in caplog.records if 'shortened an outdated' in r.getMessage())
    assert record.levelname == 'DEBUG'
    line = record.getMessage()
    assert line.startswith(f'Stage 1b: "Q" turn 3: shortened an outdated browser_snapshot result in the conversation '
                           f'sent to {LOCAL_MODEL}')


async def test_the_cost_line_gets_the_calls_waits_and_what_was_shortened(monkeypatch):
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    assert session.timing_summary() == ''
    session.call_seconds = [2.0, 4.0]
    assert session.timing_summary() == '; model calls: mean 3.0s, slowest 4.0s'
    session.elided_results, session.elided_chars = 3, 6_800
    assert session.timing_summary().endswith('; 3 outdated page result(s) shortened, 6.8k chars saved')


async def test_the_cost_line_shows_throughput_for_a_local_model_and_dollars_for_a_remote_one():
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    session.served_by = {so.LOCAL_PROVIDER}
    assert session.cost_summary() == 'local ? tok/s'
    session.usage['completion'], session.model_seconds = 4_770, 300.0
    assert session.cost_summary() == 'local 15.9 tok/s'
    session.served_by, session.cost = {'DeepInfra'}, 0.04123
    assert session.cost_summary() == 'remote $0.0412'
    session.served_by = {so.LOCAL_PROVIDER, 'DeepInfra'}   # mixed: it cost money, so it shows the cost
    assert session.cost_summary() == 'remote $0.0412'


async def test_a_failed_model_call_counts_in_the_waits(monkeypatch):
    async def fails(url, tool, args, timeout_seconds=None):
        raise RuntimeError('timed out after 300.0s')

    monkeypatch.setattr(so, 'call_mcp_tool', fails)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    with pytest.raises(RuntimeError, match='timed out'):
        await session.run('sys', 'user', TOOLS)
    assert len(session.call_seconds) == 1


@pytest.mark.parametrize(('answer_after', 'lines'), [(0.1, 2), (0.0, 0)])
async def test_a_slow_local_call_warns_while_it_waits(monkeypatch, caplog, answer_after, lines):
    caplog.set_level('INFO')
    seen_while_waiting = []

    async def fake_call(url, tool, args, timeout_seconds=None):
        await asyncio.sleep(answer_after)
        seen_while_waiting.extend(r.levelname for r in caplog.records)
        return _local_reply(None)

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    monkeypatch.setattr(so, 'SCRAPER_LOCAL_SLOW_CALL_SECONDS', 0.02)
    session = so.ScrapeSession(lambda *a: None, 'Staff AI Engineer', model=LOCAL_MODEL)
    await session._chat_local({'messages': [{'role': 'user', 'content': 'go'}], 'tools': TOOLS})
    messages = [r.getMessage() for r in caplog.records if 'Staff AI Engineer' in r.getMessage()]
    assert len(messages) == lines
    assert seen_while_waiting == (['WARNING'] if lines else [])


def _stuck_warnings(caplog):
    return [r.getMessage() for r in caplog.records if 'looks stuck' in r.getMessage()]


async def _read_pages(pages):
    remaining = iter(pages)

    async def browser(name, args):
        return next(remaining) if name == 'browser_snapshot' else 'clicked'

    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    for _ in pages:
        await session._call_browser_tool('browser_click', {'element': 'Past week', 'target': 'e1'})
        await session._call_browser_tool('browser_snapshot', {})


async def test_the_same_page_again_and_again_warns_at_each_doubling(caplog):
    '''Refs, focus and the console count differ on every read of one page; the note's ref does too.'''
    count = so.SCRAPER_STUCK_SNAPSHOT_COUNT
    pages = [f'### Page\n- Console: {i} errors\n```yaml\n- paragraph [ref=e{i}]: Past week\n- button "Reset" [ref=f{i}]\n'
             f'- link "Show results" [ref=g{i}]\n```' for i in range(count * 4)]
    await _read_pages(pages)
    warnings = _stuck_warnings(caplog)
    assert [f'last {count * n} snapshots' in w for n, w in zip((1, 2, 4), warnings, strict=True)] == [True] * 3
    assert 'browser_click Past week' in warnings[0]


async def test_a_page_that_changes_never_warns(caplog):
    await _read_pages([f'- paragraph [ref=e1]: {i // (so.SCRAPER_STUCK_SNAPSHOT_COUNT - 1)}' for i in range(40)])
    assert not _stuck_warnings(caplog)


async def test_an_unparsable_tool_call_is_asked_again_without_changing_the_conversation(monkeypatch):
    sent = []

    async def fake_call(url, tool, args, timeout_seconds=None):
        sent.append(args['messages'])
        if len(sent) == 1:
            raise RuntimeError("POST http://localhost:11434/api/chat -> 500: {\"error\":\"error parsing tool call: "
                               "raw='We need to click'\"}")
        return _local_reply(None)

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    session.nudges = so.SCRAPER_NO_TOOL_NUDGES
    await session.run('sys', 'user', TOOLS)
    assert len(sent) == 2
    assert sent[1][:-1] == sent[0]
    assert sent[1][-1]['role'] == 'user' and 'could not be read as a tool call' in sent[1][-1]['content']


async def test_a_repeated_parse_failure_is_raised(monkeypatch):
    async def always_bad(url, tool, args, timeout_seconds=None):
        raise RuntimeError('500: error parsing tool call')

    monkeypatch.setattr(so, 'call_mcp_tool', always_bad)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    with pytest.raises(RuntimeError, match='error parsing tool call'):
        await session.run('sys', 'user', TOOLS)


async def test_a_reply_whose_prompt_filled_the_window_is_not_used(monkeypatch):
    full = math.ceil(SCRAPER_LOCAL_NUM_CTX * so.SCRAPER_LOCAL_CONTEXT_FULL_SHARE)

    async def fake_call(url, tool, args, timeout_seconds=None):
        return _local_reply('harvest_listings', prompt_eval_count=full)

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(lambda *a: None, 'Q', model=LOCAL_MODEL)
    with pytest.raises(so.ScraperContextOverflowError, match='may have cut it'):
        await session.run('sys', 'user', TOOLS)


async def test_a_servers_notice_is_logged_once_per_kind(monkeypatch, caplog):
    '''2026-11-27: the server cut the context window on every turn and said so in `notices`.'''
    prompts = iter((31169, 31363))

    async def fake_call(url, tool, args, timeout_seconds=None):
        return json.dumps({'done_reason': 'stop', 'message': {'role': 'assistant', 'content': 'hm'}, 'prompt_eval_count': 5,
                           'notices': ['context window reduced: 65536 to 32768', f'the prompt used {next(prompts)} tokens']})

    monkeypatch.setattr(so, 'call_mcp_tool', fake_call)
    session = so.ScrapeSession(lambda *a: None, 'Staff AI Engineer', model=LOCAL_MODEL)
    for _ in range(2):
        await session._chat_local({'messages': [{'role': 'user', 'content': 'go'}], 'tools': TOOLS})
    warnings = [r.getMessage() for r in caplog.records if r.levelname == 'WARNING']
    assert len(warnings) == 2 and 'context window reduced' in warnings[0] and 'used 31169 tokens' in warnings[1]
    assert all('Staff AI Engineer' in w for w in warnings)


def test_a_refused_evaluate_logs_the_javascript(caplog):
    body = "() => document.querySelector('label').click()"
    assert so._guard_call('browser_evaluate', {'function': body}).startswith('REFUSED')
    assert body in caplog.text


async def test_the_model_reads_the_pending_selection_note():
    async def browser(name, args):
        return '- button "Reset" [ref=e1]\n- link "Show results" [ref=e2]'

    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    assert '(target e2)' in await session._call_browser_tool('browser_snapshot', {})


def test_the_default_scraper_is_qwen4_with_a_deepseek_fallback():
    from agentic_job_search import config
    # The remote DeepSeek is a temporary one-run choice (the user, 2026-12-16; docs/queue.md).
    assert config.MODEL_NAME_SCRAPER in (config.MODEL_NAME_SCRAPER_LOCAL_QWEN4,
                                         config.MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH)
    assert so.scraper_model_problem(config.MODEL_NAME_SCRAPER) is None
    assert config.SCRAPER_REMOTE_MODEL == config.MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH
    assert agent.route_for(config.SCRAPER_REMOTE_MODEL) == 'openrouter'


def test_every_fallback_model_differs_from_its_primary():
    '''The user's rule (2026-12-11): a fallback is always a different model from the one it backs up.'''
    from agentic_job_search import config
    assert config.MODEL_NAME_SALARY_LOCAL_FALLBACK != config.MODEL_NAME_SALARY
    # One local model per run (the user's rule, 2026-12-11): the salary fallback is the local scraper model.
    assert config.MODEL_NAME_SALARY_LOCAL_FALLBACK == config.MODEL_NAME_SCRAPER_LOCAL_QWEN4
    assert agent.route_for(config.MODEL_NAME_SALARY_LOCAL_FALLBACK) == 'ollama'
    assert config.MODEL_NAME_RATING not in config.MODEL_NAME_RATING_FALLBACKS
    if agent.route_for(config.MODEL_NAME_SCRAPER) == 'ollama':
        assert config.SCRAPER_REMOTE_MODEL != config.MODEL_NAME_SCRAPER
    else:   # a remote scraper falls back to the Anthropic scraper, never to itself
        assert not config.MODEL_NAME_SCRAPER.startswith('claude')


async def test_an_unavailable_local_scraper_hands_the_run_to_openrouter(monkeypatch):
    import agentic_job_search.config as config
    monkeypatch.setattr(config, 'SCRAPER_MODEL_OVERRIDE', None)
    monkeypatch.setattr('agentic_job_search.config.MODEL_NAME_SCRAPER', LOCAL_MODEL)
    monkeypatch.setattr(tools, '_ui_alerts', [])

    async def not_installed(model):
        return f'{model} is not installed'

    monkeypatch.setattr(agent, 'scraper_model_preflight', not_installed)
    await agent.ensure_scraper_model_available()
    assert agent.scraper_model() == config.SCRAPER_REMOTE_MODEL
    assert [a['kind'] for a in tools._ui_alerts] == ['local_scraper_unavailable']


async def test_an_available_local_scraper_is_kept(monkeypatch):
    import agentic_job_search.config as config
    monkeypatch.setattr(config, 'SCRAPER_MODEL_OVERRIDE', None)
    monkeypatch.setattr('agentic_job_search.config.MODEL_NAME_SCRAPER', LOCAL_MODEL)

    async def ok(model):
        return None

    monkeypatch.setattr(agent, 'scraper_model_preflight', ok)
    await agent.ensure_scraper_model_available()
    assert agent.scraper_model() == LOCAL_MODEL


async def test_queries_the_local_scraper_failed_are_searched_again_on_openrouter(monkeypatch):
    import agentic_job_search.config as config
    monkeypatch.setattr(tools, '_ui_alerts', [])
    monkeypatch.setattr(tools, '_queries_searched', {'Q1': 12, 'Q2': 'error'})
    monkeypatch.setattr(tools, '_query_errors', {'Q2': 'chat timed out'})
    pins, passes, searched = [], [], []

    async def fake_pin(model):
        pins.append(model)
        return 'pin'

    def fake_run_pass(browser_call, tool_defs, stats, per_query, provider_pin=None, model=None):
        passes.append((provider_pin, model))
        return lambda instruction: None

    async def fake_run_scraper(run_pass, queries, stats, before_query=None):
        searched.append(list(queries))

    monkeypatch.setattr(so, 'pin_scraper_provider', fake_pin)
    monkeypatch.setattr(agent, '_openrouter_run_pass', fake_run_pass)
    monkeypatch.setattr(agent, 'run_scraper', fake_run_scraper)
    await agent._rerun_failed_local_queries(LOCAL_MODEL, ['Q1', 'Q2'], None, TOOLS, {'cost': 0.0}, None)
    assert searched == [['Q2']]
    assert pins == [config.SCRAPER_REMOTE_MODEL] and passes == [('pin', config.SCRAPER_REMOTE_MODEL)]
    assert tools._ui_alerts[0]['kind'] == 'local_scraper_fallback' and 'chat timed out' in tools._ui_alerts[0]['detail']


async def test_nothing_is_searched_again_when_every_local_query_finished(monkeypatch):
    monkeypatch.setattr(tools, '_queries_searched', {'Q1': 12})

    async def must_not_run(*a, **k):
        raise AssertionError('no failed query, so no OpenRouter pass')

    monkeypatch.setattr(agent, 'run_scraper', must_not_run)
    await agent._rerun_failed_local_queries(LOCAL_MODEL, ['Q1'], None, TOOLS, {'cost': 0.0}, None)


@pytest.mark.parametrize(('count', 'expected'), [
    (412, '412'), (999, '999'), (1000, '1k'), (7747, '7.75k'), (12300, '12.3k'),
    (234000, '234k'), (999_950, '1M'), (2_340_000, '2.34M')])
def test_a_log_count_is_shown_to_three_significant_digits(count, expected):
    assert format_compact_count(count) == expected


# --- Refuse Repeated Chip Option, and near refs ---------------------------------------------------
OPEN_PANEL = '''```yaml
- toolbar [ref=e1]:
  - button [expanded] [ref=e2]:
    - generic "Filter by Date posted" [ref=e3]
  - paragraph [ref=e4]: Past month
  - paragraph [ref=e5]: Past week
  - button "Reset" [ref=e6]
  - link "Show results" [ref=e7]
- paragraph [ref=f38e2831]: European Union
```'''


async def _clicks(targets, page=OPEN_PANEL):
    '''A snapshot before each click; the targets that reached the browser, and the last reply.'''
    clicked = []

    async def browser(name, args):
        if name == 'browser_snapshot':
            return page
        clicked.append(args['target'])
        return 'clicked'

    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    out = ''
    for target in targets:
        await session._call_browser_tool('browser_snapshot', {})
        out = await session._call_browser_tool('browser_click', {'target': target})
    return clicked, out


async def test_the_option_just_clicked_is_refused_and_show_results_is_named():
    clicked, out = await _clicks(['e5', 'e5'])
    assert clicked == ['e5']
    assert out.startswith('REFUSED') and 'target e7' in out


@pytest.mark.parametrize('targets', [
    ['e5', 'e4'],         # another option
    ['e2', 'e2'],         # the chip, which closes the panel
    ['e6', 'e6'],         # Reset
    ['e5', 'e7', 'e5'],   # the same option after "Show results"
])
async def test_every_other_click_in_the_panel_goes_through(targets):
    assert (await _clicks(targets))[0] == targets


async def test_a_panel_without_a_selection_refuses_nothing():
    page = OPEN_PANEL.replace('"Reset"', '"Reset" [disabled]')
    assert (await _clicks(['e5', 'e5'], page))[0] == ['e5', 'e5']


async def _click_missing_ref(page, snapshot_first=True):
    async def browser(name, args):
        if name == 'browser_snapshot':
            return page
        raise RuntimeError(f'Error: Ref {args["target"]} not found in the current page snapshot.')

    session = so.ScrapeSession(browser, 'Q', model=LOCAL_MODEL)
    if snapshot_first:
        await session._call_browser_tool('browser_snapshot', {})
    return await session._call_browser_tool('browser_click', {'target': 'f28e2831'})


async def test_a_miscopied_ref_is_answered_with_the_ref_one_character_off():
    assert 'f38e2831 (- paragraph: European Union)' in await _click_missing_ref(OPEN_PANEL)


async def test_no_near_ref_or_no_fresh_snapshot_gives_no_hint():
    assert 'Hint' not in await _click_missing_ref(OPEN_PANEL.replace('f38e2831', 'f99e0000'))
    assert 'Hint' not in await _click_missing_ref(OPEN_PANEL, snapshot_first=False)


async def test_a_result_card_is_never_offered_as_a_near_ref(monkeypatch):
    monkeypatch.setattr(so._config, 'SCRAPER_SNAPSHOT_PRUNE_LEVEL', None)
    card = ('- generic [ref=e1]:\n  - button "Staff AI Engineer (Verified job) Acme Canada (Remote) Dismiss Staff AI '
            'Engineer job" [ref=f38e2831] [cursor=pointer]:\n    - button "Dismiss Staff AI Engineer job" [ref=f28e2832]')
    out = await _click_missing_ref(f'```yaml\n{card}\n```')
    assert 'f38e2831' not in out and 'f28e2832' not in out
