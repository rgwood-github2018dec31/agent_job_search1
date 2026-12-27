'''Choose Model Per Task and Log Models In Use (model_roles.py), and the local route of the single-turn helpers.'''
import json
import logging

import pytest
from agentic_job_search import config as config_module
from agentic_job_search import extract_openrouter, model_roles, salary, triage
from agentic_job_search.model_roles import SIDE_REMOTE, model_for
from fakes import as_tool
from utils_tools_n_agents_common.models import (
    ANTHROPIC_MODEL_NAME_LOW,
    ANTHROPIC_MODEL_NAME_MEDIUM,
    OLLAMA_MODEL_NAME_TRIAGE,
    route_for,
)

LOCAL = config_module.MODEL_NAME_LOCAL_OPTION


def _fallback_line(text: str, label: str) -> str:
    '''The startup log's fallback line for `label`, or '' when this run has no such path.'''
    return next((line for line in text.splitlines()
                 if line.startswith('    ') and line[4:].startswith(f'{label} ')), '')

# Config constants that name a model but are not a task's option, each with why.
NOT_A_TASK = {
    'MODEL_NAME_SINGLE_TURN': 'the shared remote default the task constants point at',
    'MODEL_NAME_REMOTE_OPTION': "every two-sided task's remote option when its own constant is local",
    'MODEL_NAME_LOCAL_OPTION': "every two-sided task's local option when its own constant is remote",
    'MODEL_NAME_SCRAPER_LOCAL_QWEN3_6': 'a scraper choice kept for comparison, not in use',
    'MODEL_NAME_SCRAPER_LOCAL_QWEN4': 'the local scraper model, named by MODEL_NAME_LOCAL_OPTION',
    'MODEL_NAME_SCRAPER_REMOTE_DEEPSEEK4_1_FLASH': 'the remote scraper model, named by SCRAPER_REMOTE_MODEL',
    'MODEL_NAME_RATING_FALLBACKS': 'a fallback chain, logged as fallbacks',
    'MODEL_NAME_RATING_TEXT_REPLY': 'which raters answer in text, not a model choice',
    'MODEL_NAME_SALARY_LOCAL_FALLBACK': 'a fallback, logged as fallbacks',
}


def test_every_model_constant_is_a_task_or_says_why_not():
    task_constants = {attribute for _task, attribute, *_rest in (*model_roles._TWO_SIDED, *model_roles._ONE_SIDED)}
    constants = {name for name in vars(config_module) if name.startswith('MODEL_NAME_')}
    unaccounted = constants - task_constants - set(NOT_A_TASK)
    assert not unaccounted, f'model constants with no task and no NOT_A_TASK reason: {sorted(unaccounted)}'
    assert not set(NOT_A_TASK) - constants, 'NOT_A_TASK names a constant config no longer has'


def test_each_option_routes_as_its_side_says():
    for task in model_roles.tasks().values():
        if task.remote:
            assert route_for(task.remote) != 'ollama', task
        if task.local:
            assert route_for(task.local) == 'ollama', task
        assert (task.remote and task.local) or task.one_sided_reason, f'{task.task} lacks a side and a reason'


def test_defaults_are_todays_configured_models():
    assert model_for('rating') == config_module.MODEL_NAME_RATING
    assert model_for('extractor') == config_module.MODEL_NAME_EXTRACTOR
    assert model_for('pdf_ocr') == config_module.MODEL_NAME_LOCAL_OCR


def test_local_all_flips_every_two_sided_task_and_skips_one_sided_ones():
    changed = model_roles.set_sides(local=model_roles.parse_task_list('all'), explicit_all=False)
    for task in model_roles.tasks().values():
        if task.local and task.remote:
            assert model_for(task.task) == task.local
            assert (task.task in changed) == (task.default_side == SIDE_REMOTE)
    assert model_for('page_fetch') == config_module.MODEL_NAME_PAGE_FETCH   # no local side: kept


def test_a_named_task_without_that_side_is_refused_with_its_reason():
    with pytest.raises(ValueError, match=r'page_fetch.*no local option.*Exa'):
        model_roles.set_sides(local=['page_fetch'], explicit_all=True)


def test_a_task_named_for_both_sides_or_unknown_is_refused():
    with pytest.raises(ValueError, match='both'):
        model_roles.set_sides(local=['rating'], remote=['rating'], explicit_all=True)
    with pytest.raises(ValueError, match='unknown'):
        model_roles.parse_task_list('rating,nope')


def test_a_run_override_wins_over_the_chosen_side(monkeypatch):
    model_roles.set_sides(local=['rating'], explicit_all=True)
    monkeypatch.setattr(config_module, 'RATING_MODEL_OVERRIDE', 'vendor/override')
    assert model_for('rating') == 'vendor/override'


def test_a_remote_scraper_constant_makes_the_local_option_the_shared_local_model(monkeypatch):
    monkeypatch.setattr(config_module, 'MODEL_NAME_SCRAPER', 'deepseek/x-1')
    entry = model_roles.tasks()['scraper']
    assert (entry.default_side, entry.remote, entry.local) == (SIDE_REMOTE, 'deepseek/x-1', LOCAL)


def test_the_startup_log_names_each_task_and_what_was_switched(caplog):
    model_roles.set_sides(local=['rating'], explicit_all=True)
    with caplog.at_level(logging.INFO):
        model_roles.log_model_roles()
    text = caplog.text
    assert 'switched: rating' in text
    assert 'remote option: ' in text and 'local option: ' in text
    assert f'{LOCAL} (' in text
    assert 'no local option' in text and "fallbacks (if a task's model fails or its answer is unusable):" in text
    lines = {line.strip().split()[0]: line for line in text.splitlines() if line.startswith('  ') and ' — ' in line}
    assert all(config_module.LOCAL_MODEL_DESCRIPTIONS[LOCAL] not in line for line in lines.values()), \
        'the local option is described once, in the header'
    assert 'local' in lines['rating'] and '(switched)' in lines['rating']
    assert LOCAL not in lines['rating'], 'a shared option is named in the header, not on the task line'
    assert config_module.MODEL_NAME_SINGLE_TURN not in lines['query'], 'the shared option is not repeated'
    assert 'Exa server tool via OpenRouter' in lines['page_fetch']


def test_fallbacks_show_each_active_path_from_its_primary(caplog):
    with caplog.at_level(logging.INFO):
        model_roles.log_model_roles()
    text = caplog.text
    rating = _fallback_line(text, 'rating')
    assert f'-> {config_module.MODEL_NAME_RATING_FALLBACKS[0]} (openrouter)' in rating
    assert ANTHROPIC_MODEL_NAME_MEDIUM not in rating, 'rating has no Anthropic step after its fallbacks'
    assert f'-> {ANTHROPIC_MODEL_NAME_MEDIUM} (anthropic)' in _fallback_line(text, 'query')
    assert (f'{LOCAL} (local option) -> {ANTHROPIC_MODEL_NAME_LOW} (anthropic)'
            in _fallback_line(text, 'extractor'))
    assert f'{LOCAL} (local option)' in _fallback_line(text, 'salary')
    assert (f'{model_roles.describe_model(OLLAMA_MODEL_NAME_TRIAGE)} -> {ANTHROPIC_MODEL_NAME_LOW} (anthropic)'
            in _fallback_line(text, 'reference_summary'))
    assert f'-> {ANTHROPIC_MODEL_NAME_LOW} (anthropic)' in _fallback_line(text, 'scraper (run fails)')
    assert not _fallback_line(text, 'scraper (query fails)'), 'a remote scraper has no per-query local re-run'


def test_a_local_scraper_shows_both_its_query_and_whole_run_fallbacks(caplog):
    model_roles.set_sides(local=['scraper'], explicit_all=True)
    with caplog.at_level(logging.INFO):
        model_roles.log_model_roles()
    text = caplog.text
    query = _fallback_line(text, 'scraper (query fails)')
    assert f'{LOCAL} (local option) -> {config_module.SCRAPER_REMOTE_MODEL} (openrouter)' in query
    assert f'-> {ANTHROPIC_MODEL_NAME_LOW} (anthropic)' in _fallback_line(text, 'scraper (run fails)')


def test_fallbacks_omit_paths_that_cannot_happen_this_run(caplog, monkeypatch):
    model_roles.set_sides(local=['salary'], explicit_all=True)
    monkeypatch.setattr(config_module, 'MODEL_NAME_QUERY', ANTHROPIC_MODEL_NAME_MEDIUM)
    with caplog.at_level(logging.INFO):
        model_roles.log_model_roles()
    text = caplog.text
    assert not _fallback_line(text, 'salary'), 'salary on the local model asks no second local model'
    assert not _fallback_line(text, 'query'), 'a task already on Anthropic has no fallback'


async def test_chat_openrouter_sends_a_local_model_to_the_local_server(monkeypatch):
    asked = {}

    async def local(prompt, system, model, max_tokens, **kwargs):
        asked.update(model=model, **kwargs)
        return '{"answer": 1}'

    async def no_remote(*args, **kwargs):
        raise AssertionError('a local model went to OpenRouter')

    monkeypatch.setattr(triage, '_generate_local', local)
    monkeypatch.setattr(triage, '_chat_openrouter', no_remote)
    reply = await triage.chat_openrouter('q', model=LOCAL)
    assert (reply.content, reply.cost_usd, reply.provider) == ('{"answer": 1}', 0.0, config_module.LLM_LOCAL_PROVIDER)
    assert asked['model'] == LOCAL and asked['output_format'] is None and asked['purpose_slug']


async def test_a_local_forced_call_is_constrained_to_the_schema_and_checked_like_a_remote_one(monkeypatch):
    parameters = {'type': 'object', 'properties': {'n': {'type': 'integer'}}, 'required': ['n']}
    replies = iter(['{"n": 3}', '{"n": "three"}'])
    formats = []

    async def local(prompt, system, model, max_tokens, **kwargs):
        formats.append(kwargs['output_format'])
        assert 'Instead of calling submit_n' in prompt
        return next(replies)

    monkeypatch.setattr(triage, '_generate_local', local)
    arguments, _reply = await triage.chat_openrouter_tool('q', 'submit_n', 'd', parameters, model=LOCAL)
    assert arguments == {'n': 3} and formats == [parameters]
    with pytest.raises(triage.UnusableToolCallError, match='schema'):
        await triage.chat_openrouter_tool('q', 'submit_n', 'd', parameters, model=LOCAL)


async def test_the_extract_loop_asks_a_local_model_on_the_local_server(monkeypatch):
    sent = {}

    async def fake_call(url, tool, args, timeout_seconds=None):
        sent.update(url=url, tool=tool, args=args)
        return json.dumps({'message': {'content': '', 'tool_calls': [
            {'function': {'name': 'submit_job_extract', 'arguments': {'title': 'T'}}}]},
            'done_reason': 'stop', 'prompt_eval_count': 10, 'eval_count': 5})

    monkeypatch.setattr(extract_openrouter, 'call_mcp_tool', fake_call)
    raw = await extract_openrouter._chat_turn(LOCAL, [{'role': 'user', 'content': 'page'}], {}, 0)
    data = json.loads(raw)
    assert sent['url'] == config_module.LLM_LOCAL_MCP_URL and sent['tool'] == 'chat'
    assert sent['args']['model'] == LOCAL and sent['args']['tools'] == extract_openrouter.OPENROUTER_EXTRACT_TOOLS
    assert data['ok'] and data['cost_usd'] == 0.0
    assert json.loads(data['tool_calls'][0]['function']['arguments']) == {'title': 'T'}


async def test_salary_on_the_local_model_has_no_second_local_ask(monkeypatch):
    model_roles.set_sides(local=['salary'], explicit_all=True)
    calls = []

    async def failing_chat(prompt, model=None, **kwargs):
        calls.append(model)
        raise RuntimeError('local model down')

    monkeypatch.setattr(salary, 'chat_openrouter_tool', as_tool(failing_chat))
    with pytest.raises(RuntimeError, match='local model down'):
        await salary._ask_model('prompt', 'CA$100K', None)
    assert calls == [LOCAL], 'the fallback asked the model that had just failed'
