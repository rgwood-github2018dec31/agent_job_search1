'''Recover Leaked DSML Tool Call, and the endpoint drop for a forced call that stays unusable.

The fixtures have the two shapes siliconflow/fp8 sent on 2026-12-20 (run-2026-12-20_113056), with
the posting text shortened: a JSON stub cut by `</think>` before the DSML call, and a complete JSON
answer followed by a different, complete DSML call.
'''

import json

import pytest
from agentic_job_search import dsml_tool_call, endpoint_pin, triage

DEEPSEEK = 'deepseek/deepseek-v4.1-flash-1214'

# Shape 1: a JSON stub, then the whole call in DSML (submit_rating, 2026-12-20).
RATING_STUB_THEN_DSML = (
    '{ "rating": 3, "reasoning": "..." }</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="submit_rating">\n'
    '<｜DSML｜ parameter name="reasoning" string="true">Remote Canada and full-time, but a consulting role.'
    '</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="rating" string="false">3</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="summary" string="true">Cyber Solutions Architect — remote Canada</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="pros" string="false">[{"text": "Remote Canada", "quote": "Location: Canada"}]'
    '</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
RATING_PARAMETERS = {
    'type': 'object', 'required': ['reasoning', 'rating', 'summary', 'pros'],
    'properties': {'reasoning': {'type': 'string'}, 'rating': {'type': 'integer'}, 'summary': {'type': 'string'},
                   'pros': {'type': 'array'}}}

# Shape 2: a complete JSON answer, then a different complete DSML call (submit_answer, 2026-12-20).
ANSWER_JSON_THEN_DSML = (
    '{"quotes": [], "reason": "The posting never names any language requirement...", '
    '"value": "language_requirement_not_known"}</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="submit_answer">\n'
    '<｜DSML｜ parameter name="quotes" string="false">[]</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="reason" string="true">The posting names no language requirement anywhere on the page.'
    '</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="value" string="true">language_requirement_not_known</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
ANSWER_PARAMETERS = {
    'type': 'object', 'required': ['quotes', 'reason', 'value'],
    'properties': {'quotes': {'type': 'array'}, 'reason': {'type': 'string'}, 'value': {'type': 'string'}}}


def _reply(name: str, arguments: str, model: str = DEEPSEEK) -> triage.ChatReply:
    return triage.ChatReply(
        content='', cost_usd=0.0005, requested_model=model, model=model, provider='SiliconFlow',
        served_quantization='fp8', finish_reason='tool_calls',
        tool_calls=[{'id': 'c1', 'type': 'function', 'function': {'name': name, 'arguments': arguments}}])


@pytest.fixture(autouse=True)
def _clean_state():
    endpoint_pin.reset_pins()
    triage._dsml_recoveries.clear()
    triage._unusable_tool_calls.clear()
    triage._unusable_tool_call_first.clear()
    yield
    endpoint_pin.reset_pins()


def test_a_json_stub_before_the_dsml_call_is_answered_from_the_dsml_call(caplog):
    arguments, raw = _reply('submit_rating', RATING_STUB_THEN_DSML).tool_arguments_with_source(
        'submit_rating', RATING_PARAMETERS)
    assert arguments['rating'] == 3, 'string="false" is a JSON value'
    assert arguments['reasoning'].startswith('Remote Canada'), 'string="true" is taken as written'
    assert arguments['pros'] == [{'text': 'Remote Canada', 'quote': 'Location: Canada'}]
    assert raw == RATING_STUB_THEN_DSML, 'the raw arguments come back for the Job Trace'
    assert any('recovered from leaked DSML' in r.getMessage() and 'SiliconFlow' in r.getMessage()
               for r in caplog.records)
    assert triage.tool_call_health()['dsml_recoveries'] == {'SiliconFlow': 1}


def test_a_complete_json_answer_before_the_dsml_call_gives_way_to_the_dsml_call():
    arguments, _raw = _reply('submit_answer', ANSWER_JSON_THEN_DSML).tool_arguments_with_source(
        'submit_answer', ANSWER_PARAMETERS)
    assert arguments['reason'] == 'The posting names no language requirement anywhere on the page.'


def test_the_last_of_several_dsml_invokes_is_used():
    call = ('<｜DSML｜ invoke name="submit_answer"><｜DSML｜ parameter name="value" string="true">first'
            '</｜DSML｜ parameter></｜DSML｜ invoke>')
    assert dsml_tool_call.parse_dsml_invoke(call + call.replace('first', 'second'), 'submit_answer') == (
        {'value': 'second'}, 2)


def test_a_dsml_call_that_breaks_the_schema_stays_unusable():
    broken = RATING_STUB_THEN_DSML.replace('string="false">3<', 'string="true">three<')
    with pytest.raises(triage.UnusableToolCallError, match='leaked DSML could not stand in'):
        _reply('submit_rating', broken).tool_arguments('submit_rating', RATING_PARAMETERS)


def test_a_non_deepseek_reply_is_never_read_as_dsml():
    with pytest.raises(triage.UnusableToolCallError, match='not JSON') as raised:
        _reply('submit_rating', RATING_STUB_THEN_DSML, model='z-ai/glm-5.3-flash').tool_arguments(
            'submit_rating', RATING_PARAMETERS)
    assert 'DSML could not' not in str(raised.value)


def test_a_reply_that_parses_never_goes_through_the_dsml_parser(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError('the DSML parser ran on a reply that parsed')

    monkeypatch.setattr(triage, 'parse_dsml_invoke', must_not_run)
    good = json.dumps({'quotes': [], 'reason': 'r', 'value': 'v'})
    assert _reply('submit_answer', good).tool_arguments_with_source('submit_answer', ANSWER_PARAMETERS) == (
        json.loads(good), '')


# The forced call end to end: the pin, the retry, the cost.

RANKED = {'ok': True, 'model': DEEPSEEK, 'report': 'r', 'ranked': [
    {'tag': 'siliconflow/fp8', 'quantization': 'fp8', 'effective_price_per_million': 1.95e-7},
    {'tag': 'stepfun/fp8', 'quantization': 'fp8', 'effective_price_per_million': 1.95e-7}]}
CHAT_OK = {'ok': True, 'content': '', 'model': DEEPSEEK, 'finish_reason': 'tool_calls', 'usage': {}}
BAD_ARGUMENTS = '{"value": "x"}</think><｜DSML｜ calls> unreadable'
SUBMIT_PARAMETERS = {'type': 'object', 'properties': {'value': {'type': 'string'}}, 'required': ['value']}


def _call(arguments: str) -> list:
    return [{'id': 'c1', 'type': 'function', 'function': {'name': 'submit', 'arguments': arguments}}]


async def _pin(monkeypatch):
    async def rank(url, tool_name, args, timeout_seconds=None):
        return json.dumps(RANKED)

    monkeypatch.setattr(endpoint_pin, 'call_mcp_tool', rank)
    await endpoint_pin.pin_single_turn_endpoints(DEEPSEEK)


async def test_an_unusable_forced_call_drops_the_endpoint_and_asks_the_next(monkeypatch):
    '''2026-12-20: siliconflow/fp8 stayed pinned through 70 unparseable replies.'''
    await _pin(monkeypatch)
    sent = []

    async def bad_then_good(url, tool_name, args, timeout_seconds=None):
        sent.append(args.get('provider'))
        arguments = BAD_ARGUMENTS if len(sent) == 1 else '{"value": "x"}'
        return json.dumps({**CHAT_OK, 'provider': 'SiliconFlow', 'tool_calls': _call(arguments), 'cost_usd': 0.0002})

    monkeypatch.setattr(triage, 'call_mcp_tool', bad_then_good)
    arguments, reply = await triage.chat_openrouter_tool('hi', 'submit', 'Submit it.', SUBMIT_PARAMETERS,
                                                         model=DEEPSEEK)
    assert arguments == {'value': 'x'}
    assert sent == ['siliconflow/fp8', 'stepfun/fp8']
    assert endpoint_pin.routing_for(DEEPSEEK)['provider'] == 'stepfun/fp8'
    assert reply.cost_usd == pytest.approx(0.0004), 'the unusable reply was paid for too'
    assert triage.tool_call_health()['unusable'] == {}


async def test_two_unusable_forced_calls_raise_and_are_counted_for_the_run_health(monkeypatch):
    await _pin(monkeypatch)

    async def always_bad(url, tool_name, args, timeout_seconds=None):
        return json.dumps({**CHAT_OK, 'provider': 'SiliconFlow', 'tool_calls': _call(BAD_ARGUMENTS),
                           'cost_usd': 0.0002})

    monkeypatch.setattr(triage, 'call_mcp_tool', always_bad)
    with pytest.raises(triage.UnusableToolCallError, match='not JSON') as raised:
        await triage.chat_openrouter_tool('hi', 'submit', 'Submit it.', SUBMIT_PARAMETERS, model=DEEPSEEK)
    assert raised.value.cost_usd == pytest.approx(0.0004)
    assert endpoint_pin.routing_for(DEEPSEEK)['provider'] == 'stepfun/fp8', 'dropped once'
    health = triage.tool_call_health()
    assert sum(health['unusable'].values()) == 1
    assert 'not JSON' in next(iter(health['unusable_first'].values()))


async def test_a_recovered_dsml_call_keeps_the_endpoint(monkeypatch):
    '''The user's choice (2026-12-21): a reply read from its DSML is an answer, not an endpoint failure.'''
    await _pin(monkeypatch)
    dsml = ('{"value": "</think><｜DSML｜ calls><｜DSML｜ invoke name="submit"><｜DSML｜ parameter name="value" '
            'string="true">x</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>')

    async def leaked(url, tool_name, args, timeout_seconds=None):
        return json.dumps({**CHAT_OK, 'provider': 'SiliconFlow', 'tool_calls': _call(dsml), 'cost_usd': 0.0002})

    monkeypatch.setattr(triage, 'call_mcp_tool', leaked)
    arguments, _ = await triage.chat_openrouter_tool('hi', 'submit', 'Submit it.', SUBMIT_PARAMETERS,
                                                           model=DEEPSEEK)
    assert arguments == {'value': 'x'}
    assert endpoint_pin.routing_for(DEEPSEEK)['provider'] == 'siliconflow/fp8'


def test_the_run_health_names_unusable_calls_and_dsml_recoveries():
    from agentic_job_search.agent import assess_run_health

    alerts = assess_run_health({'tool_call_health': {
        'unusable': {'ask_field': 3, '_ask': 1}, 'unusable_first': {'ask_field': 'arguments are not JSON'},
        'dsml_recoveries': {'SiliconFlow': 5}}})
    assert any(a.startswith('UNUSABLE TOOL CALLS 4 (ask_field 3, _ask 1)') and 'arguments are not JSON' in a
               for a in alerts)
    assert any(a.startswith('LEAKED DSML RECOVERED 5 time(s) (SiliconFlow 5)') for a in alerts)


# Every structured answer from a remote model is a forced function call (the user's rule, 2026-12-21).
# Text answers only where a reason is written here; a new chat_openrouter call fails this test.
TEXT_REPLY_ALLOWED = {
    ('agent.py', '_reference_summary_from'): 'the ideal-role profile is prose, not data',
    ('triage.py', 'rate_with_openrouter'): 'MODEL_NAME_RATING_TEXT_REPLY: GLM timed out as a function call (requirements: Known open issues)',
    ('salary.py', '_ask_model'): 'measured: worse as a forced call (replays 2026-12-21, 2026-12-22)',
    ('tools_generic.py', '_repost_match_openrouter'): 'measured: invented a match as a forced call (replays 2026-12-21, 2026-12-22)',
    ('location_model.py', 'ask'): 'replay only, not wired in; converts when wired (module docstring)',
    ('location_model.py', 'adjudicate'): 'replay only, not wired in; converts when wired (module docstring)',
}


def test_no_structured_answer_is_asked_as_json_in_text():
    import ast
    from pathlib import Path

    source_dir = Path(triage.__file__).parent
    found = set()
    for path in sorted(source_dir.glob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == 'chat_openrouter'):
                    found.add((path.name, function.name))
    assert found == set(TEXT_REPLY_ALLOWED), (
        'a chat_openrouter (JSON in text) call site was added or removed; ask a structured answer with '
        f'chat_openrouter_tool, or list the site with its reason. Found: {sorted(found)}')
