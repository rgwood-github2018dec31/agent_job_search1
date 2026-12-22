'''Builders for test doubles shared across test files.'''

import dataclasses
import json

from agentic_job_search.triage import ChatReply, extract_json_object

FAKE_CHAT_MODEL = 'fake/model'
FAKE_CHAT_PROVIDER = 'FakeProvider'


def chat_reply(content: str, cost_usd: float = 0.0, model: str = FAKE_CHAT_MODEL) -> ChatReply:
    '''What a stubbed `chat_openrouter` returns: `content`, served by a fake provider.'''
    return ChatReply(content=content, cost_usd=cost_usd, requested_model=model, model=model,
                     provider=FAKE_CHAT_PROVIDER, served_quantization='fp8', finish_reason='stop',
                     usage={'prompt_tokens': 1, 'completion_tokens': 1})


def openrouter_tool_reply(tool_name: str, arguments: str, cost_usd: float = 0.0, model: str = FAKE_CHAT_MODEL,
                          finish_reason: str = 'tool_calls') -> str:
    '''What the OpenRouter tool server returns for a forced function call whose arguments the model wrote
    as `arguments` (a JSON string, possibly broken): for stubbing triage.call_mcp_tool.'''
    return json.dumps({'ok': True, 'content': None, 'cost_usd': cost_usd, 'model': model, 'provider': FAKE_CHAT_PROVIDER,
                       'served_quantization': 'fp8', 'finish_reason': finish_reason,
                       'usage': {'prompt_tokens': 1, 'completion_tokens': 1},
                       'tool_calls': [{'id': 'c1', 'type': 'function',
                                       'function': {'name': tool_name, 'arguments': arguments}}]})


def as_tool(fake_chat):
    '''A stubbed `chat_openrouter` (prompt, **kwargs) -> ChatReply, as a `chat_openrouter_tool` stub.

    The JSON object in the canned reply's content becomes the forced call's arguments, checked by
    ChatReply.tool_arguments against the call's real schema, as production checks them. Content
    holding no JSON object is passed on as the raw arguments, so it raises UnusableToolCallError.
    '''
    async def fake_tool(prompt, tool_name, tool_description, parameters, local_purpose_slug='', **kwargs):
        reply = await fake_chat(prompt, **kwargs)
        try:
            arguments = json.dumps(extract_json_object(reply.content))
        except ValueError:
            arguments = reply.content
        call = [{'id': 'c1', 'type': 'function', 'function': {'name': tool_name, 'arguments': arguments}}]
        reply = dataclasses.replace(reply, tool_calls=call, finish_reason='tool_calls')
        return reply.tool_arguments(tool_name, parameters), reply

    return fake_tool
