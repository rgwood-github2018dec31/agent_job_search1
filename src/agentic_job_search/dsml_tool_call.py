'''Recover Leaked DSML Tool Call: read a DeepSeek function call from the model's own DSML markup.

DeepSeek V4 writes a function call in its own XML-like format, DSML (DeepSeek-V4 paper, arxiv
2606.19348), and the serving endpoint converts it to OpenAI `tool_calls[].function.arguments` JSON.
On 2026-12-20 `siliconflow/fp8` sent 67 forced calls back with the raw DSML left in the arguments,
after a JSON object (sometimes `{ "rating": 5 }</think>` alone, sometimes a complete, different
answer), so the JSON did not parse and the answer was lost.

The DSML block is the model's complete call. It is read only when the regular parse or schema check
has already failed and the model is a DeepSeek one (ChatReply.tool_arguments); the result goes
through the same schema check.

Shape, with U+FF5C (fullwidth vertical line) around DSML:

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="submit_answer">
    <｜DSML｜ parameter name="reason" string="true">plain text</｜DSML｜ parameter>
    <｜DSML｜ parameter name="quotes" string="false">["a JSON value"]</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>
'''

import json
import re

DSML_MARKER = '<｜DSML｜'
DEEPSEEK_MODEL_PREFIX = 'deepseek/'

_INVOKE_RE = re.compile(r'<｜DSML｜\s*invoke\s+name="(?P<name>[^"]+)"\s*>(?P<body>.*?)</｜DSML｜\s*invoke\s*>',
                        re.DOTALL)
_PARAMETER_RE = re.compile(
    r'<｜DSML｜\s*parameter\s+name="(?P<name>[^"]+)"\s+string="(?P<string>true|false)"\s*>'
    r'(?P<value>.*?)</｜DSML｜\s*parameter\s*>', re.DOTALL)


class DsmlParseError(ValueError):
    '''The text holds DSML, but no complete invoke of the named function could be read from it.'''


def is_deepseek(*model_ids: str) -> bool:
    '''Whether any of these model ids (served or requested) is a DeepSeek model.'''
    return any(m.startswith(DEEPSEEK_MODEL_PREFIX) for m in model_ids if m)


def has_dsml(text: str) -> bool:
    return DSML_MARKER in text


def parse_dsml_invoke(text: str, name: str) -> tuple[dict, int]:
    '''(the arguments of the last complete DSML invoke of `name` in `text`, how many invokes of it there were).

    A `string="true"` parameter is taken as written; `string="false"` is a JSON value. Raises
    DsmlParseError naming the problem when no invoke of `name` is found or one of its values is not JSON.
    '''
    invokes = [m for m in _INVOKE_RE.finditer(text) if m['name'] == name]
    if not invokes:
        names = [m['name'] for m in _INVOKE_RE.finditer(text)]
        raise DsmlParseError(f'no complete DSML invoke of {name} (invokes found: {names})')
    body = invokes[-1]['body']
    arguments: dict = {}
    for parameter in _PARAMETER_RE.finditer(body):
        value = parameter['value']
        if parameter['string'] == 'false':
            try:
                value = json.loads(value)
            except json.JSONDecodeError as ex:
                raise DsmlParseError(f'DSML parameter {parameter["name"]!r} of {name} is marked non-string but '
                                     f'is not JSON ({ex}; {len(value)} chars, in the arguments quoted with this error)') from ex
        arguments[parameter['name']] = value
    if not arguments:
        raise DsmlParseError(f'the DSML invoke of {name} has no readable parameter ({len(body)} chars of body, in the '
                             'arguments quoted with this error)')
    return arguments, len(invokes)
