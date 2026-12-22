'''Cheap-LLM helpers for Stage 2: local triage, and non-Anthropic rating calls.

OpenRouter and local Ollama models are reached through the pre-existing FastMCP
HTTP tool servers (tools_llm_remote_openrouter on :8006, tools_llm_local on
:8002), not through their raw HTTP APIs. A server that is down raises, and
callers treat that as a provider failure (fall through / fail open).

The generic MCP client (`call_mcp_tool`, `mcp_session`, `unwrap_exception`)
lives in utils_tools_n_agents_common.mcp_client, shared with agent_meta1 and
agent_stock_trends1.
'''

import collections
import dataclasses
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import jsonschema
from utils_tools_n_agents_common.local_llm_context import context_window_tokens
from utils_tools_n_agents_common.mcp_client import call_mcp_tool, unwrap_exception
from utils_tools_n_agents_common.models import OLLAMA_MODEL_NAME_TRIAGE, route_for

from agentic_job_search import job_trace, shadow
from agentic_job_search.config import (
    LLM_LOCAL_MCP_URL,
    LLM_LOCAL_PROVIDER,
    LLM_LOCAL_PURPOSE_RATING,
    LLM_LOCAL_PURPOSE_TRIAGE,
    LLM_LOCAL_SERVICE_NAME,
    LLM_MCP_CALL_TIMEOUT_SECONDS,
    LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS,
    LLM_OPENROUTER_MCP_URL,
    LOCAL_LLM_NUM_CTX_MINIMUM,
    LOCAL_LLM_TEMPERATURE,
    LOCAL_LLM_UNCAPPED_ANSWER_TOKENS,
    LOG_SNIPPET_MAX_CHARS,
    MODEL_NAME_RATING_TEXT_REPLY,
    MODEL_NAME_SINGLE_TURN,
    RATING_MAX,
    RATING_MIN,
    RATING_TEMPERATURE,
    TRIAGE_THRESHOLD,
)
from agentic_job_search.dsml_tool_call import DsmlParseError, has_dsml, is_deepseek, parse_dsml_invoke
from agentic_job_search.endpoint_pin import endpoint_failed, http_status_of, routing_for
from agentic_job_search.text_budget import quote_for_error

logger = logging.getLogger(__name__)


PROVIDER_UNAVAILABLE_STATUSES = frozenset({401, 402, 403, 429})


class ProviderUnavailableError(RuntimeError):
    '''The remote LLM provider itself is refusing every call - unpaid, unauthorised, or throttled.

    Distinct from a one-off failure, and the distinction decides control flow. A page that would
    not load breaks ONE query and the next should still run; a 402 breaks EVERY query, so retrying
    per query burns the remaining requests and their human-emulation pacing delays on calls that
    cannot succeed, then reports "0 jobs" as though the searches had simply found nothing. That is
    exactly what happened on 2026-09-02: six queries, six 402s, ~70s of pacing between them, and
    the Anthropic fallback -- which exists precisely for this -- never fired, because `run_scraper`
    swallowed each failure and returned normally.

    Same shape as `AgentApiError` in tools_generic (2026-08-24): a systemic API-level fault must
    abort the loop, while a per-item fault warns and continues.
    '''

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class TruncatedResponseError(RuntimeError):
    '''The model hit its output ceiling mid-answer, so the body is incomplete.

    Distinct from a malformed response, and the distinction is the whole point: a truncated JSON
    body is not a parse bug to be worked around, it is a request that needs re-issuing with more
    room. Before this existed, `chat_openrouter` inspected `finish_reason` only when `content` was
    null, so a truncated NON-empty body went to `extract_json_object` as if it were complete and
    surfaced as "No JSON object found in LLM response" — which reads like a fence or a prose
    wrapper and sent the 2026-09 diagnosis down exactly that dead end. `finish_reason` was in the
    payload the entire time.
    '''

    def __init__(self, message: str, max_tokens: int | None = None):
        super().__init__(message)
        self.max_tokens = max_tokens


def provider_error(context: str, error_text: str) -> RuntimeError:
    '''Classify an OpenRouter MCP failure as systemic (provider) or one-off.

    Returns the exception rather than raising it, so call sites keep their `raise` visible.
    '''
    status = http_status_of(error_text)
    message = f'{context}: {error_text}'
    if status in PROVIDER_UNAVAILABLE_STATUSES:
        return ProviderUnavailableError(message, status=status)
    return RuntimeError(message)


class LocalModelMissingError(RuntimeError):
    '''OLLAMA_MODEL_NAME_TRIAGE is not installed on the Ollama server behind the local MCP tool server.

    Distinct from the server being down: that is the fail-open case this module is designed
    around, while this is a misconfiguration that silently disables triage on every job.
    '''


def extract_json_object(text: str) -> dict:
    '''Extract the first JSON object from text that may contain prose around it.'''
    decoder = json.JSONDecoder()
    start = text.find('{')
    # A '{' that does not start valid JSON is expected in prose; only the last failure matters,
    # and it is chained onto the final error below rather than logged per candidate.
    last_error: json.JSONDecodeError | None = None
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as ex:
            last_error = ex
        start = text.find('{', start + 1)
    # Head AND tail, deliberately. The head-only message is why this was first misdiagnosed as a
    # ```json fence problem: the fence is at the head and the fault is always in the tail (a
    # truncated body, or `"reasoning":Exceptional` with the opening quote missing). Fences have
    # always parsed here — raw_decode scans from the first '{' and ignores everything around it.
    raise ValueError(
        f'No JSON object found in LLM response ({len(text)} chars). '
        f'Head: {text[:LOG_SNIPPET_MAX_CHARS]!r} ... Tail: {text[-LOG_SNIPPET_MAX_CHARS:]!r}'
        + (f' Last decode error: {last_error}' if last_error else '')
    ) from last_error


_Parsed = TypeVar('_Parsed')


@dataclass(frozen=True)
class ChatReply:
    '''One OpenRouter completion and who served it.

    Returning only (content, cost) is how a provider's "Your quota is exhausted" notice, sent back
    as an ordinary completion, failed later as "No JSON object found" with no record of which
    provider had sent it (2026-10-14). Everything the server reports about the call stays here, so
    a caller whose parse fails can say which model, provider and finish_reason produced the text.
    '''

    content: str
    cost_usd: float
    requested_model: str
    model: str
    provider: str
    served_quantization: str
    finish_reason: str
    usage: dict = field(default_factory=dict)
    # The model's own confidence (1-5): its CONFIDENCE line cut from `content`, or the `confidence`
    # argument of a forced tool call. Asked only in shadow mode (2026-11-12); None otherwise.
    confidence: int | None = None
    # The function calls the model made, as the server returned them; empty for a text answer.
    tool_calls: list = field(default_factory=list)
    # The endpoint routing the call was sent with (endpoint_pin.routing_for at the time); {} unpinned.
    routing: dict = field(default_factory=dict)

    def describe(self) -> str:
        '''The call's metadata in one line, for log lines and exception messages.'''
        served = self.model if self.model == self.requested_model else f'{self.model} (requested {self.requested_model})'
        return (f'model={served} provider={self.provider or "?"} quantization={self.served_quantization or "?"} '
                f'finish_reason={self.finish_reason or "?"} tokens={self.usage.get("prompt_tokens")}/'
                f'{self.usage.get("completion_tokens")} cost=${self.cost_usd:.6f}')

    def parse(self, coerce: Callable[[dict], _Parsed] | None = None, what: str = 'reply') -> _Parsed | dict:
        '''The content's JSON object, run through `coerce` when given.

        A parse or validation failure raises ValueError carrying the call's metadata and the
        content: whether it was a model's slip or a provider's notice, the log alone tells.
        '''
        try:
            obj = extract_json_object(self.content)
            return coerce(obj) if coerce is not None else obj
        except (ValueError, KeyError, TypeError) as ex:
            raise ValueError(
                f'OpenRouter {what} unusable ({type(ex).__name__}: {ex}) — {self.describe()}; '
                f'content: {quote_for_error(self.content, f"unusable OpenRouter {what} from {self.model}")!r}'
            ) from ex

    def coerce_arguments(self, coerce: Callable[[dict], _Parsed], arguments: dict, what: str) -> _Parsed:
        '''`coerce(arguments)` for a forced call's checked arguments: what the schema cannot say (a
        registrable domain, a value from a list read at run time). A failure raises ValueError with
        the call's metadata and the arguments, as `parse` does for a text reply.'''
        try:
            return coerce(arguments)
        except (ValueError, KeyError, TypeError) as ex:
            raise ValueError(
                f'OpenRouter {what} unusable ({type(ex).__name__}: {ex}) — {self.describe()}; arguments: '
                f'{quote_for_error(json.dumps(arguments, ensure_ascii=False), f"unusable {what} from {self.model}")!r}'
            ) from ex

    def tool_arguments(self, name: str, parameters: dict) -> dict:
        '''The arguments of the one call to `name`, checked against its JSON schema `parameters`.

        Raises UnusableToolCallError naming what is wrong (no call, another function, arguments that
        are not a JSON object or break the schema), with the call's metadata and the raw arguments.
        '''
        return self.tool_arguments_with_source(name, parameters)[0]

    def tool_arguments_with_source(self, name: str, parameters: dict) -> tuple[dict, str]:
        '''tool_arguments, with the raw arguments when they were recovered from leaked DSML ('' otherwise).

        Only after the regular parse or schema check failed, and only for a DeepSeek model, the
        arguments are read from the DSML markup the endpoint left in them (Recover Leaked DSML Tool
        Call, dsml_tool_call). The recovered arguments pass the same schema check, or the regular
        failure is raised with the DSML failure added.
        '''
        try:
            return self._strict_tool_arguments(name, parameters), ''
        except UnusableToolCallError as ex:
            raw = ex.raw_arguments
            if not (ex.recoverable and is_deepseek(self.model, self.requested_model) and has_dsml(raw)):
                raise
            try:
                arguments, invokes = parse_dsml_invoke(raw, name)
                jsonschema.validate(arguments, parameters)
            except (DsmlParseError, jsonschema.ValidationError) as dsml_ex:
                problem = (dsml_ex.message if isinstance(dsml_ex, jsonschema.ValidationError) else str(dsml_ex))
                raise UnusableToolCallError(f'{ex} — and the leaked DSML could not stand in: {problem}',
                                            cost_usd=self.cost_usd, raw_arguments=raw) from dsml_ex
            logger.warning(f'{name} arguments recovered from leaked DSML ({self.describe()}; '
                           f'{invokes} invoke(s) of {name}, the last one used): the regular parse failed with {ex}')
            _dsml_recoveries[self.provider or '?'] += 1
            return arguments, raw

    def _strict_tool_arguments(self, name: str, parameters: dict) -> dict:
        def unusable(problem: str, raw: str, recoverable: bool = False) -> UnusableToolCallError:
            return UnusableToolCallError(
                f'OpenRouter {name} call unusable: {problem} — {self.describe()}; '
                f'arguments: {quote_for_error(raw, f"{name} arguments from {self.model}")!r}',
                cost_usd=self.cost_usd, raw_arguments=raw if isinstance(raw, str) else json.dumps(raw),
                recoverable=recoverable)
        calls = [c.get('function') or {} for c in self.tool_calls if isinstance(c, dict)]
        if not calls:
            raise unusable('the model answered in text and called no function', self.content)
        mine = [c for c in calls if c.get('name') == name]
        if len(mine) != 1:
            raise unusable(f'{len(mine)} calls to {name} among {[c.get("name") for c in calls]}', json.dumps(calls))
        raw = mine[0].get('arguments') or ''
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError as ex:
            raise unusable(f'arguments are not JSON ({ex})', raw, recoverable=True) from ex
        if not isinstance(arguments, dict):
            raise unusable(f'arguments are a {type(arguments).__name__}, not an object', str(raw), recoverable=True)
        try:
            jsonschema.validate(arguments, parameters)
        except jsonschema.ValidationError as ex:
            where = '/'.join(str(part) for part in ex.absolute_path) or '(top level)'
            raise unusable(f'arguments break the schema at {where}: {ex.message}', str(raw),
                           recoverable=isinstance(raw, str)) from ex
        return arguments


class UnusableToolCallError(ValueError):
    '''A complete reply to a forced function call that holds no usable call (ChatReply.tool_arguments).'''

    def __init__(self, message: str, cost_usd: float = 0.0, raw_arguments: str = '', recoverable: bool = False):
        super().__init__(message)
        self.cost_usd = cost_usd   # the call was paid for all the same
        self.raw_arguments = raw_arguments
        # The one call to the function was there, but its arguments did not parse or broke the schema:
        # the case leaked DSML can explain (dsml_tool_call). Not for no call or the wrong function.
        self.recoverable = recoverable


# Recover Leaked DSML Tool Call: recoveries this run, per provider, for the run health.
_dsml_recoveries: collections.Counter[str] = collections.Counter()
# Forced function calls that stayed unusable (after any recovery and endpoint retry), per call site.
_unusable_tool_calls: collections.Counter[str] = collections.Counter()
_unusable_tool_call_first: dict[str, str] = {}


def tool_call_health() -> dict:
    '''This run's forced-call trouble, for assess_run_health: DSML recoveries per provider and
    unusable calls per call site with the first error of each.'''
    return {'dsml_recoveries': dict(_dsml_recoveries), 'unusable': dict(_unusable_tool_calls),
            'unusable_first': dict(_unusable_tool_call_first)}


def _field(data: dict, key: str, kinds: type | tuple[type, ...], raw: str) -> Any:
    '''data[key] when it has one of `kinds`; raises naming the field, with the whole reply.'''
    value = data.get(key)
    if not isinstance(value, kinds):
        raise ValueError(f'OpenRouter chat reply field {key!r} is {type(value).__name__}, not {kinds}: '
                         f'{quote_for_error(raw, "OpenRouter chat reply")!r}')
    return value


async def chat_openrouter(
    prompt: str, system: str = '', model: str = MODEL_NAME_SINGLE_TURN, max_tokens: int | None = None,
    timeout_seconds: float = LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS, temperature: float | None = None,
) -> ChatReply:
    '''One completion via the OpenRouter MCP server, recorded in the current Job Trace in full:
    prompt, reply or error, who served it, tokens, cost and latency (see _chat_openrouter).'''
    call_site = job_trace.caller_name()
    if route_for(model) == 'ollama':
        return await _chat_local_as_reply(prompt, system, model, max_tokens, temperature, call_site)
    # In shadow mode the remote answer comes with the model's own confidence, recorded beside the
    # local model's; the line is cut off again below, so no caller ever sees it. Asked only then
    # (2026-11-12): it changed every production prompt to collect data nothing in a run reads.
    shadowing = shadow.active()
    if shadowing:
        prompt = shadow.with_confidence_request(prompt)
    started = time.monotonic()
    try:
        reply = await _chat_openrouter(prompt, system, model, max_tokens, timeout_seconds, temperature)
    except Exception as ex:
        job_trace.record('llm_call', transport='openrouter', call_site=call_site, model=model, system=system,
                         prompt=prompt, error=unwrap_exception(ex), seconds=round(time.monotonic() - started, 2))
        raise
    seconds = round(time.monotonic() - started, 2)
    content, confidence = shadow.split_confidence(reply.content) if shadowing else (reply.content, None)
    reply = dataclasses.replace(reply, content=content, confidence=confidence)
    if shadowing:
        shadow.enqueue(call_site=call_site, system=system, prompt=prompt, temperature=temperature, remote={
            'model': model, 'served_model': reply.model, 'provider': reply.provider, 'content': content,
            'confidence': confidence, 'finish_reason': reply.finish_reason, 'cost_usd': reply.cost_usd,
            'seconds': seconds})
    job_trace.record('llm_call', transport='openrouter', call_site=call_site, model=model, system=system,
                     prompt=prompt, reply=reply.content, served_model=reply.model, provider=reply.provider,
                     quantization=reply.served_quantization, finish_reason=reply.finish_reason,
                     usage=reply.usage, cost_usd=reply.cost_usd, seconds=seconds, confidence=reply.confidence)
    return reply


async def chat_openrouter_tool(
    prompt: str, tool_name: str, tool_description: str, parameters: dict, system: str = '',
    model: str = MODEL_NAME_SINGLE_TURN, max_tokens: int | None = None,
    timeout_seconds: float = LLM_MCP_SINGLE_TURN_TIMEOUT_SECONDS, temperature: float | None = None,
    local_purpose_slug: str = '',
) -> tuple[dict, ChatReply]:
    '''One completion that must answer by calling `tool_name` (forced through `tool_choice`):
    (its arguments, checked against the JSON schema `parameters`; the reply).

    The answer arrives as structured arguments, not as JSON dug out of prose (2026-11-12): no
    fence, no prose around it, no half-closed object, and the schema is checked here rather than
    field by field at each call site. A reply with no usable call raises UnusableToolCallError.
    Recorded in the Job Trace like chat_openrouter, the arguments as the reply.

    In shadow mode the schema gains an optional `confidence`, cut from the arguments into
    `reply.confidence`; the local model, which has no function calls, is asked for the same
    arguments as a JSON object in text.

    A local model gets the schema as Ollama's `format`, which constrains decoding to it, and is logged
    by tools_llm_local under `local_purpose_slug` (default: the call site in kebab case).
    '''
    call_site = job_trace.caller_name()
    if route_for(model) == 'ollama':
        reply = await _chat_local_as_reply(local_tool_request(prompt, tool_name), system, model, max_tokens,
                                           temperature, call_site, output_format=parameters, tool_name=tool_name,
                                           purpose_slug=local_purpose_slug)
        return reply.tool_arguments(tool_name, parameters), reply
    shadowing = shadow.active()
    if shadowing:
        parameters = shadow.with_confidence_property(parameters)
    tools = [{'type': 'function', 'function': {'name': tool_name, 'description': tool_description,
                                               'parameters': parameters}}]
    tool_choice = {'type': 'function', 'function': {'name': tool_name}}
    trace = {'transport': 'openrouter', 'call_site': call_site, 'model': model, 'system': system, 'prompt': prompt,
             'tool': tool_name}
    retried = False
    discarded_cost = 0.0   # an unusable call asked again on another endpoint: paid all the same
    while True:
        started = time.monotonic()
        try:
            reply = await _chat_openrouter(prompt, system, model, max_tokens, timeout_seconds, temperature,
                                           tools=tools, tool_choice=tool_choice)
        except Exception as ex:
            job_trace.record('llm_call', **trace, error=unwrap_exception(ex),
                             seconds=round(time.monotonic() - started, 2))
            raise
        seconds = round(time.monotonic() - started, 2)
        served = {'served_model': reply.model, 'provider': reply.provider, 'quantization': reply.served_quantization,
                  'finish_reason': reply.finish_reason, 'usage': reply.usage, 'cost_usd': reply.cost_usd,
                  'seconds': seconds}
        try:
            arguments, recovered_from = reply.tool_arguments_with_source(tool_name, parameters)
            break
        except UnusableToolCallError as ex:
            job_trace.record('llm_call', **trace, **served, reply=reply.content, tool_calls=reply.tool_calls,
                             error=unwrap_exception(ex))
            # A forced call whose arguments do not parse, break the schema or call another function is
            # the endpoint's fault as much as an answer in text is (2026-11-12): on 2026-12-20
            # siliconflow/fp8 stayed pinned through 70 such replies. Dropped, and the call asked once more.
            # An answer in text (no tool_calls) was already dropped and asked again in _chat_openrouter.
            if not retried and reply.tool_calls and endpoint_failed(model, reply.routing, ex):
                discarded_cost += reply.cost_usd
                retried = True
                continue
            _unusable_tool_calls[call_site] += 1
            _unusable_tool_call_first.setdefault(call_site, str(ex))
            if discarded_cost:
                ex.cost_usd += discarded_cost
            raise
    if recovered_from:
        # The raw arguments, DSML and all, beside the recovered answer recorded below.
        job_trace.record('dsml_recovery', call_site=call_site, tool=tool_name, provider=reply.provider,
                         raw_arguments=recovered_from)
    confidence = arguments.pop(shadow.CONFIDENCE_KEY, None) if shadowing else None
    reply = dataclasses.replace(reply, confidence=confidence, cost_usd=reply.cost_usd + discarded_cost)
    answer = json.dumps(arguments, ensure_ascii=False)
    if shadowing:
        shadow.enqueue(call_site=call_site, system=system, prompt=shadow.as_text_request(prompt, tool_name, parameters),
                       temperature=temperature, remote={
                           'model': model, 'served_model': reply.model, 'provider': reply.provider, 'content': answer,
                           'confidence': confidence, 'finish_reason': reply.finish_reason,
                           'cost_usd': reply.cost_usd, 'seconds': seconds, 'tool': tool_name})
    job_trace.record('llm_call', **trace, **served, reply=answer, confidence=confidence)
    return arguments, reply


def local_tool_request(prompt: str, tool_name: str) -> str:
    '''A forced function call's prompt as a local model gets it: the arguments asked as a JSON object in text.
    The schema itself goes as Ollama's `format`, which constrains decoding to it.'''
    return f'{prompt}\n\nInstead of calling {tool_name}, reply with ONLY a JSON object holding its arguments.'


def local_purpose_slug(call_site: str) -> str:
    '''The purpose_slug tools_llm_local logs for a single-turn call: its call site in kebab case.'''
    return call_site.strip('_').replace('_', '-') or 'single-turn'


async def _chat_local_as_reply(
    prompt: str, system: str, model: str, max_tokens: int | None, temperature: float | None, call_site: str,
    output_format: dict | None = None, tool_name: str = '', purpose_slug: str = '',
) -> ChatReply:
    '''One single-turn call on a local model (Choose Model Per Task), as a ChatReply: free, served by
    LLM_LOCAL_PROVIDER. A forced function call (`tool_name`) is answered as JSON constrained to its schema and
    returned as that one call, so ChatReply.tool_arguments checks it exactly as it checks a remote one.
    Recorded in the Job Trace like a remote call; raises whatever the local call raised.'''
    started = time.monotonic()
    trace = {'transport': 'ollama', 'call_site': call_site, 'model': model, 'system': system, 'prompt': prompt,
             **({'tool': tool_name} if tool_name else {})}
    try:
        content = await _generate_local(prompt, system, model, max_tokens,
                                        purpose_slug=purpose_slug or local_purpose_slug(call_site),
                                        output_format=output_format, temperature=temperature)
    except Exception as ex:
        job_trace.record('llm_call', **trace, error=unwrap_exception(ex), seconds=round(time.monotonic() - started, 2))
        raise
    job_trace.record('llm_call', **trace, reply=content, seconds=round(time.monotonic() - started, 2))
    tool_calls = [{'id': 'call_local_0', 'type': 'function',
                   'function': {'name': tool_name, 'arguments': content}}] if tool_name else []
    return ChatReply(content='' if tool_name else content, cost_usd=0.0, requested_model=model, model=model,
                     provider=LLM_LOCAL_PROVIDER, served_quantization='', finish_reason='stop', tool_calls=tool_calls)


async def _chat_openrouter(
    prompt: str, system: str, model: str, max_tokens: int | None, timeout_seconds: float,
    temperature: float | None = None, tools: list[dict] | None = None, tool_choice: dict | None = None,
) -> ChatReply:
    """One completion via the OpenRouter MCP server, with who served it (ChatReply).

    `max_tokens` defaults to None, i.e. it is NOT SENT and the model's own ceiling applies. There
    is nothing to protect against here: the MCP tool declares it optional and applies no clamp,
    `glm-5.3-flash` allows 131,072 completion tokens, and the two agentic call sites
    (scrape_openrouter, extract_openrouter) have always sent nothing. The former 3000 default was
    chosen by no call site — all eight simply inherited it — and every one of the 13 truncations
    across 2026-09-01..03 was `completion_tokens: 3000` exactly, surviving a model change.

    Removing it should also LOWER cost: a truncated company-match paid for 3000 reasoning tokens,
    returned null, and then paid again for the Anthropic fallback. Finishing the answer is cheaper
    than paying for both halves of a failure.
    """
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})
    args = {'messages': messages, 'model': model}
    if max_tokens is not None:
        args['max_tokens'] = max_tokens
    # None is not sent: the provider's default applies.
    if temperature is not None:
        args['temperature'] = temperature
    if tools:
        args['tools'] = tools
        args['tool_choice'] = tool_choice
    retried = False
    discarded_cost = 0.0   # a forced call answered in text, then asked again: paid all the same
    while True:
        routing = routing_for(model)
        try:
            raw = await call_mcp_tool(LLM_OPENROUTER_MCP_URL, 'chat', {**args, **routing},
                                      timeout_seconds=timeout_seconds)
        except Exception as ex:
            if endpoint_failed(model, routing, ex) and not retried:
                retried = True
                continue
            raise
        try:
            data = json.loads(raw)
        except ValueError as ex:
            raise ValueError(f'OpenRouter chat reply for {model} is not JSON ({ex}): '
                             f'{quote_for_error(raw, "OpenRouter chat reply")!r}') from ex
        if not isinstance(data, dict):
            raise ValueError(f'OpenRouter chat reply for {model} is not an object: {quote_for_error(raw, "OpenRouter chat reply")!r}')
        if data.get('ok') is True:
            # A forced call answered in text: the endpoint ignores `tool_choice` (rank_providers checks
            # only that it lists `tools`). Left on the pin, every forced call of the run would fail the
            # same way, each gate field keeping the extractor's value and each rating going to a
            # fallback model, so the endpoint is dropped and the call asked once more (2026-11-12).
            if tools and not data.get('tool_calls') and not retried and endpoint_failed(
                    model, routing, f'answered in text although {tool_choice} was forced'):
                discarded_cost += float(data.get('cost_usd') or 0.0)
                logger.warning(f"Forced function call to {model} on {routing.get('provider')} came back as text "
                               f"(${data.get('cost_usd') or 0:.5f}, counted with the call); asking again on the "
                               f'next endpoint')
                retried = True
                continue
            break
        if endpoint_failed(model, routing, str(data.get('error') or raw)) and not retried:
            retried = True
            continue
        # The whole reply, not just `error`: the server's other fields say who failed.
        raise provider_error(f'OpenRouter chat failed for {model}', quote_for_error(raw, 'OpenRouter chat failure reply'))
    _field(data, 'content', (str, type(None)), raw)
    _field(data, 'tool_calls', (list, type(None)), raw)
    usage = data.get('usage') or {}
    if data.get('cost_usd') is None:
        logger.warning(f'OpenRouter reported no cost for a {model} call (counted as $0): '
                       f'{quote_for_error(raw, "OpenRouter chat reply with no cost")}')
    reply = ChatReply(
        content=data.get('content') or '', cost_usd=float(data.get('cost_usd') or 0.0) + discarded_cost,
        requested_model=model, model=str(data.get('model') or model), provider=str(data.get('provider') or ''),
        served_quantization=str(data.get('served_quantization') or ''),
        finish_reason=str(data.get('finish_reason') or ''), usage=usage if isinstance(usage, dict) else {},
        tool_calls=data.get('tool_calls') or [],
        routing=routing,
    )
    # Checked BEFORE the content test, and regardless of whether content is empty: a truncated
    # non-empty body is the case that used to reach the JSON parser disguised as a parse failure.
    if reply.finish_reason == 'length':
        raise TruncatedResponseError(
            f'OpenRouter response truncated (finish_reason=length): max_tokens={max_tokens}, '
            f'content_chars={len(reply.content)} — {reply.describe()}',
            max_tokens=max_tokens,
        )
    if not reply.content and not reply.tool_calls:
        raise RuntimeError(f'OpenRouter chat returned empty content — {reply.describe()}; '
                           f'reply: {quote_for_error(raw, "OpenRouter empty-content reply")!r}')
    return reply


async def list_local_models() -> list[str]:
    '''Names of the models actually installed on the local Ollama server.'''
    raw = await call_mcp_tool(LLM_LOCAL_MCP_URL, 'list_models', {})
    try:
        data = json.loads(raw)
    except ValueError as ex:
        raise ValueError(f'Local list_models reply is not JSON ({ex}): {quote_for_error(raw, "local list_models reply")!r}') from ex
    # An error reply used to read as "no models installed", which then reported the triage model
    # as missing: a false diagnosis that disables triage.
    if not isinstance(data, dict) or not isinstance(data.get('models'), list):
        raise ValueError(f'Local list_models reply has no models list: {quote_for_error(raw, "local list_models reply")!r}')
    return [m['name'] for m in data['models'] if isinstance(m, dict) and m.get('name')]


def _looks_like_missing_model(message: str) -> bool:
    """Whether a failure message is Ollama saying the requested model is not installed.

    Ollama answers /api/generate for an unknown tag with a 404 carrying
    {"error": "model 'x' not found"}, so both halves are checked rather than treating every
    404 as a missing model.
    """
    lowered = message.lower()
    return 'not found' in lowered and ('model' in lowered or '/api/generate' in lowered)


async def _describe_missing_model(model: str) -> str:
    installed = []
    try:
        installed = await list_local_models()
    except Exception as ex:  # listing is best-effort; the missing model is the finding
        logger.warning(f'Could not list installed local models: {unwrap_exception(ex)}')
    listed = ', '.join(installed) if installed else '<could not list installed models>'
    return (
        f'Local model {model!r} is not installed on the Ollama server behind '
        f'{LLM_LOCAL_MCP_URL}. Installed models: {listed}. '
        f'Point OLLAMA_MODEL_NAME_TRIAGE (utils_tools_n_agents_common.models) at one of these, or pull the missing model.'
    )


async def generate_local(
    prompt: str,
    system: str = '',
    model: str = OLLAMA_MODEL_NAME_TRIAGE,
    max_tokens: int | None = None,
    *,
    purpose_slug: str,
    output_format: dict | None = None,
) -> str:
    '''One local completion, recorded in the current Job Trace in full (see _generate_local).'''
    call_site = job_trace.caller_name()
    started = time.monotonic()
    try:
        response = await _generate_local(prompt, system, model, max_tokens, purpose_slug=purpose_slug,
                                         output_format=output_format)
    except Exception as ex:
        job_trace.record('llm_call', transport='ollama', call_site=call_site, model=model, system=system,
                         prompt=prompt, error=unwrap_exception(ex), seconds=round(time.monotonic() - started, 2))
        raise
    job_trace.record('llm_call', transport='ollama', call_site=call_site, model=model, system=system,
                     prompt=prompt, reply=response, seconds=round(time.monotonic() - started, 2))
    return response


async def _generate_local(
    prompt: str,
    system: str,
    model: str,
    max_tokens: int | None,
    *,
    purpose_slug: str,
    output_format: dict | None = None,
    temperature: float | None = None,
) -> str:
    """One completion via the local Ollama MCP server. Returns the response text.

    `temperature` None means LOCAL_LLM_TEMPERATURE.

    `output_format`, a JSON schema, constrains decoding so the reply always parses as it.

    `purpose_slug` (why this call is made — one of the LLM_LOCAL_PURPOSE_* constants) is required,
    and is sent with LLM_LOCAL_SERVICE_NAME so the server's call log can trace a model loading in
    Ollama back to this program and this call site.

    The context window (`num_ctx`, required by the server) holds system + prompt, the answer
    (max_tokens, else LOCAL_LLM_UNCAPPED_ANSWER_TOKENS) and a margin, and is at least
    LOCAL_LLM_NUM_CTX_MINIMUM so every call of one model shares a window. A prompt no local window
    holds raises ContextWindowTooLargeError (a ValueError) before anything is sent. A reply whose
    prompt filled the window carries the server's 'notices', logged here as a WARNING.

    Raises LocalModelMissingError - naming the installed models - when the tag is gone, so a
    misconfiguration is distinguishable from the server being down. Every other failure is
    re-raised untouched: a down server must keep reading as a down server.
    """
    answer_tokens = LOCAL_LLM_UNCAPPED_ANSWER_TOKENS if max_tokens is None else max_tokens
    num_ctx = context_window_tokens(len(system) + len(prompt), answer_tokens, minimum_tokens=LOCAL_LLM_NUM_CTX_MINIMUM)
    try:
        args = {
            'prompt': prompt, 'system': system, 'model': model,
            'temperature': LOCAL_LLM_TEMPERATURE if temperature is None else temperature,
            'num_ctx': num_ctx, 'service_name': LLM_LOCAL_SERVICE_NAME, 'purpose_slug': purpose_slug,
        }
        if max_tokens is not None:
            args['max_tokens'] = max_tokens
        if output_format is not None:
            args['output_format'] = output_format
        raw = await call_mcp_tool(LLM_LOCAL_MCP_URL, 'generate', args, timeout_seconds=LLM_MCP_CALL_TIMEOUT_SECONDS)
    except Exception as ex:
        if _looks_like_missing_model(unwrap_exception(ex)):
            raise LocalModelMissingError(await _describe_missing_model(model)) from ex
        raise
    try:
        data = json.loads(raw)
    except ValueError as ex:
        raise ValueError(f'Local generate reply ({model}) is not JSON ({ex}): {quote_for_error(raw, "local generate reply")!r}') from ex
    if not isinstance(data, dict):
        raise ValueError(f'Local generate reply ({model}) is not an object: {quote_for_error(raw, "local generate reply")!r}')
    if data.get('error') or data.get('ok') is False:
        raise RuntimeError(f'Local generate ({model}) reported an error: {quote_for_error(raw, "local generate error reply")!r}')
    done_reason = data.get('done_reason')
    meta = (f'model={data.get("model") or model} done={data.get("done")} done_reason={done_reason} '
            f'tokens={data.get("prompt_eval_count")}/{data.get("eval_count")} num_ctx={num_ctx}')
    for notice in data.get('notices') or ():
        logger.warning(f'Local generate ({purpose_slug}): {notice} — {meta}')
    if done_reason == 'length':
        raise TruncatedResponseError(
            f'Local LLM response truncated (done_reason=length): max_tokens={max_tokens}, '
            f'response_chars={len(data.get("response") or "")} — {meta}', max_tokens=max_tokens,
        )
    response = data.get('response')
    if not isinstance(response, str) or not response:
        raise RuntimeError(f'Local LLM returned no response text — {meta}; reply: {quote_for_error(raw, "local generate reply")!r}')
    return response


async def preflight_local_model(model: str = OLLAMA_MODEL_NAME_TRIAGE) -> str | None:
    '''None when `model` is installed, otherwise a message naming what IS installed.

    Also None when the server itself is unreachable - that is the already-handled fail-open
    case, not a misconfiguration, and reporting it here would cry wolf on every run made with
    the tool servers stopped.
    '''
    try:
        installed = await list_local_models()
    except Exception as ex:
        logger.info(f'Local LLM server unreachable, skipping model preflight: {unwrap_exception(ex)}')
        return None
    if model in installed:
        return None
    return await _describe_missing_model(model)


TRIAGE_INSTRUCTIONS = '''You are a fast job-fit triage filter. Score how well the job posting below fits the candidate profile on a 1-5 scale:
1 = clear non-fit (wrong field, wrong location, hard deal-breaker)
2 = weak fit (major gaps or mismatches)
3 = plausible fit (worth a closer look)
4 = good fit
5 = excellent fit

Be conservative: when unsure, score HIGHER so a stronger model takes a closer look. Only score 1-2 when the mismatch is obvious.

Respond with ONLY a JSON object:
{"score": <1-5>, "reason": "<one sentence>", "quote": "<words of the job posting that support the score, copied as written>"}'''


# The reply's shape, enforced by the local server (output_format). Asked only in words, the triage
# model left a stray quote after a long cited passage on 7 of 24 replies to the 2026-10-28 run's
# prompts, failing triage open on 2 of its 10 jobs; with the schema, 0 of 24.
TRIAGE_OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {
        'score': {'type': 'integer', 'minimum': RATING_MIN, 'maximum': RATING_MAX},
        'reason': {'type': 'string'},
        'quote': {'type': 'string'},
    },
    'required': ['score', 'reason', 'quote'],
}


async def triage_job_fit(job_text: str, profile_block: str) -> dict | None:
    """Score a job extract 1-5 with the local LLM. Returns {'score', 'reason'},
    or None if the local server is unavailable or the response is unusable (fail open)."""
    prompt = f'{profile_block}\n\n--- JOB POSTING ---\n{job_text}\n--- END JOB POSTING ---'
    try:
        response = await generate_local(prompt, system=TRIAGE_INSTRUCTIONS, purpose_slug=LLM_LOCAL_PURPOSE_TRIAGE,
                                        output_format=TRIAGE_OUTPUT_SCHEMA)
        result = extract_json_object(response)
        score = int(result['score'])
    except Exception as ex:
        logger.warning(
            f'Triage unavailable, failing open (job goes to full rating): {unwrap_exception(ex)}'
        )
        return None
    return {'score': score, 'reason': str(result.get('reason', '')), 'quote': str(result.get('quote') or '')}


def triage_rejects(triage_result: dict | None) -> bool:
    return triage_result is not None and triage_result['score'] <= TRIAGE_THRESHOLD


# A rater's pro or warning: the phrase, and the words of the posting it stands on (Verify Source Reference).
CITED_ITEM_SCHEMA = {
    'type': 'object',
    'properties': {
        'text': {'type': 'string', 'description': 'Short phrase'},
        'quote': {'type': 'string', 'description': 'Words of the job posting that show it, copied as written'},
    },
    'required': ['text', 'quote'],
}

# No company or title (2026-10-29): code reads both off the page header and nothing read the
# rater's copies back, so asking for them only invited a restatement of data code already has.
RATING_OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {
        'rating': {'type': 'integer', 'description': 'Job fit rating, 1-5'},
        'reasoning': {'type': 'string', 'description': '2-3 sentences on the fit'},
        'summary': {'type': 'string', 'description': 'Short label for the job, used in the saved filename'},
        'pros': {
            'type': 'array', 'items': CITED_ITEM_SCHEMA,
            'description': '2-4 short bullet phrases naming concrete strengths of the role, each citing the posting',
        },
        'warnings': {
            'type': 'array', 'items': CITED_ITEM_SCHEMA,
            'description': '0-4 short bullet phrases naming anything conflicting with the requirements, each citing the posting',
        },
    },
    'required': ['rating', 'reasoning', 'summary', 'pros', 'warnings'],
}



def reasoning_first(parameters: dict) -> dict:
    '''The same schema with `reasoning` as its first property (a model fills them in order).'''
    order = ['reasoning', *(k for k in parameters['properties'] if k != 'reasoning')]
    return {**parameters, 'properties': {k: parameters['properties'][k] for k in order},
            'required': [k for k in order if k in parameters['required']]}


# The rater's function (rate_with_openrouter): the same arguments, with the rating's range checked and
# `reasoning` ahead of `rating`. With `rating` first, DeepSeek rated 15 of 120 asks a point higher than
# the run and 1 lower, crossing RATING_NOTIFICATION_THRESHOLD twice; reasoning first, it moved like the
# text form asked again (+0.05 on average, no crossing; 2026-11-12, scripts/replay_forced_tool_ab.py).
RATING_TOOL_NAME = 'submit_rating'
RATING_TOOL_DESCRIPTION = "Submit the job posting's fit rating, with the posting's own words behind each pro and warning."
RATING_TOOL_PARAMETERS_RATING_FIRST = {**RATING_OUTPUT_SCHEMA, 'properties': {
    **RATING_OUTPUT_SCHEMA['properties'],
    'rating': {**RATING_OUTPUT_SCHEMA['properties']['rating'], 'minimum': RATING_MIN, 'maximum': RATING_MAX}}}
RATING_TOOL_PARAMETERS = reasoning_first(RATING_TOOL_PARAMETERS_RATING_FIRST)
RATING_TOOL_INSTRUCTIONS = (
    f'Answer by calling {RATING_TOOL_NAME}. Each quote is copied from the job posting text above, as written. '
    'Code looks it up there and drops any pro or warning whose quote it cannot find.'
)

# The rater's reply as JSON in text: MODEL_NAME_RATING_TEXT_REPLY on OpenRouter, and rate_with_ollama (a
# sidecar model has no function calls).
RATING_JSON_INSTRUCTIONS = (
    'Respond with ONLY a JSON object: '
    '{"rating": <1-5>, '
    '"reasoning": "<2-3 sentences on the fit>", "summary": "<short snake_case-friendly label for the job>", '
    '"pros": [{"text": "<short phrase naming a concrete strength>", "quote": "<words of the posting that show it>"}, ...], '
    '"warnings": [{"text": "<short phrase naming anything conflicting with the requirements>", '
    '"quote": "<words of the posting that show it>"}, ...]}. '
    'Each quote is copied from the job posting text above, as written. Code looks it up there and '
    'drops any pro or warning whose quote it cannot find.'
)


# Room to finish the answer when a model has already proved it wants more than its own default.
# Only ever used on the retry, never on the first attempt.
_TRUNCATION_RETRY_MAX_TOKENS = 32_000


class MalformedRatingReplyError(ValueError):
    '''A rating reply that arrived whole but holds no usable rating (no JSON object with an integer
    `rating`, or no usable submit_rating call). `cost_usd` is what the call cost all the same.'''

    def __init__(self, message: str, cost_usd: float = 0.0):
        super().__init__(message)
        self.cost_usd = cost_usd


def parse_rating_reply(content: str) -> dict:
    '''The rating dict from a model reply; MalformedRatingReplyError names what was wrong with it.'''
    try:
        result = extract_json_object(content)
        result['rating'] = int(result['rating'])
    except (ValueError, KeyError, TypeError) as ex:
        raise MalformedRatingReplyError(f'{type(ex).__name__}: {ex}') from ex
    return result


async def rate_with_openrouter(system_prompt: str, user_prompt: str, model: str = MODEL_NAME_SINGLE_TURN) -> tuple[dict, float]:
    '''Rate a job via OpenRouter: a forced submit_rating call, or JSON in the reply text for
    MODEL_NAME_RATING_TEXT_REPLY. Returns (rating dict, cost_usd).

    Retries once on truncation because losing this call is costly: the job was written to
    processed_jobs/ back in Stage 1b. A posting the model had scored 5 was lost that way on
    2026-09-03.

    A complete reply that is not a usable rating raises MalformedRatingReplyError and is never
    repaired; `rate_job` then asks MODEL_NAME_RATING_FALLBACKS. On 2026-10-08 a reply holding
    `"rating": 5` left its last array unclosed, which a function call's checked arguments rule out
    (2026-11-12, chat_openrouter_tool).
    '''
    # Called here, not from a helper: the Job Trace names a call by the function that made it
    # (job_trace.caller_name), and the Job Path places `rate_with_openrouter` at the rate stage.
    as_text = model in MODEL_NAME_RATING_TEXT_REPLY
    prompt = f'{user_prompt}\n\n{RATING_JSON_INSTRUCTIONS if as_text else RATING_TOOL_INSTRUCTIONS}'
    tool = {'tool_name': RATING_TOOL_NAME, 'tool_description': RATING_TOOL_DESCRIPTION,
            'parameters': RATING_TOOL_PARAMETERS}
    call = {'system': system_prompt, 'model': model, 'temperature': RATING_TEMPERATURE}
    result = None
    try:
        try:
            if as_text:
                reply = await chat_openrouter(prompt, **call)
            else:
                result, reply = await chat_openrouter_tool(prompt, **tool, **call)
        except TruncatedResponseError as ex:
            logger.warning(f'Rating call truncated, retrying once with max_tokens={_TRUNCATION_RETRY_MAX_TOKENS}: {ex}')
            if as_text:
                reply = await chat_openrouter(prompt, **call, max_tokens=_TRUNCATION_RETRY_MAX_TOKENS)
            else:
                result, reply = await chat_openrouter_tool(prompt, **tool, **call,
                                                           max_tokens=_TRUNCATION_RETRY_MAX_TOKENS)
    except UnusableToolCallError as ex:
        raise MalformedRatingReplyError(str(ex), cost_usd=ex.cost_usd) from ex
    if result is None:
        try:
            result = parse_rating_reply(reply.content)
        except MalformedRatingReplyError as ex:
            raise MalformedRatingReplyError(
                f'{ex} — {reply.describe()}; content: '
                f'{quote_for_error(reply.content, f"malformed rating reply from {reply.model}")!r}',
                cost_usd=reply.cost_usd) from ex
    return result, reply.cost_usd


async def rate_with_ollama(system_prompt: str, user_prompt: str, model: str = OLLAMA_MODEL_NAME_TRIAGE) -> dict:
    '''Rate a job via the local Ollama server. Returns the rating dict (cost is zero).

    Retries once on truncation, as rate_with_openrouter does. The MLX sidecar applies
    mlx_lm.server's own small output default when no max_tokens is sent, and a thinking model
    spends it before answering: all 49 ratings of the 2026-11-03 --rating-model run came back
    empty that way and fell over to the fallback rater.
    '''
    prompt = f'{user_prompt}\n\n{RATING_JSON_INSTRUCTIONS}'
    try:
        response = await generate_local(prompt, system=system_prompt, model=model,
                                        purpose_slug=LLM_LOCAL_PURPOSE_RATING)
    except TruncatedResponseError as ex:
        logger.warning(f'Local rating call truncated, retrying once with max_tokens={_TRUNCATION_RETRY_MAX_TOKENS}: {ex}')
        response = await generate_local(prompt, system=system_prompt, model=model,
                                        max_tokens=_TRUNCATION_RETRY_MAX_TOKENS,
                                        purpose_slug=LLM_LOCAL_PURPOSE_RATING)
    try:
        return parse_rating_reply(response)
    except MalformedRatingReplyError as ex:
        raise MalformedRatingReplyError(
            f'{ex} — model={model}; content: {quote_for_error(response, f"malformed rating reply from {model}")!r}'
        ) from ex


# One small real rating asked of a --rating-model before the run starts. "Installed" was not
# enough on 2026-11-03: the model answered every rating of the run with an empty, cut-off reply.
RATER_PROBE_SYSTEM = "You rate how well a job posting fits a candidate's requirements."
RATER_PROBE_USER = (
    '--- REQUIREMENTS ---\nRemote senior Python backend roles.\n\n'
    '--- JOB POSTING ---\nSenior Python Backend Engineer. Fully remote. Build APIs in Python.\n'
    '--- END JOB POSTING ---'
)


async def probe_local_rater(model: str) -> str | None:
    '''None when `model` returns a usable rating for a tiny posting, otherwise why it did not.'''
    try:
        result = await rate_with_ollama(RATER_PROBE_SYSTEM, RATER_PROBE_USER, model=model)
    except Exception as ex:
        return f'probe rating failed: {unwrap_exception(ex)}'
    logger.info(f'Rater probe for {model}: rating {result["rating"]} — {result.get("reasoning", "")}')
    return None
