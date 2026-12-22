"""What amounts does a compensation phrase state? A strict grammar first, then a cached model.

This answers ONE question, and it is deliberately narrow: **is this string a complete pay range,
one end of one, or not a pay figure at all — and in what currency?** It says nothing about whether
the pay is good, or whether the job is worth surfacing — judging pay against a target stays with
the rater (see the Build Deterministic Warnings requirement), and no policy here rejects or caps
anything.

Why this module exists (2026-09-22)
-----------------------------------
`salary_figure_listed()` asked `re.search(r'\\d', salary)` and called anything with a digit a
listed salary. That is true of `CA$208,580-$273,770 annually`, of `Up to €50k`, of `Minimum
€65,000`, of `€110,000` and of `12-month contract / Outside IR35` alike — 93 of 911 figured
postings in the saved corpus state only one end, and a few state no pay at all. A partial range
was therefore indistinguishable from a complete one, the warning stayed silent, and the only
salary text reaching the user was whatever the rater chose to paraphrase: for job 4470298356 it
rounded the top from 273,770 up to 274K in one bullet and led with the floor alone in another.
**A presence check is not a completeness check.**

Strict, then the model (2026-12-04)
-----------------------------------
The rules used to search ANYWHERE in the string and keep the first range, so a string stating two
ranges in two currencies (`US: $190,000 to $280,500 USD; Canada: 220,000 to 260,000 CAD`) was read
as its first range and nothing said so. Code now answers only a string that ALL of fits one of a
few common shapes (`STRICT_SALARY_SHAPES`): a range, a single figure, a floor or a ceiling, each
with an optional currency, period and `base`/`gross` label. Anything else — a bonus, a second
range, a region, a parenthetical — goes to the model once and is cached. The model lists every
range it finds; code, never the model, turns several into one reading (the widest span).

A string that names no currency, or only a bare `$` or `kr`, takes the currency of the posting's
location (the user's rule, 2026-12-04): a bare `$` on a Canadian posting is CAD. A `$` where the
location does not use a dollar goes to the model with the location; `currency_source` says which
way the currency was found, and the notification says so when it was not stated.

Why an LLM call sits behind a rule decided in code
--------------------------------------------------
The same three-count argument `location.py` makes, and for the same reason:

1. The model answers a question about a **string** — "what amounts does this phrase state?" — never
   about the job or the fit. It is reusable, checkable by a human, and identical everywhere that
   phrase appears.
2. **The cache is what makes it deterministic.** Two postings whose salary reads `Up to $200/hr
   equivalent` cannot be answered differently, within a run or across runs.
3. The **policy stays in code**: which kinds warn, and with what wording, is a table in
   `agent.build_deterministic_warnings`, not a judgement the model is asked to make; so is the
   span across several ranges.

Failure fails **toward saying less**: both models down yields `unclassified`, which warns that the
string could not be read and gates nothing. It never yields `range`, because the one thing this
module must never do is quietly upgrade a partial range to a complete one.
"""

import hashlib
import logging
import re
from datetime import date
from typing import Any

from utils_tools_n_agents_common.mcp_client import unwrap_exception
from utils_tools_n_agents_common.models import route_for

import agentic_job_search.config as config
import agentic_job_search.preferences as preferences
from agentic_job_search import cache_io, evidence, fx
from agentic_job_search.config import (
    LLM_LOCAL_PURPOSE_SALARY,
    MODEL_NAME_SALARY_LOCAL_FALLBACK,
    SALARY_CONTEXT_MAX_CHARS,
    SALARY_MILLION_MULTIPLIER,
    SALARY_THOUSAND_MULTIPLIER,
    THOUSANDS_GROUP_DIGITS,
)
from agentic_job_search.model_roles import model_for
from agentic_job_search.preferences import RUN_DIR
from agentic_job_search.text_budget import truncate_reported
from agentic_job_search.triage import chat_openrouter, chat_openrouter_tool

logger = logging.getLogger(__name__)

SALARY_CACHE_PATH = RUN_DIR / 'salary_cache.yaml'

# Bumped when a field is added to the contract below. An entry written under an older schema is a
# MISS and is reclassified: serving it would silently disable whatever the new field feeds, which
# is the same shape of bug as a mechanism reporting success while doing nothing (location.py:342).
# 2 (2026-10-19): the model cites the words stating the pay (`quote`); a version-1 answer carries
# no citation, so it is reclassified rather than served unverified.
# 3 (2026-12-04): the model lists every range (`ranges`), and a string naming no currency is asked
# with the posting's location; a version-2 answer kept only the first range.
CACHE_SCHEMA_VERSION = 3

# The vocabulary of answers. `unclassified` is not a failure mode to be minimised — it is the
# honest answer for a string no rule could read, and it is what a failed model call leaves.
SALARY_KIND_ABSENT = 'absent'
SALARY_KINDS = (SALARY_KIND_ABSENT, 'floor_only', 'ceiling_only', 'single', 'range', 'unclassified')
SALARY_PERIODS = ('year', 'month', 'week', 'day', 'hour')

# How a reading's currency was found: named in the text; taken from the posting's location (the
# text named none, or a bare '$'/'kr' the location's currency is written with); or read by the
# model from the text and the location when neither rule could decide; or `converted`: ranges in
# several currencies were put into `compensation.convert_to` by `widest_span`, so the reading's
# currency is one no range is in (each range keeps its own; 2026-12-16, job 4499335765's USD and EUR
# ranges were shown as CAD `stated`).
CURRENCY_SOURCE_STATED = 'stated'
CURRENCY_SOURCE_LOCATION = 'location'
CURRENCY_SOURCE_LLM = 'llm'
CURRENCY_SOURCE_CONVERTED = 'converted'

# Currency symbols and codes, longest-first so 'CA$' wins over '$' and 'CAD' over 'CA'. A BARE '$'
# is deliberately absent: it is genuinely ambiguous (USD, CAD, AUD, SGD...), so the text alone
# never decides it — the location does (`currency_for_location`). A bare 'kr' is absent for the
# same reason (SEK, NOK, DKK and ISK all write it); it still marks an amount as money.
_CURRENCY_BY_TOKEN = {
    'CAN$': 'CAD', 'CA$': 'CAD', 'C$': 'CAD', 'CAD': 'CAD', 'US$': 'USD', 'USD': 'USD', 'A$': 'AUD', 'AUD': 'AUD',
    '€': 'EUR', 'EUR': 'EUR', '£': 'GBP', 'GBP': 'GBP', 'zł': 'PLN', 'PLN': 'PLN', 'CHF': 'CHF',
    'SEK': 'SEK', 'NOK': 'NOK', 'DKK': 'DKK', 'CZK': 'CZK', 'HUF': 'HUF', 'RON': 'RON',
    'INR': 'INR', '₹': 'INR', '¥': 'JPY', 'JPY': 'JPY', 'SGD': 'SGD', 'BRL': 'BRL', 'MXN': 'MXN',
}
_CURRENCY_BY_FOLDED_TOKEN = {token.casefold(): code for token, code in _CURRENCY_BY_TOKEN.items()}

# The currency of each country the location classifier names (its proper-case spelling, both
# spellings where it uses two). A country missing here leaves a bare figure's currency unresolved,
# with a WARNING naming the country, never a guess.
CURRENCY_BY_COUNTRY = {
    'Andorra': 'EUR', 'Argentina': 'ARS', 'Australia': 'AUD', 'Austria': 'EUR', 'Belgium': 'EUR',
    'Brazil': 'BRL', 'Bulgaria': 'BGN', 'Burkina Faso': 'XOF', 'Canada': 'CAD', 'Chile': 'CLP',
    'Colombia': 'COP', 'Croatia': 'EUR', 'Cyprus': 'EUR', 'Czech Republic': 'CZK', 'Czechia': 'CZK',
    'Denmark': 'DKK', 'Estonia': 'EUR', 'Finland': 'EUR', 'France': 'EUR', 'Georgia': 'GEL',
    'Germany': 'EUR', 'Ghana': 'GHS', 'Greece': 'EUR', 'Hong Kong': 'HKD', 'Hungary': 'HUF',
    'Iceland': 'ISK', 'India': 'INR', 'Ireland': 'EUR', 'Israel': 'ILS', 'Italy': 'EUR',
    'Ivory Coast': 'XOF', 'Japan': 'JPY', 'Kenya': 'KES', 'Latvia': 'EUR', 'Lithuania': 'EUR',
    'Luxembourg': 'EUR', 'Malaysia': 'MYR', 'Malta': 'EUR', 'Mexico': 'MXN', 'Moldova': 'MDL',
    'Montenegro': 'EUR', 'Netherlands': 'EUR', 'New Zealand': 'NZD', 'North Macedonia': 'MKD',
    'Norway': 'NOK', 'Poland': 'PLN', 'Portugal': 'EUR', 'Puerto Rico': 'USD', 'Romania': 'RON',
    'Saudi Arabia': 'SAR', 'Senegal': 'XOF', 'Serbia': 'RSD', 'Singapore': 'SGD', 'Slovakia': 'EUR',
    'Slovenia': 'EUR', 'South Africa': 'ZAR', 'Spain': 'EUR', 'Sweden': 'SEK', 'Switzerland': 'CHF',
    'Ukraine': 'UAH', 'United Arab Emirates': 'AED', 'United Kingdom': 'GBP', 'United States': 'USD',
    'Uruguay': 'UYU',
}
# Currencies written with a bare '$' and with a bare 'kr'. A bare symbol takes the location's
# currency only when the location's currency is one of these.
DOLLAR_SIGN_CURRENCIES = frozenset({
    'USD', 'CAD', 'AUD', 'NZD', 'SGD', 'HKD', 'MXN', 'ARS', 'CLP', 'COP', 'UYU',
})
KRONA_SIGN_CURRENCIES = frozenset({'SEK', 'NOK', 'DKK', 'ISK'})
# A location naming no country but one of these areas takes its currency (`European Union` is how
# LinkedIn writes the EU-wide search region).
_CURRENCY_BY_AREA_RE = ((re.compile(r'\beurope(?:an\s+union)?\b|\bEU\b|\beurozone\b', re.IGNORECASE), 'EUR'),)

# Every ISO code a reading can carry. The closed vocabulary a model's answer is checked against.
SALARY_CURRENCIES = frozenset(_CURRENCY_BY_TOKEN.values()) | frozenset(CURRENCY_BY_COUNTRY.values())


def _currency_token_pattern(token: str) -> str:
    """One token's regex. A letter at either edge must not continue into a word.

    Unanchored, the codes matched INSIDE words: 'Toronto: $120,000' read as RON and 'Europe:
    80,000 GBP' as EUR. That only made the target comparison abstain until a reading's currency
    began to drive a conversion shown to the user (2026-10-08). A digit may still touch the token
    ('CAD154,700'), and a symbol edge ('CA$', '€') needs no guard.
    """
    lead = r'(?<![^\W\d_])' if token[0].isalpha() else ''
    trail = r'(?![^\W\d_])' if token[-1].isalpha() else ''
    return f'{lead}{re.escape(token)}{trail}'


_CURRENCY_RE = re.compile(
    '|'.join(_currency_token_pattern(token) for token in sorted(_CURRENCY_BY_TOKEN, key=len, reverse=True)),
    re.IGNORECASE,
)
_BARE_DOLLAR_RE = re.compile(r'(?<![A-Za-z])\$')
_BARE_KRONA_RE = re.compile(_currency_token_pattern('kr'), re.IGNORECASE)

# Period words, mapped onto the controlled vocabulary above.
_PERIOD_PATTERNS = (
    ('year', re.compile(r'/\s*y(?:ea)?r\b|\bper\s+(?:year|annum)\b|\ba\s+year\b|\bannual(?:ly|ised|ized)?\b'
                        r'|\bp\.?a\.?(?!\w)|\byearly\b', re.IGNORECASE)),
    ('month', re.compile(r'/\s*mo(?:nth)?\b|\bper\s+month\b|\ba\s+month\b|\bmonthly\b|\bgross/month\b', re.IGNORECASE)),
    # Not 'hrs/week': '$100/hour, ~15 hrs/week' states hours worked, not weekly pay.
    ('week', re.compile(r'(?<!hr)(?<!hrs)(?<!hour)(?<!hours)(?<!hr\s)(?<!hrs\s)(?<!hour\s)(?<!hours\s)'
                        r'/\s*w(?:ee)?k\b|\bper\s+week\b|\bweekly\b', re.IGNORECASE)),
    ('day', re.compile(r'/\s*day\b|\bper\s+day\b|\bdaily\s+rate\b|\bday\s+rate\b|\bdiem\b|\bdaily\b',
                       re.IGNORECASE)),
    ('hour', re.compile(r'/\s*h(?:r|our)?\b|\bper\s+hour\b|\ban\s+hour\b|\bhourly\b', re.IGNORECASE)),
)

# An amount: digits with optional grouping separators, an optional decimal tail, an optional
# k/m suffix. Deliberately NOT anchored to a currency — plenty of postings write '60-75K'.
_AMOUNT_RE = re.compile(r'\d[\d.,   ]*\d|\d')
_AMOUNT_WITH_SUFFIX_RE = re.compile(
    r'(?P<digits>\d[\d.,   ]*\d|\d)\s*(?P<suffix>[kKmM])?(?![\w])'
)
_THOUSANDS_SEPARATOR_RE = re.compile(rf'[.,   ](?=\d{{{THOUSANDS_GROUP_DIGITS}}}(?!\d))')

# The extractor writes these instead of leaving the field empty. Keeping this list is what
# preserves the 2026-09-15 lesson — 'Competitive salary' is an absence, not a figure.
_NO_FIGURE_VOCABULARY_RE = re.compile(
    r'\bnot\s+(?:specified|stated|disclosed|listed|provided|given|mentioned)\b'
    r'|\bno\s+(?:salary|compensation|pay)\b'
    r'|\bcompetitive\b|\bnegotiable\b|\bundisclosed\b|\bD\.?O\.?E\.?\b'
    r'|\bdepend\w*\s+on\s+experience\b|\bmarket\s+rate\b|\bTBD\b|\bN/?A\b',
    re.IGNORECASE,
)

# Two amounts joined by a range token, found ANYWHERE: used only to COUNT the ranges a string
# states (`count_ranges`, `amounts_as_stated`), never to read one. The gap between them may carry
# a currency and spacing ('$190K/yr - $300K/yr', 'zł392,000 – zł588,000') but not another sentence.
_RANGE_SEPARATOR = r'(?:-{1,2}|‐|‑|‒|–|—|―|~|\bto\b|\bup\s+to\b|\.{2,})'
_RANGE_GAP_MAX_CHARS = 14
_RANGE_RE = re.compile(
    r'(?P<low>\d[\d.,   ]*\d|\d)\s*(?P<low_suffix>[kKmM])?(?![A-Za-z])'
    rf'(?P<low_tail>[^\d\n]{{0,{_RANGE_GAP_MAX_CHARS}}}?)'
    + _RANGE_SEPARATOR +
    rf'(?P<gap>[^\d\n]{{0,{_RANGE_GAP_MAX_CHARS}}}?)'
    r'(?P<high>\d[\d.,   ]*\d|\d)\s*(?P<high_suffix>[kKmM])?(?![A-Za-z])',
    re.IGNORECASE,
)

# --- The strict grammar ---------------------------------------------------------------------
# Each shape must match the WHOLE string (after whitespace is collapsed). Nothing is skipped: a
# word the grammar does not know sends the string to the model.
_STRICT_CURRENCY = '(?:' + '|'.join(
    _currency_token_pattern(token) for token in sorted({*_CURRENCY_BY_TOKEN, '$', 'kr'}, key=len, reverse=True)
) + ')'
# '208,580', '53,000.00', '45.000', '5.014,30', '5200', '46.50', '1.2' — grouped in threes or not
# grouped at all, with at most two decimals.
_STRICT_AMOUNT = r'(?:\d{1,3}(?:[,.   ]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)'
_STRICT_PERIOD = (
    r'(?:/\s*(?:yr|year|annum|hr|hour|h|mo|month|wk|week|day)\b'
    r'|(?:per|a|an)\s+(?:year|annum|month|week|day|hour)\b'
    r'|annually\b|annual\b|yearly\b|monthly\b|weekly\b|daily\b|hourly\b|p\.\s?a\.|p\.a\b|pa\b)'
)
_STRICT_LABEL = r'(?:(?:annual(?:ized|ised)?\s+)?base(?:\s+(?:salary|pay))?\b|gross\b|\(base\)|\(gross\))'
# Up to three trailing items, in any order: '/yr', 'CAD', '(USD)', 'base salary', 'gross/month'.
_STRICT_TAIL = rf'(?:\s*,?\s*(?:{_STRICT_PERIOD}|{_STRICT_LABEL}|{_STRICT_CURRENCY}|\({_STRICT_CURRENCY}\))){{0,3}}'
_STRICT_SEPARATOR = r'\s*(?:-{1,2}|‐|‑|‒|–|—|―|~|to\b)\s*'


def _strict_money(name: str) -> str:
    return rf'(?:{_STRICT_CURRENCY}\s?)?(?P<{name}>{_STRICT_AMOUNT})\s?(?P<{name}_suffix>[kKmM](?![A-Za-z]))?'


_STRICT_FLOOR_WORDS = r'(?:from|starting\s+(?:at|from)|min(?:imum)?\.?|at\s+least)'
_STRICT_CEILING_WORDS = r'(?:up\s+to|max(?:imum)?\.?|under|no\s+more\s+than)'
# (kind, pattern). Read in this order; the first whole-string match decides.
STRICT_SALARY_SHAPES = (
    ('range', re.compile(rf'{_strict_money("low")}{_STRICT_TAIL}{_STRICT_SEPARATOR}{_strict_money("high")}{_STRICT_TAIL}',
                         re.IGNORECASE)),
    ('floor_only', re.compile(rf'{_STRICT_FLOOR_WORDS}\s*:?\s*{_strict_money("low")}{_STRICT_TAIL}', re.IGNORECASE)),
    ('floor_only', re.compile(rf'{_strict_money("low")}\s*\+{_STRICT_TAIL}', re.IGNORECASE)),
    ('ceiling_only', re.compile(rf'{_STRICT_CEILING_WORDS}\s*:?\s*{_strict_money("high")}{_STRICT_TAIL}',
                                re.IGNORECASE)),
    ('single', re.compile(rf'{_strict_money("low")}{_STRICT_TAIL}', re.IGNORECASE)),
)
_STRICT_MONEY_MARKER_RE = re.compile(rf'{_STRICT_CURRENCY}|\d\s?[kKmM](?![A-Za-z])', re.IGNORECASE)

# Sentences of the description worth showing the classifier when the salary field itself has no
# figure. Selected in code, never by the model, and scanned over the whole description.
_COMPENSATION_SENTENCE_RE = re.compile(
    r'[€£$₹¥]|\bzł\b'
    r'|\b(?:CAD|USD|EUR|GBP|PLN|CHF|SEK|NOK|DKK|CZK|HUF|RON|INR|JPY|SGD|BRL|MXN)\b'
    r'|\bsalary\b|\bcompensation\b|\bbase\s+pay\b|\bremuneration\b|\bpay\s+range\b',
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|\n+')
# A currency written against a bare zero is a price tag, not pay: LinkedIn's Premium upsell reads
# 'Activate Premium for CA$0 1-month free trial', which kept a page section marked for removal
# 11 times across 2026-09-24..28.
_ZERO_PRICE_RE = re.compile(rf'(?:{_CURRENCY_RE.pattern}|\$)\s?0(?![\d.,]*\d)', re.IGNORECASE)

_PROMPT = '''You are a compensation-string parser. Read ONLY the text below and report what
amounts it states. Do not estimate, do not infer a market rate, do not judge whether the pay is
good.

Salary field: "{text}"
{context}{location}
Return ONLY a JSON object, no prose and no code fence:
{{"kind": "<absent|floor_only|ceiling_only|single|range|unclassified>",
  "ranges": [
    {{"minimum": <number or null>,
      "maximum": <number or null>,
      "currency": "<ISO code such as CAD, EUR, GBP, PLN, or empty>",
      "period": "<year|month|week|day|hour, or empty>",
      "applies_to": "<the region, location or tier this range is for, as written, or empty>",
      "quote": "<the words of the text above that state these amounts, copied as written>"}}
  ]}}

Rules:
- `range` ONLY when the text states BOTH a lower and an upper amount. Set both numbers.
- `floor_only` when it states a lower amount only ("from €70,000", "minimum 65000", "$30+/hour").
- `ceiling_only` when it states an upper amount only ("up to €50k", "no more than $200/hr").
- `single` when it states exactly one amount with no direction ("€110,000", "$100/hr"); set
  `minimum` and `maximum` both to it.
- `absent` when the text says there is no figure ("competitive", "not specified", "negotiable").
- `unclassified` when the text states no compensation at all, or you cannot tell. Use it freely:
  a wrong `range` is far worse than an honest `unclassified`.
- `ranges` has one entry per pay range the text states. When it states several (one per country,
  region or level), list each one with its own currency and `applies_to`. Leave `ranges` empty
  for `absent` and `unclassified`.
- Numbers are plain, with no separators and no currency: 208580, not "CA$208,580".
- Write amounts at full magnitude: "75K" is 75000, "€1.2M" is 1200000.
- `currency`: the currency the text names. When the text names none, or only a bare "$" or "kr",
  give the currency that symbol or figure stands for at the posting location, or empty when you
  cannot tell.
- `period` is the pay period the amounts are quoted per, empty when the text does not say.
- When the text separates base pay from a bonus, commission or OTE (on-target earnings), report
  only the base amount(s); never the bonus or the OTE.
- `quote` is copied from the text above, unchanged. Code checks the amounts against it and
  discards an answer whose quote it cannot find in the text, so give no amount you cannot quote.
'''

_TOOL_NAME = 'submit_salary'
_TOOL_DESCRIPTION = 'Submit the amounts the compensation text states.'
_TOOL_PARAMETERS = {
    'type': 'object', 'required': ['kind', 'ranges'],
    'properties': {
        'kind': {'type': 'string'},
        # Vocabulary, bounds and the range/single rules are _coerce's, with messages naming the entry.
        'ranges': {'type': ['array', 'null'], 'items': {
            'type': 'object',
            'properties': {'minimum': {'type': ['number', 'null']}, 'maximum': {'type': ['number', 'null']},
                           'currency': {'type': ['string', 'null']}, 'period': {'type': ['string', 'null']},
                           'applies_to': {'type': ['string', 'null']}, 'quote': {'type': ['string', 'null']}}}},
    },
}

_cache: dict[str, Any] | None = None


def _load_cache() -> dict[str, Any]:
    '''Read the on-disk cache. A missing or corrupt file is rebuilt, never fatal.'''
    global _cache
    if _cache is None:
        _cache = cache_io.load(SALARY_CACHE_PATH, 'salary cache')
    return _cache


def _write_cache() -> None:
    '''Persist the cache. A cache that cannot be written costs money, not correctness.'''
    cache_io.save(SALARY_CACHE_PATH, _load_cache(), 'salary cache')


def cache_key(text: str, context: str = '') -> str:
    '''Normalized cache key. Whitespace and case are not compensation.

    With a context excerpt (compensation lines, the posting location) the key is a hash of both,
    since the same string can sit beside different descriptions or in different countries — the
    `reference_summary_cache.yaml` shape.
    '''
    normalized = ' '.join(str(text or '').split()).lower()
    if not context:
        return normalized
    digest = hashlib.md5(f'{normalized}\n{context}'.encode()).hexdigest()
    return f'{normalized}#{digest}'


def _range_entry(minimum: float | None, maximum: float | None, currency: str, period: str,
                 applies_to: str = '', quote: str = '') -> dict[str, Any]:
    return {'minimum': minimum, 'maximum': maximum, 'currency': currency, 'period': period,
            'applies_to': applies_to, 'quote': quote}


def _facts(kind: str, text: str, source: str, minimum: float | None = None,
           maximum: float | None = None, currency: str = '', period: str = '',
           currency_source: str = '', ranges: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """One salary reading. The only place the contract's shape is written down.

    `minimum`/`maximum`/`currency`/`period` are the ONE reading every consumer compares and
    converts; `ranges` is every range the string states, each as written. With several, the
    reading is their widest span (`widest_span`).
    """
    return {
        'kind': kind if kind in SALARY_KINDS else 'unclassified',
        'minimum': minimum, 'maximum': maximum,
        'currency': currency, 'period': period,
        'currency_source': currency_source if currency else '',
        'ranges': list(ranges or []),
        # The string as written. A value keeps its case — it is shown to the user verbatim.
        'text': str(text or '').strip(),
        'source': source,
    }


def parse_amount(raw: str, suffix: str = '') -> float | None:
    """'208,580' -> 208580.0, '75' + 'K' -> 75000.0, '46.50' -> 46.5.

    Raises nothing: an unparseable amount returns None and the caller decides, which is what keeps
    a malformed figure from being reported as a bound.
    """
    digits = _THOUSANDS_SEPARATOR_RE.sub('', str(raw or '').strip())
    digits = digits.replace(' ', '').replace(' ', '').replace(' ', '').replace(',', '.')
    try:
        value = float(digits)
    except ValueError:
        return None
    if suffix and suffix.lower() == 'k':
        value *= SALARY_THOUSAND_MULTIPLIER
    elif suffix and suffix.lower() == 'm':
        value *= SALARY_MILLION_MULTIPLIER
    return value


def currencies_named(text: str) -> tuple[str, ...]:
    """Every distinct currency the text names, as ISO codes in order of first appearance.

    More than one means the amounts are not all in one currency ('£60,000 or €70,000'), so a caller
    converting the bounds cannot assume the first currency belongs to them.
    """
    codes = (_CURRENCY_BY_FOLDED_TOKEN[m.group(0).casefold()] for m in _CURRENCY_RE.finditer(str(text or '')))
    return tuple(dict.fromkeys(codes))


def detect_currency(text: str) -> str:
    """The currency the text names, or '' when it names none or only a bare '$' or 'kr'."""
    named = currencies_named(text)
    return named[0] if named else ''


def bare_currency_sign(text: str) -> str:
    """'$' or 'kr' when the text marks its amounts with that sign and names no currency; else ''."""
    if currencies_named(text):
        return ''
    if _BARE_DOLLAR_RE.search(str(text or '')):
        return '$'
    if _BARE_KRONA_RE.search(str(text or '')):
        return 'kr'
    return ''


def detect_period(text: str) -> str:
    """The period stated first: '$100/hour, up to $2,000/week' is an hourly rate."""
    found = [(match.start(), period) for period, pattern in _PERIOD_PATTERNS if (match := pattern.search(str(text or '')))]
    return min(found)[1] if found else ''


def currency_for_location(countries: list[str] | tuple[str, ...], location_text: str) -> tuple[str, str]:
    """(ISO currency, what decided it) for a posting's location; ('', why not) when none can be.

    The FIRST country is the anchor, as for residency pinning: 'Canada (Remote within the US and
    Canada)' is a Canadian posting. With no country, an area such as 'European Union' may decide.
    """
    if countries:
        anchor = str(countries[0])
        if currency := CURRENCY_BY_COUNTRY.get(anchor):
            return currency, anchor
        return '', f'no currency is listed for {anchor!r} in CURRENCY_BY_COUNTRY'
    for pattern, currency in _CURRENCY_BY_AREA_RE:
        if match := pattern.search(str(location_text or '')):
            return currency, match.group(0)
    return '', f'the location {location_text!r} names no country or currency area'


def _location_currency_fits(sign: str, currency: str) -> bool:
    """Whether a figure marked with `sign` ('', '$' or 'kr') can be in the location's `currency`."""
    if sign == '$':
        return currency in DOLLAR_SIGN_CURRENCIES
    if sign == 'kr':
        return currency in KRONA_SIGN_CURRENCIES
    return True


def classify_salary(text: str) -> dict[str, Any]:
    '''Read a compensation string with the strict grammar alone: sync, free, never truncated.

    `unclassified` here means "no rule read the WHOLE string", which `resolve_salary` hands to the
    model; a rule never reads part of one. The currency is the one the string names; a string that
    names none (or a bare '$'/'kr') is read with currency '' and resolved by `resolve_salary` from
    the posting's location.
    '''
    raw = str(text or '')
    stripped = ' '.join(raw.split()).rstrip('.;, ')
    if not stripped:
        return _facts('absent', raw, 'deterministic')

    if not _AMOUNT_RE.search(stripped):
        # No digit at all. 'Competitive salary' is an absence; 'six figures' is a string no rule
        # here can read, and saying so is more useful than calling it an absence.
        kind = 'absent' if _NO_FIGURE_VOCABULARY_RE.search(stripped) else 'unclassified'
        return _facts(kind, raw, 'deterministic')

    named = currencies_named(stripped)
    if len(named) > 1:
        return _facts('unclassified', raw, 'deterministic')
    currency = named[0] if named else ''
    period = detect_period(stripped)
    if not (currency or period or _STRICT_MONEY_MARKER_RE.search(stripped)):
        # '12-24' says nothing about money: a currency, a k/m magnitude or a period must.
        return _facts('unclassified', raw, 'deterministic')

    for kind, pattern in STRICT_SALARY_SHAPES:
        match = pattern.fullmatch(stripped)
        if not match:
            continue
        groups = match.groupdict()
        high_suffix = groups.get('high_suffix') or ''
        # A bare 'K' on the high end of '60-75K' applies to both: nobody writes 60 to 75,000.
        low_suffix = groups.get('low_suffix') or ('' if groups.get('high') is None else high_suffix)
        low = parse_amount(groups['low'], low_suffix) if groups.get('low') else None
        high = parse_amount(groups['high'], high_suffix) if groups.get('high') else None
        if kind == 'single':
            high = low
        if (low is None and high is None) or (low is not None and high is not None and low > high):
            return _facts('unclassified', raw, 'deterministic')
        entry = _range_entry(low, high, currency, period, quote=raw.strip())
        return _facts(kind, raw, 'deterministic', minimum=low, maximum=high, currency=currency,
                      period=period, currency_source=CURRENCY_SOURCE_STATED, ranges=[entry])
    return _facts('unclassified', raw, 'deterministic')


def count_ranges(text: str) -> int:
    '''How many low–high ranges the string states (found anywhere, for counting only).'''
    return sum(1 for _ in _RANGE_RE.finditer(str(text or '')))


def bounds_cover_the_text(facts: dict[str, Any]) -> bool:
    """Whether the reading's bounds speak for the whole salary string.

    True for any reading that lists its ranges — a strict read is one range by construction, and a
    model reading lists every range and its bounds are their span. A reading without `ranges` (an
    older one) covers the string only when the string states one range in at most one currency.
    """
    if facts.get('ranges'):
        return True
    text = facts.get('text') or ''
    return count_ranges(text) <= 1 and len(currencies_named(text)) <= 1


def widest_span(ranges: list[dict[str, Any]], text: str) -> dict[str, Any]:
    """The one reading several ranges make: the lowest minimum to the highest maximum (the user's
    rule, 2026-12-04), decided in code, never by the model.

    Ranges are combined within the first range's period only; one quoted per another period is left
    out with a WARNING. Ranges in different currencies are converted into `compensation.convert_to`
    at the day's rate first; with no conversion preference or no rate, the FIRST range is kept and
    a WARNING says why — fewer figures, never a sum of unlike ones.
    """
    first = ranges[0]
    period = first['period']
    kept = [r for r in ranges if r['period'] in ('', period)]
    if dropped := [r for r in ranges if r not in kept]:
        logger.warning(f'Salary {text!r}: {len(dropped)} range(s) quoted per another period than {period!r} '
                       f'left out of the span: {dropped}')
    currencies = {r['currency'] for r in kept}
    if len(currencies) == 1:
        minimums = [r['minimum'] for r in kept if r['minimum'] is not None]
        maximums = [r['maximum'] for r in kept if r['maximum'] is not None]
        return {'minimum': min(minimums) if minimums else None, 'maximum': max(maximums) if maximums else None,
                'currency': first['currency'], 'period': period}
    conversion = preferences.salary_conversion()
    if conversion is None or '' in currencies:
        logger.warning(f'Salary {text!r}: ranges in {sorted(currencies)} cannot be put on one scale '
                       f"({'no compensation.convert_to preference' if conversion is None else 'a currency is unresolved'}); "
                       f'the first range stands for the reading')
        return {k: first[k] for k in ('minimum', 'maximum', 'currency', 'period')}
    convert_to = conversion[0]
    converted = []
    for entry in kept:
        bounds = {}
        for key in ('minimum', 'maximum'):
            amount = entry[key]
            value = amount if amount is None else fx.amount_for_comparison(amount, entry['currency'], convert_to)
            if amount is not None and value is None:
                logger.warning(f'Salary {text!r}: no {entry["currency"]}->{convert_to} rate for {amount}; '
                               f'the first range stands for the reading')
                return {k: first[k] for k in ('minimum', 'maximum', 'currency', 'period')}
            bounds[key] = value
        converted.append(bounds)
    minimums = [b['minimum'] for b in converted if b['minimum'] is not None]
    maximums = [b['maximum'] for b in converted if b['maximum'] is not None]
    return {'minimum': fx.round_significant(min(minimums)) if minimums else None,
            'maximum': fx.round_significant(max(maximums)) if maximums else None,
            'currency': convert_to, 'period': period}


def compensation_context(description: str) -> str:
    '''Sentences of the description that mention money, for the classifier to read.

    Selected in code, so the model is handed evidence rather than asked to go looking. Only used
    when the salary field itself carries no figure — the case where the extractor may simply have
    missed a pay line that is sitting in the body.
    '''
    sentences = [
        ' '.join(s.split()) for s in _SENTENCE_SPLIT_RE.split(str(description or ''))
        if _COMPENSATION_SENTENCE_RE.search(s)
    ]
    if not sentences:
        return ''
    return truncate_reported(
        ' '.join(sentences), SALARY_CONTEXT_MAX_CHARS, 'salary context excerpt'
    )


def mentions_pay(text: str) -> bool:
    """True when the text carries pay wording once zero-amount prices ('CA$0') are set aside.

    A deterministic check over the WHOLE text: nothing is truncated or excerpted first.
    """
    return bool(_COMPENSATION_SENTENCE_RE.search(_ZERO_PRICE_RE.sub(' ', str(text or ''))))


def _coerce(raw: dict, text: str) -> dict[str, Any]:
    """Validate the model's JSON into the contract; raise ValueError on anything that does not fit.

    An out-of-vocabulary kind, period or currency, a non-number bound, or a `range` without two
    numbers raises rather than being coerced: the coerced answer used to be cached as if the model
    had given it, and nobody saw the reply. The caller falls back to `unclassified` — a warning
    that the text could not be read, never a silent upgrade — and does not cache it, so the log
    carries the reply and the string is asked again next time.
    """
    kind = str(raw.get('kind') or '').strip().lower()
    if kind not in SALARY_KINDS:
        raise ValueError(f'kind {raw.get("kind")!r} is not one of {sorted(SALARY_KINDS)}')
    raw_ranges = raw.get('ranges')
    if raw_ranges is None:
        raw_ranges = []
    if not isinstance(raw_ranges, list):
        raise ValueError(f'ranges is a {type(raw_ranges).__name__}, not a list')

    def number(entry: dict, key: str) -> float | None:
        value = entry.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{key} {value!r} is not a number')
        return float(value)

    ranges = []
    for index, entry in enumerate(raw_ranges):
        if not isinstance(entry, dict):
            raise ValueError(f'ranges[{index}] is a {type(entry).__name__}, not an object')
        period = str(entry.get('period') or '').strip().lower()
        if period and period not in SALARY_PERIODS:
            raise ValueError(f'ranges[{index}].period {entry.get("period")!r} is not one of {sorted(SALARY_PERIODS)}')
        currency = str(entry.get('currency') or '').strip().upper()
        if currency and currency not in SALARY_CURRENCIES:
            raise ValueError(f'ranges[{index}].currency {entry.get("currency")!r} is not a known currency code')
        minimum, maximum = number(entry, 'minimum'), number(entry, 'maximum')
        if kind == 'single':
            minimum = maximum = minimum if minimum is not None else maximum
        # A `range` the model did not give two numbers for is not a range: this module must never
        # upgrade a partial to a full one.
        if kind == 'range' and (minimum is None or maximum is None):
            raise ValueError(f'kind is range but ranges[{index}] has minimum={minimum} maximum={maximum}')
        if minimum is None and maximum is None:
            raise ValueError(f'ranges[{index}] states no amount')
        ranges.append(_range_entry(minimum, maximum, currency, period,
                                   str(entry.get('applies_to') or '').strip(), str(entry.get('quote') or '')))
    if kind in (SALARY_KIND_ABSENT, 'unclassified'):
        return _facts(kind, text, 'llm')
    if not ranges:
        raise ValueError(f'kind is {kind} but ranges is empty')
    span = widest_span(ranges, text) if len(ranges) > 1 else {k: ranges[0][k] for k in ('minimum', 'maximum', 'currency', 'period')}
    return _facts(kind, text, 'llm', minimum=span['minimum'], maximum=span['maximum'],
                  currency=span['currency'], period=span['period'], ranges=ranges)


def _with_location_currency(facts: dict[str, Any], location_currency: str) -> dict[str, Any]:
    """The reading with every range that names no currency put in the location's currency."""
    ranges = [dict(r, currency=r['currency'] or location_currency) for r in facts['ranges']]
    currency = facts['currency'] or location_currency
    return dict(facts, ranges=ranges, currency=currency, currency_source=CURRENCY_SOURCE_LOCATION)


def range_currencies(facts: dict[str, Any]) -> list[str]:
    """The currencies the reading's ranges are in, first-seen order, without repeats."""
    return list(dict.fromkeys(r['currency'] for r in facts.get('ranges') or [] if r.get('currency')))


def _currency_source_of(facts: dict[str, Any], source_text: str) -> str:
    """'converted' when the span is in a currency no range is in; 'stated' when every range's
    currency is named in what the model read; else 'llm'."""
    if not facts['currency']:
        return ''
    if facts['ranges'] and facts['currency'] not in range_currencies(facts):
        return CURRENCY_SOURCE_CONVERTED
    named = set(currencies_named(source_text))
    return CURRENCY_SOURCE_STATED if all(r['currency'] in named for r in facts['ranges']) else CURRENCY_SOURCE_LLM


def salary_local_fallback_model() -> str:
    '''The local model a failed remote salary call goes to: this run's local --scraper-model, else
    MODEL_NAME_SALARY_LOCAL_FALLBACK, so the fallback is the model Stage 1b left loaded.'''
    override = config.SCRAPER_MODEL_OVERRIDE
    if override and route_for(override) == 'ollama':
        return override
    return MODEL_NAME_SALARY_LOCAL_FALLBACK


async def _ask_model(prompt: str, text: str, stage_stats: dict | None) -> tuple[dict[str, Any], str, str]:
    '''(the reading, who answered, model) from model_for('salary'), else the local fallback (none when the
    run put salary on that local model already).

    Raises when both fail, carrying both errors.
    '''
    local_model = salary_local_fallback_model()
    try:
        if route_for(model_for('salary')) == 'ollama':
            # A local model answers schema-constrained (Ollama `format`), as the fallback below does.
            arguments, reply = await chat_openrouter_tool(
                prompt, _TOOL_NAME, _TOOL_DESCRIPTION,
                _TOOL_PARAMETERS, model=model_for('salary'), local_purpose_slug=LLM_LOCAL_PURPOSE_SALARY)
            result = reply.coerce_arguments(lambda raw: _coerce(raw, text), arguments,
                                            f'salary classification of {text!r}')
        else:
            # JSON in text, measured (TEXT_REPLY_ALLOWED): as a forced call DeepSeek read dollar postings as EUR
            # and dropped bounds, 8 of 58 and 11 of 58 asks off the run's answer against 3 of 58 and 5 of 60
            # in text; with the quote first it copied the prompt into the quote until cut off (replays
            # forced-tool-ab-20261221-202235 and -20261222-024605).
            reply = await chat_openrouter(prompt, model=model_for('salary'))
            if stage_stats is not None:
                stage_stats['cost'] = stage_stats.get('cost', 0.0) + reply.cost_usd
            result = reply.parse(lambda raw: _coerce(raw, text), f'salary classification of {text!r}')
        return result, reply.provider or 'openrouter', reply.model
    except Exception as remote_ex:
        remote_error = unwrap_exception(remote_ex)
        if local_model == model_for('salary'):   # the run put salary on the local model: no other to ask
            raise RuntimeError(f'Salary classification of {text!r} on {local_model} failed: {remote_error}') from remote_ex
        logger.warning(f'Salary classification of {text!r} on {model_for("salary")} failed ({remote_error}); '
                       f'asking the local fallback {local_model}')
    # A local model answers as JSON constrained to the schema (Ollama `format`).
    try:
        arguments, reply = await chat_openrouter_tool(prompt, _TOOL_NAME, _TOOL_DESCRIPTION, _TOOL_PARAMETERS,
                                                      model=local_model, local_purpose_slug=LLM_LOCAL_PURPOSE_SALARY)
        result = reply.coerce_arguments(lambda raw: _coerce(raw, text), arguments,
                                        f'salary classification of {text!r} by the local fallback')
    except Exception as local_ex:
        raise RuntimeError(f'remote {model_for("salary")}: {remote_error}; local {local_model}: '
                           f'{unwrap_exception(local_ex)}') from local_ex
    return result, 'ollama', local_model


async def resolve_salary(extract: dict, stage_stats: dict | None = None,
                         countries: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    '''The reading for one posting: the strict grammar first, the model for what it could not read.

    `countries` are the posting location's countries as `location.classify_location` gives them;
    with `extract['location']` they decide the currency of a figure that names none.

    The model's answer is cached on disk, so a compensation phrase is parsed once ever and — more
    importantly — cannot be answered two different ways. Every failure falls back to the strict
    reading, which for an escalated string is `unclassified`: a warning that the text could not be
    read, and no gate.
    '''
    text = str(extract.get('salary') or '')
    location_text = str(extract.get('location') or '')
    deterministic = classify_salary(text)
    sign = bare_currency_sign(text)
    location_currency, location_basis = currency_for_location(countries, location_text)
    if deterministic['kind'] == SALARY_KIND_ABSENT:
        return deterministic
    if deterministic['kind'] != 'unclassified':
        if deterministic['currency']:
            return deterministic
        if location_currency and _location_currency_fits(sign, location_currency):
            return _with_location_currency(deterministic, location_currency)
        # A '$' where the location does not use a dollar, or no location currency: the model reads
        # the string with the location below.

    # Only when no figure was found is the description worth reading: that is the case where the
    # extractor may have missed a pay line rather than the posting omitting one.
    context = '' if _AMOUNT_RE.search(text) else compensation_context(extract.get('description') or '')
    # The location changes the answer only for a string that names no currency, so only then is it
    # asked about — and part of the cache key.
    location = f'\nPosting location: "{location_text}"\n' if location_text and not currencies_named(text) else ''
    key = cache_key(text, f'{context}{location}'.strip())
    cache = _load_cache()
    cached = cache.get(key)
    if cached and cached.get('schema') == CACHE_SCHEMA_VERSION:
        try:
            result = _coerce(cached, text)
        except ValueError as ex:
            logger.warning(f'Salary cache entry for {text!r} no longer fits the contract ({ex}); asking again')
        else:
            result = dict(result, source='cache')
            return _resolved_currency(result, f'{text}\n{context}', sign, location_currency, location_basis)

    prompt = _PROMPT.format(
        text=text, context=f'\nCompensation lines from the posting body:\n"{context}"\n' if context else '',
        location=location,
    )
    try:
        result, provider, model = await _ask_model(prompt, text, stage_stats)
    except Exception as ex:
        # Fail toward saying less. For a string the grammar read but whose currency it could not
        # resolve, that reading stands with no currency; otherwise `unclassified`, which warns that
        # the string could not be read — never a silent upgrade to a complete range.
        logger.warning(f'Salary classification failed for {text!r}, leaving it '
                       f"{'without a currency' if deterministic['kind'] != 'unclassified' else 'unclassified'}: "
                       f'{unwrap_exception(ex)}')
        return deterministic if deterministic['kind'] != 'unclassified' else _facts('unclassified', text, 'error')

    if not await _cited_bounds_are_stated(result, f'{text}\n{context}', stage_stats):
        # Not cached: a rejected answer is not an answer, and the next posting asks again.
        return _facts('unclassified', text, 'rejected')
    cache[key] = {
        'schema': CACHE_SCHEMA_VERSION, 'kind': result['kind'], 'ranges': result['ranges'],
        'classified_on': date.today().isoformat(), 'model': model, 'provider': provider,
    }
    _write_cache()
    # DEBUG: the job's `Salary:` line already shows the reading and its source (llm).
    logger.debug(
        f'Salary classified: {text!r} -> kind={result["kind"]} minimum={result["minimum"]} '
        f'maximum={result["maximum"]} currency={result["currency"]!r} period={result["period"]!r} '
        f'ranges={len(result["ranges"])} (model={model} provider={provider})'
    )
    return _resolved_currency(result, f'{text}\n{context}', sign, location_currency, location_basis)


def _resolved_currency(result: dict[str, Any], source_text: str, sign: str, location_currency: str,
                       location_basis: str) -> dict[str, Any]:
    """The model's reading with its currency labelled, or filled from the location when it gave none."""
    if result['kind'] in (SALARY_KIND_ABSENT, 'unclassified') or not result['ranges']:
        return result
    if all(r['currency'] for r in result['ranges']):
        return dict(result, currency_source=_currency_source_of(result, source_text))
    if location_currency and _location_currency_fits(sign, location_currency):
        filled = _with_location_currency(result, location_currency)
        if len(filled['ranges']) > 1:
            span = widest_span(filled['ranges'], filled['text'])
            filled = dict(filled, **span)
            if filled['currency'] not in range_currencies(filled):
                filled['currency_source'] = CURRENCY_SOURCE_CONVERTED
        return filled
    logger.warning(f"Salary {result['text']!r}: currency unresolved — the text names none"
                   f"{f' (a bare {sign!r})' if sign else ''} and the location gives none "
                   f"({location_basis or 'no location currency fits the sign'})")
    return result


def salary_facts_of(extract: dict) -> dict[str, Any]:
    """The reading for an extract, classifying on the spot when the pipeline has not resolved one.

    Every consumer goes through here rather than reading `extract['salary']` directly, so a
    formatter or a warning can never re-derive the structure of a salary string its own way.
    """
    facts = extract.get('salary_facts')
    if isinstance(facts, dict) and facts.get('kind') in SALARY_KINDS:
        return facts
    return classify_salary(extract.get('salary') or '')


def salary_digits_are_in_the_source(salary_text: str, raw_text: str) -> bool:
    """True when every digit group of the salary string also appears in the retained page text.

    Provenance, not validation: `submit_job_extract` is generative, so a figure it hands back is
    only as good as the page it came from, and until raw postings were retained there was nothing
    to check one against.

    Amounts are compared as NUMBERS, not as strings: a page writing 'CA$208,580.00/yr' and an
    extract writing 'CA$208,580' state the same number, and a digit-string comparison would call
    that a mismatch and cry wolf on nearly every posting.
    """
    wanted = _amounts(salary_text)
    if not wanted:
        return True
    present = amounts_as_stated(raw_text)
    return all(value in present for value in wanted)


def _amounts(text: str) -> list[float]:
    parsed = (parse_amount(match) for match in _AMOUNT_RE.findall(str(text or '')))
    return [value for value in parsed if value is not None]


def amounts_as_stated(text: str) -> set[float]:
    """Every amount a text states, each both bare and with its k/m magnitude applied.

    A page writing '80-100K euros' and an extract writing '€80,000 - €100,000' state the
    same range; the 2026-10-14 run warned on exactly that twice. A range's shared suffix is
    carried to its low end, so '80-100K' yields 80000 as well as 80.
    """
    text = str(text or '')
    found = set(_amounts(text))
    for match in _AMOUNT_WITH_SUFFIX_RE.finditer(text):
        if (value := parse_amount(match['digits'], match['suffix'] or '')) is not None:
            found.add(value)
    for match in _RANGE_RE.finditer(text):
        suffix = match['low_suffix'] or match['high_suffix'] or ''
        if (value := parse_amount(match['low'], suffix)) is not None:
            found.add(value)
    return found


async def _cited_bounds_are_stated(result: dict[str, Any], source: str, stage_stats: dict | None) -> bool:
    """Verify Source Reference for the classifier: each range's cited words must be in the text it
    read, and every bound it gave must be an amount those words state. One failed range rejects
    the whole answer — a span over unverified ranges would be a figure nobody stated.

    A citation written in words ('eighty thousand euros') has no digits to compare, so it stands
    on being found; one with digits must contain each bound, as numbers.
    """
    claims = []
    for index, entry in enumerate(result['ranges']):
        bounds = [b for b in (entry['minimum'], entry['maximum']) if b is not None]
        if bounds:
            claims.append((evidence.Claim(f'bounds{index}', '-'.join(f'{b:g}' for b in bounds), entry['quote']), bounds))
    if not claims:
        return True
    verdicts = await evidence.verify_claims(
        'salary_classify', repr(result['text']), [claim for claim, _ in claims], source,
        'salary string + compensation lines', stage_stats)
    for claim, bounds in claims:
        verdict = verdicts[claim.field]
        if not verdict.accepted:
            return False
        stated = amounts_as_stated(verdict.evidence)
        if _amounts(verdict.evidence) and not all(b in stated for b in bounds):
            evidence.count_rejection('salary_classify', 'bounds_not_in_quote')
            logger.warning(f'Hallucination rejected (salary_classify, {result["text"]!r}): bounds {bounds} are not '
                           f'amounts of the cited {verdict.evidence!r} (states {sorted(stated)}) — left unclassified')
            return False
    return True
