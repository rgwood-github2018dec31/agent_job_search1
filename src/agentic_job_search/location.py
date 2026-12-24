"""Geographic classification of a job's location, with a persistent cache.

This answers ONE question, and it is deliberately narrow: **where in the world is this place?**
It says nothing about the job, the fit, or whether to reject — code applies the user's policy to
the facts returned here (see `agent.rejected_location`).

Why an LLM call sits behind a hard rule at all
----------------------------------------------
AGENTS.md's rule that "a structural fact must never be left to a model's discretion" exists
because the *rater* scored Berlin 5/5 one day and Munich 3/5 the next on identical facts. This is
categorically different, on three counts:

1. The model answers a question about a **place**, never about the job. "Which country is Berlin
   in, which region is that, what is spoken there" is reusable world knowledge, checkable by a
   human, and identical for every job in that location.
2. **The cache is what makes it deterministic.** Two Berlin jobs cannot get different answers,
   within a run or across runs — and that determinism is precisely what the anti-discretion rule
   protects. A hand-maintained country table would be deterministic too, but it is guesswork at
   the edges (is Slovenia Adriatic? is Romania Mediterranean?) and it silently rots.
3. The **policy stays in code**: region -> accept/reject is a deterministic read of a user
   preference, not a judgement the model is asked to make.

The same shape already exists in `tools_generic.company_blacklist_reason`, which matches a
user-authored list deterministically and spends one cheap confirmation call only on the
ambiguous case.

Failure is fail-OPEN, deliberately the opposite of the blacklist's fail-closed rule. Nothing the
user wrote down matched this location, so a tool-server outage must not start rejecting jobs it
would otherwise have kept.
"""

import collections
import functools
import logging
import re
from datetime import date
from typing import Any

from utils_tools_n_agents_common.mcp_client import unwrap_exception

from agentic_job_search import cache_io, evidence
from agentic_job_search.model_roles import model_for
from agentic_job_search.preferences import RUN_DIR
from agentic_job_search.triage import chat_openrouter_tool

logger = logging.getLogger(__name__)

LOCATION_CACHE_PATH = RUN_DIR / 'location_cache.yaml'

# The region vocabulary the classifier may use. Kept coarse on purpose: these are the distinctions
# a person actually makes when deciding where they would live, and a finer taxonomy would just be
# more surface for the model to be inconsistent across.
LOCATION_REGIONS = (
    'southern_europe',   # Mediterranean + Iberia: Spain, Portugal, Italy, Greece, Malta, Cyprus,
                         # Croatia, southern France
    'northern_europe',   # Nordics and the Baltics
    'western_europe',    # Germany, Netherlands, Belgium, Austria, Switzerland, France (northern),
                         # Ireland, the UK, Luxembourg
    'eastern_europe',    # Poland, Czechia, Slovakia, Hungary, Romania, Bulgaria, Ukraine, ...
    'north_america',
    'other',             # a real place, outside the regions above
    'unknown',           # not resolvable to a country — 'European Union', 'Remote (EMEA)', ''
)

# EU membership, as of 2026-09-09. World knowledge, so it belongs in tracked source — which
# regions the user will not work in is personal and lives in run_dir/preferences.yaml. Written the
# way the countries are written: a constant holds the real name of the thing it names, and folding
# happens at the comparison, in `is_eu_member`. A name folded here could never be unfolded, and a
# folded constant reads as correct right up until someone displays it.
EU_MEMBER_STATES = frozenset({
    'Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czechia', 'Denmark', 'Estonia',
    'Finland', 'France', 'Germany', 'Greece', 'Hungary', 'Ireland', 'Italy', 'Latvia',
    'Lithuania', 'Luxembourg', 'Malta', 'Netherlands', 'Poland', 'Portugal', 'Romania',
    'Slovakia', 'Slovenia', 'Spain', 'Sweden',
})

# How a preference may write the area whose countries are EU_MEMBER_STATES.
EUROPEAN_UNION_NAMES = ('European Union', 'EU')

# Spellings used interchangeably with the canonical names above.
_EU_ALIASES = frozenset({
    'Czech Republic', 'The Netherlands', 'Holland', 'Republic of Ireland', 'Hellas',
})

# The folded lookup index, DERIVED so the two sets above stay the single source of truth. Built
# once at import rather than per call: `is_eu_member` runs once per country per posting. Two
# encodings of one list drift apart, so nothing may be added here that is not up there.
_EU_LOOKUP = frozenset(name.casefold() for name in EU_MEMBER_STATES | _EU_ALIASES)


def is_eu_member(country: str) -> bool:
    """True if `country` names an EU member state, tolerating case and spelling variants.

    Folding happens HERE, at the comparison, not in whatever produced `country` and not in the
    constants. `_coerce` returns countries as the classifier wrote them ('Germany'), the cache may
    still hold pre-2026-09-09 lowercase entries on the stale path, and both must answer the same.
    """
    return ' '.join(str(country or '').split()).casefold() in _EU_LOOKUP


# Distinct place names seen in a run are far fewer than this; it only bounds a pathological run.
TOKEN_PATTERN_CACHE_SIZE = 512


@functools.lru_cache(maxsize=TOKEN_PATTERN_CACHE_SIZE)
def _token_pattern(token: str) -> re.Pattern[str]:
    r"""Compiled whole-token matcher for one place name. Case-SENSITIVE and accent-exact.

    Two things about the boundary class, both load-bearing:

    1. It is a lookaround, never ``\b``. ``re.escape('U.S.')`` is ``U\.S\.``, and ``\b`` after a
       '.' needs a word character to follow — so ``\bU\.S\.\b`` matches NEITHER 'U.S.' nor
       'Remote, U.S. only'. The obvious fix silently deletes an entry the user wrote down.
    2. It is ``[^\W_]`` (unicode letters and digits, minus underscore), not ``[a-z0-9]``. The
       lowercase-ASCII class was only ever safe because the caller lowercased first. Matching
       proper names directly, it lets 'ROMA' reach into 'ROMANIA' and 'Roma' into 'Romaña' —
       the original bug back again, in caps and via an accent. Case-sensitivity and this class
       changed together and cannot be separated.

    No ``re.IGNORECASE``: place names are proper names, and 'Nice' the city is not 'nice' the
    adjective.
    """
    return re.compile(r'(?<![^\W_])' + re.escape(token) + r'(?![^\W_])')


def location_token_matches(token: str, text: str) -> bool:
    """True if `token` appears in `text` as a whole place name rather than as any old substring.

    Bare ``token in text`` is what let 'roma' (Rome, on the acceptable-locations list) match
    'romania (remote within country)' and 'parma, emilia-romagna, italy'. Because that list is
    tier 1 of the geographic gate and exempts OUTRIGHT, every Romanian posting skipped the deny
    list, the classifier and the region policy — one of them was rated 4 and notified. The test
    double in tests/conftest.py had used word boundaries all along, with a comment about 'nice'
    inside 'Venice'; production never did.

    Case and accents are preserved on both sides: the lists hold place names as places are
    actually written ('Málaga', 'Sevilla'), and folding them was how 'malaga' came to be an entry
    that could never match anything. Only whitespace is normalized, so a stray space in the YAML
    (' Malaga ') and a tab in a scraped location are both harmless. A place the exact match still
    misses is resolved through `place_names` from the classifier, not by loosening this.
    """
    token = ' '.join(str(token or '').split())
    if not token:
        return False
    return _token_pattern(token).search(' '.join(str(text or '').split())) is not None


_PROMPT = '''You are a geography reference. Answer ONLY about the PLACE named below.

Location text: "{text}"

Call submit_location with these arguments:
{{"countries": ["<country in English, properly capitalised>", ...],
  "regions": ["<one region per country, same order>", ...],
  "broad_area": <true|false>,
  "likely_spoken_languages": {{"<language, lowercase English name>": <fraction 0-1>, ...}},
  "place_names": ["<every place this text refers to, English and local spellings>", ...],
  "grounding": {{"<each country and each place name above, and broad_area if true>":
                 "<the words of the location text it comes from, copied as written>", ...}}}}

Rules:
- `regions` must use exactly these values: {regions}.
- One entry in `regions` for each entry in `countries`, in the same order.
- `broad_area` is true when the text offers a whole MULTI-COUNTRY area to work from — "European
  Union", "EU", "EMEA", "Europe", "anywhere", "worldwide", "LATAM". It is true even when specific
  countries are ALSO named, e.g. "European Union (Remote, UK and EU)" is true, because the offer is
  not limited to the countries it happens to name. A single country, however phrased, is false:
  "Germany (Remote across Europe)" is false, since the role is anchored in Germany.
- If the text names no specific country, return an empty `countries` and `regions`.
- If several countries are named ("the UK or the Netherlands"), list every one of them.
- southern_europe means the Mediterranean and Iberia, including SOUTHERN France (Nice, Marseille,
  Montpellier, Toulouse). Northern France, including Paris, is western_europe.
- A city implies its country: "Berlin" -> Germany, "Barcelona" -> Spain.
- `likely_spoken_languages` is how a professional, office-based team at the FIRST place named
  actually communicates day to day, as FRACTIONS THAT ADD TO 1. Judge it at the most specific
  level named -- the city or province when one is given, else the country -- because a country can
  be split: "Montreal, QC, Canada" is mostly french, "Toronto, Canada" is mostly english. Give the
  language business is actually done in, not a national or heritage language that is not the
  working one, and give english a share wherever it is realistically used even in a non-English
  country. One language is a complete answer when the place is unambiguous: {{"italian": 1}}.
  Report the uncertainty honestly rather than picking a side: "Berlin, Germany (Remote across
  Europe)" is a role open across a continent, so {{"german": 0.6, "english": 0.4}} says more than
  either language alone. Every fraction must be above 0 and they must sum to 1; at most 4.
- `countries` are proper names, like `place_names` below: write "Germany", never
  "germany". Code folds case where it needs to; it cannot restore a name you folded.
- `place_names` lists every place the text refers to at EVERY level -- city, region/state, country
  -- in BOTH the common English form and the local form, properly capitalised and accented, e.g.
  "Sevilla, Andalusia, Spain" -> ["Sevilla", "Seville", "Andalucia", "Andalucía", "Andalusia",
  "Spain", "España"]. Include the form as written in the text, and SUPPLY THE LEVELS IT OMITS:
  when only a city is named, add the region or state that contains it and the country, e.g.
  "Grasse, France" -> ["Grasse", "Alpes-Maritimes", "Provence-Alpes-Cote d Azur", "France"].
  This is administrative containment, a checkable fact -- never proximity, which is a
  judgement. Omit workplace words ("Remote", "Hybrid"), and return an empty list when the
  text names no place.
- `grounding` maps every country, every place name and (when true) "broad_area" to the words of
  the location text it was derived from, copied exactly: "Sevilla, Andalusia, Spain" grounds
  "Seville" and "España" in "Sevilla" and "Spain"; "Grasse, France" grounds "Alpes-Maritimes" in
  "Grasse"; "European Union (Remote)" grounds broad_area in "European Union". Code looks each
  one up in the location text and DROPS any name or flag it cannot find there.
'''

_TOOL_NAME = 'submit_location'
_TOOL_DESCRIPTION = 'Submit the geography of the location text.'
_TOOL_PARAMETERS = {
    'type': 'object', 'required': ['countries', 'regions', 'broad_area', 'likely_spoken_languages', 'place_names'],
    'properties': {
        'countries': {'type': 'array', 'items': {'type': 'string'}},
        'regions': {'type': 'array', 'items': {'type': 'string'}},
        'broad_area': {'type': 'boolean'},
        'likely_spoken_languages': {'type': 'object', 'additionalProperties': {'type': 'number'}},
        'place_names': {'type': 'array', 'items': {'type': 'string'}},
        # Optional: a name with no words given is an ungrounded name, not a broken reply (_coerce).
        'grounding': {'type': 'object', 'additionalProperties': {'type': ['string', 'null']}},
    },
}

_cache: dict[str, Any] | None = None

# Countries this run actually encountered, country -> region. Run-scoped, NOT the disk cache: the
# cache accumulates forever and says nothing about what today's postings named. Reset explicitly
# at the top of a run (an un-reset module global is the most-repeated bug in AGENTS.md).
# country -> Counter(region -> times seen). A COUNTER, not a single value: the classifier is a
# model, and a rare wrong region gets frozen by the cache forever. Taking the first answer made the
# region reported for such a country a coin flip -- Austria came back `eastern_europe` off one
# Vienna entry while six others said `western_europe`.
_countries_seen_this_run: dict[str, collections.Counter] = {}
_place_names_seen_this_run: set[str] = set()


def _record_countries(result: dict[str, Any]) -> None:
    '''Note the countries in a classification. Called on BOTH return paths of classify_location.

    The cache-hit path matters as much as the LLM path: in steady state almost every location is a
    hit, so recording only new classifications would report a country once, ever, and then never
    again.
    '''
    regions = result.get('regions') or []
    for index, country in enumerate(result.get('countries') or []):
        region = regions[index] if index < len(regions) else 'unknown'
        _countries_seen_this_run.setdefault(country, collections.Counter())[region] += 1
    _place_names_seen_this_run.update(result.get('place_names') or [])


def countries_seen_this_run() -> dict[str, str]:
    '''Countries encountered this run, country -> its MOST COMMON region this run.'''
    return {
        country: counts.most_common(1)[0][0]
        for country, counts in _countries_seen_this_run.items() if counts
    }


def region_disagreements() -> dict[str, dict[str, int]]:
    '''Countries the CACHE places in more than one region, country -> {region: times}.

    Deterministic, free, and reads the whole cache rather than one run. A country is in exactly one
    region -- that is what makes it world knowledge -- so two answers means at least one is wrong,
    and the cache has frozen it. Measured on the real cache: 5 of 40 countries, three of them clear
    outliers (Ireland 17:1, United Kingdom 10:1, Austria 6:1) and two genuinely split 1:1, which is
    the phrasing sensitivity at the margins already documented for this classifier.
    '''
    tally: dict[str, collections.Counter] = {}
    for entry in _load_cache().values():
        regions = entry.get('regions') or []
        for index, country in enumerate(entry.get('countries') or []):
            if index < len(regions):
                tally.setdefault(str(country), collections.Counter())[regions[index]] += 1
    return {c: dict(v) for c, v in sorted(tally.items()) if len(v) > 1}


def place_names_seen_this_run() -> set[str]:
    """Every place name this run encountered, as written by the classifier.

    Both `countries` and `place_names` come back as proper names; this is the wider set, naming
    every place at every level. The reviewer needs it to tell a list entry that has not come up
    yet from one that can never match — 'malaga' against a corpus that says 'Málaga'.
    """
    return set(_place_names_seen_this_run)


def reset_countries_seen() -> None:
    '''Clear the run-scoped accumulators. Called once at the start of a run.'''
    _countries_seen_this_run.clear()
    _place_names_seen_this_run.clear()


def _load_cache() -> dict[str, Any]:
    '''Read the on-disk cache. A missing or corrupt file is rebuilt, never fatal.'''
    global _cache
    if _cache is None:
        _cache = cache_io.load(LOCATION_CACHE_PATH, 'location cache')
    return _cache


def _write_cache() -> None:
    # A cache that cannot be persisted costs money, not correctness — cache_io.save warns.
    cache_io.save(LOCATION_CACHE_PATH, _load_cache(), 'location cache')


def cache_key(text: str) -> str:
    '''Normalized cache key. Whitespace and case are not geography.'''
    return ' '.join(str(text or '').split()).lower()


def _empty(reason: str) -> dict[str, Any]:
    '''The fail-open answer: no country named, so no policy can reject.'''
    return {
        'countries': [], 'regions': [], 'broad_area': False, 'likely_spoken_languages': {},
        'place_names': [], 'source': reason,
    }


# The spoken-language distribution is stored as exact multiples of 1/SHARE_SCALE, so the fractions
# sum to exactly 1 rather than to 0.9999. Shares below SHARE_MIN are noise and at most SHARE_MAX
# survive; both are applied AFTER normalising, so a model answering in percentages (60/40) yields
# the same distribution as one answering in fractions (0.6/0.4).
LANGUAGE_SHARE_SCALE = 10_000
LANGUAGE_SHARE_MIN = 0.05
LANGUAGE_SHARE_MAX = 4


def language_shares(raw: Any) -> dict[str, float]:
    """The model's spoken-language distribution, normalised to fractions that add to exactly 1.

    Anything that is not a positive number is dropped and keys are folded to lowercase -- they are
    a vocabulary, like `regions`, and the user's `languages` list is lowercase too. An empty or
    unusable answer gives {}, which no rule can warn on.
    """
    if not isinstance(raw, dict):
        raise ValueError(f'likely_spoken_languages is {type(raw).__name__}, not an object of shares: {raw!r}')
    shares: dict[str, float] = {}
    for name, fraction in raw.items():
        key = ' '.join(str(name or '').split()).lower()
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError(f'likely_spoken_languages share for {name!r} is not a number: {fraction!r}')
        value = float(fraction)
        if key and value > 0:
            shares[key] = shares.get(key, 0.0) + value
    total = sum(shares.values())
    if not total:
        return {}
    shares = {k: v / total for k, v in shares.items()}
    shares = {k: v for k, v in shares.items() if v >= LANGUAGE_SHARE_MIN}
    top = sorted(shares.items(), key=lambda kv: (-kv[1], kv[0]))[:LANGUAGE_SHARE_MAX]
    kept = sum(v for _, v in top)
    if not kept:
        return {}
    # Renormalise over what survived, so the flooring below still reaches 1: dropping a 2% share
    # must hand its 2% to the others, not shorten the distribution.
    scaled = {k: v / kept * LANGUAGE_SHARE_SCALE for k, v in top}
    units = {k: int(v) for k, v in scaled.items()}
    # Hand the units lost to flooring to the largest fractional parts, so the fractions sum to
    # exactly 1. A distribution that does not add up is the kind of quiet wrongness the rest of
    # this file refuses to accept.
    remainder = LANGUAGE_SHARE_SCALE - sum(units.values())
    by_fraction = sorted(top, key=lambda kv: (-(scaled[kv[0]] - units[kv[0]]), kv[0]))
    for key, _ in by_fraction[:remainder]:
        units[key] += 1
    return {key: units[key] / LANGUAGE_SHARE_SCALE for key, _ in top}


def _coerce(raw: dict) -> dict[str, Any]:
    """Validate the model's JSON into the contract, dropping anything unrecognised.

    An out-of-vocabulary region becomes 'unknown' rather than being passed through: the policy
    check compares against a configured list, and a typo'd region that matched nothing would
    silently read as "acceptable" instead of "I could not tell".
    """
    # A missing or wrong-typed field raises (the caller fails open, uncached) instead of defaulting:
    # a defaulted answer was cached as if the model had said it.
    for key, kind in (('countries', list), ('regions', list), ('place_names', list), ('broad_area', bool),
                      ('likely_spoken_languages', dict)):
        if not isinstance(raw.get(key), kind):
            raise ValueError(f'{key!r} is {type(raw.get(key)).__name__}, not {kind.__name__}')
    # Countries keep the case the classifier returned -- 'Spain', not 'spain'. They are proper
    # names, they are compared against the user's (also proper) lists, and every comparison that
    # needs folding does it at the point of comparison. A name folded here could never be unfolded.
    countries = [' '.join(str(c).split()) for c in (raw.get('countries') or []) if str(c).strip()]
    regions = [str(r).strip().lower() for r in (raw.get('regions') or [])]
    regions = [r if r in LOCATION_REGIONS else 'unknown' for r in regions]
    # Pad or trim so the two lists always correspond positionally.
    regions = (regions + ['unknown'] * len(countries))[:len(countries)]
    return {
        'countries': countries,
        'regions': regions,
        'broad_area': bool(raw.get('broad_area')),
        'likely_spoken_languages': language_shares(raw.get('likely_spoken_languages')),
        # Proper names, deliberately NOT lowercased: they are matched case-sensitively against the
        # user's lists. Deduped preserving order so the cache file stays stable.
        'place_names': list(dict.fromkeys(
            name for name in (
                ' '.join(str(n or '').split()) for n in (raw.get('place_names') or [])
            ) if name
        )),
        # Optional on purpose: a name the model gave no words for is not an error in the reply, it
        # is an ungrounded name, and _ground asks the relocation model before dropping it.
        'grounding': {' '.join(str(k).split()): str(v or '')
                      for k, v in (raw.get('grounding') if isinstance(raw.get('grounding'), dict) else {}).items()},
    }


# Location strings are a few words, so a two-letter token ('UK', 'QC') is the whole of the evidence
# for a name; find_quote's word boundaries keep it from matching inside another word.
GROUNDING_MIN_QUOTE_CHARS = 2


async def _ground(text: str, result: dict[str, Any], use_llm: bool = True) -> dict[str, Any]:
    """Verify Source Reference for a classification: keep only the countries, place names and
    broad_area flag whose grounding words are found in the location text.

    The derivation itself (Grasse lies in Alpes-Maritimes) is the model's geography; what must be
    in the input is the word it was derived FROM. A name with nothing to point at is a name the
    text never implied, and a place_name is what can exempt a job from the geographic gate.
    `use_llm=False` grounds by regex alone, for an entry served while the model is unreachable.
    `likely_spoken_languages` is exempt: it is a prior about a place, not a fact the text states,
    and it only ever feeds a labelled warning.
    """
    grounding = result.get('grounding') or {}
    # A name with no grounding words is first looked for as itself: 'Germany' needs no citation in
    # 'Berlin, Germany'. Only what regex cannot find that way goes to the relocation model.
    claims = (
        [evidence.Claim(f'country:{c}', c, grounding.get(c) or c) for c in result['countries']]
        + [evidence.Claim(f'place:{p}', p, grounding.get(p) or p) for p in result['place_names']]
        + ([evidence.Claim('broad_area', True, grounding.get('broad_area', ''))] if result['broad_area'] else [])
    )
    if not claims:
        return result
    verdicts = await evidence.verify_claims(
        'location_classify', repr(text), claims, text, 'location string',
        use_llm=use_llm, min_quote_chars=GROUNDING_MIN_QUOTE_CHARS)
    kept = [(c, r) for c, r in zip(result['countries'], result['regions'], strict=True)
            if verdicts[f'country:{c}'].accepted]
    return dict(
        result,
        countries=[c for c, _ in kept], regions=[r for _, r in kept],
        place_names=[p for p in result['place_names'] if verdicts[f'place:{p}'].accepted],
        broad_area=bool(result['broad_area'] and verdicts['broad_area'].accepted),
        grounding={field: verdict.evidence for field, verdict in verdicts.items() if verdict.accepted},
    )


# Cache keys this process classified with the model, as opposed to read from the cache. Every
# Stage 2 caller after the first reads the cached answer, so `source` alone cannot tell the job's
# log line that this location was new.
_classified_by_model: set[str] = set()


def classified_by_model(text: str) -> bool:
    '''True when this process asked the model about `text` (rather than finding it cached).'''
    return cache_key(text) in _classified_by_model


async def classify_location(text: str) -> dict[str, Any]:
    '''Geographic facts about `text`: {countries, regions, likely_spoken_languages}.

    Cached on disk by normalized location string, so a repeated location costs nothing and — more
    importantly — cannot be answered two different ways. Every failure returns the empty answer,
    which no policy can reject.
    '''
    key = cache_key(text)
    if not key:
        return _empty('empty')

    cache = _load_cache()
    # A cached entry predating `place_names` is treated as a MISS and reclassified. Serving it
    # would silently disable alias matching for that location forever, which is the same shape as
    # the dead `malaga` entry this field exists to fix -- a mechanism that reports success while
    # doing nothing. One-off cost: ~81 entries at the flash-tier rate.
    # Likewise an entry predating `likely_spoken_languages` (2026-10-14), the scalar
    # `likely_working_language` before it (2026-09-29), and the national-language question before
    # that: the scalar could not express a split -- "Berlin, Germany (Remote across Europe)"
    # answered `english` or `german` depending on the sample -- and the oldest asked for the
    # national language of the first COUNTRY, which answered Luxembourg `luxembourgish` and
    # Montreal `english`. Keeping any of them would keep the wrong warnings, so every such entry is
    # re-asked the next time its location is seen.
    # And an entry predating `grounding` (2026-10-19): its names were never checked against the text.
    if key in cache and all(field in cache[key] for field in ('place_names', 'likely_spoken_languages', 'grounding')):
        entry = dict(cache[key])
        entry['source'] = 'cache'
        _record_countries(entry)
        return entry

    try:
        arguments, reply = await chat_openrouter_tool(
            _PROMPT.format(text=text, regions=', '.join(LOCATION_REGIONS)), _TOOL_NAME, _TOOL_DESCRIPTION,
            _TOOL_PARAMETERS, model=model_for('location_classify'))
        result = _coerce(arguments)
    except Exception as ex:
        # Fail open: nothing the user wrote down matched this location, so an outage must not
        # start rejecting jobs. Logged at WARNING because a silent classifier is a silent gate.
        logger.warning(f'Location classification failed for {text!r}, treating as unknown: {unwrap_exception(ex)}')
        if stale := cache.get(key):
            # ...but a `place_names`-less entry is stale, not wrong. Reclassifying it is an upgrade,
            # and an upgrade that cannot happen must not cost us the answer we already had: without
            # this, one outage silently disables the region gate for every location ever cached.
            entry = dict(stale)
            entry.setdefault('place_names', [])
            # Same for the pre-rename language keys, newest first: a scalar answer becomes a
            # certain distribution, which is exactly what it meant. This is the one path that
            # serves an entry the guard above would otherwise have reclassified, so it is the only
            # place an old name can still reach a consumer.
            if 'likely_spoken_languages' not in entry:
                legacy = (stale.get('likely_working_language') or stale.get('implied_local_language')
                          or stale.get('local_language') or '')
                entry['likely_spoken_languages'] = (
                    {str(legacy).strip().lower(): 1.0} if str(legacy).strip() else {}
                )
            entry.setdefault('grounding', {})
            entry.setdefault('broad_area', False)
            # Served unverified it would break the rule this whole file now follows, and dropped
            # it would disable the gate: so it is grounded by regex alone, keeping every name the
            # text itself writes ('Germany' in 'Berlin, Germany') and dropping the rest.
            entry = await _ground(text, entry, use_llm=False)
            entry['source'] = 'stale'
            _record_countries(entry)
            return entry
        return _empty('error')

    result = await _ground(text, result)
    # Who answered, as served: the requested id alone cannot tell a provider's bad answer apart.
    result['model'] = reply.model
    result['provider'] = reply.provider
    result['classified_on'] = date.today().isoformat()
    cache[key] = result
    _write_cache()
    _classified_by_model.add(key)
    # DEBUG: Stage 2 names the new geography on the job's `Location:` line, marked `(newly classified)`.
    logger.debug(
        f'Location classified: {text!r} -> countries={result["countries"]} '
        f'regions={result["regions"]} likely_spoken_languages={result["likely_spoken_languages"]!r} ({reply.describe()})'
    )
    entry = dict(result)
    entry['source'] = 'llm'
    _record_countries(entry)
    return entry
