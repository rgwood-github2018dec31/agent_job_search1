"""Read a LinkedIn job page in code: capture it, archive it, and strip the clutter.

The extractor model used to drive the browser itself and read a full accessibility snapshot, of
which the description was ~15%; the rest was navigation, upsells, the company's social posts and
"More jobs" — other companies' listings with their salaries (measured 2026-09-24). Now code does
the reading:

1. One read-only `browser_evaluate` (`LINKEDIN_PAGE_CAPTURE_JS`) serializes the DOM after
   LinkedIn's own scripts have run.
2. The page is archived first, JS-free, as `<site>-<job_id>.html` beside the raw posting. Only
   the posting company's logo is kept (stored once per company under `company_assets/`); every
   other image — people's profile photos, other companies' logos, post images — is blanked, never
   downloaded. The stylesheet is stored once per day beside the captures.
3. Known clutter is removed: `LINKEDIN_REMOVE_TAGS`, `LINKEDIN_REMOVE_SECTION_PHRASES`,
   `LINKEDIN_REMOVE_ARIA_LABELS`, `LINKEDIN_REMOVE_LINK_HREF_PATTERNS` — matched on text,
   aria-label or link target, never on class names.
4. Anything left outside the keep anchors (the top card, the description, the company card) is an
   UNKNOWN block: LinkedIn adds sections from time to time. Its signature is looked up in
   `linkedin_page_sections.yaml`; unseen signatures go to one `MODEL_NAME_PAGE_SECTIONS` call per
   page, and the verdicts are cached there, where the user can read and change them.

Guards decided in code, not by the model: the keep anchors are never shown to it, a block holding
a pay figure is never removed on its say-so, and any failure keeps the block. A kept block costs a
few hundred chars of noise; a wrongly removed one could cost the job's facts.
"""
import asyncio
import hashlib
import logging
import os
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests
import yaml
from bs4 import BeautifulSoup, Tag
from utils_tools_n_agents_common.mcp_client import unwrap_exception

from agentic_job_search import evidence, minimal_archive, preferences, tools_generic
from agentic_job_search.company_domain import SOURCE_LINKEDIN
from agentic_job_search.config import (
    COMPANY_ABOUT_PAGE_RENDER_WAIT_SECONDS,
    EXTRACT_PAGE_RENDER_WAIT_SECONDS,
    EXTRACTOR_SNAPSHOT_MAX_CHARS,
    JOB_PAGE_ASSET_FETCH_TIMEOUT_SECONDS,
    LINKEDIN_CLOSED_PHRASES,
    LINKEDIN_COMPANY_ABOUT_URL,
    LINKEDIN_COMPANY_SECTION_HEADING,
    LINKEDIN_COMPANY_URL,
    LINKEDIN_EMPLOYMENT_TYPES,
    LINKEDIN_EXPAND_BUTTON_TEXT,
    LINKEDIN_JOB_DESCRIPTION_HEADING,
    LINKEDIN_PAGE_CAPTURE_JS,
    LINKEDIN_PAGE_CAPTURE_RETRIES,
    LINKEDIN_PAGE_SCROLL_JS,
    LINKEDIN_PDF_FURNITURE_LINE_PATTERNS,
    LINKEDIN_REMOVE_ARIA_LABELS,
    LINKEDIN_REMOVE_LINK_HREF_PATTERNS,
    LINKEDIN_REMOVE_SECTION_PHRASES,
    LINKEDIN_REMOVE_TAGS,
    LINKEDIN_WORKPLACE_BADGES,
    PAGE_SECTION_SAMPLE_MAX_CHARS,
    PAGE_SECTION_SIGNATURE_MAX_WORDS,
    POSTING_AGE_HEADER_MAX_CHARS,
    UI_BLOCK_SIGNATURES,
)
from agentic_job_search.job_reference import candidate_reference
from agentic_job_search.model_roles import model_for
from agentic_job_search.salary import mentions_pay
from agentic_job_search.scrape_openrouter import parse_evaluate_result
from agentic_job_search.text_budget import normalize_whitespace, snippet, truncate_reported, truncate_reported_middle
from agentic_job_search.triage import UnusableToolCallError, chat_openrouter_tool

logger = logging.getLogger(__name__)

# Pages that failed to read as an About page, one per slug and day; personal, so under run_dir.
COMPANY_ABOUT_FAILURES_DIR = tools_generic.RUN_DIR / 'about_page_failures'
# A page read as a challenge is kept beside the unreadable ones under this suffix, and the error
# quotes this many visible characters either side of the matched phrase.
BLOCKED_PAGE_SUFFIX = '-blocked'
BLOCK_CONTEXT_CHARS = 200
# Each pause between scroll steps gets at least this share of an even split, so none is near zero.
PAUSE_WEIGHT_FLOOR = 0.3

COMPANY_ASSETS_DIR = tools_generic.RUN_DIR / 'company_assets'
PAGE_SECTIONS_PATH = tools_generic.RUN_DIR / 'linkedin_page_sections.yaml'
ASSET_INDEX_NAME = 'index.yaml'
STYLESHEET_DIR_NAME = 'assets'
CONTENT_HASH_CHARS = 16

_ABOUT_JOB_ID_RE = re.compile(r'^JobDetails_AboutTheJob_')
# Counts worth a place on the per-page INFO line when non-zero; the rest are the same every page.
_UNUSUAL_JS_KEYS = ('script_links', 'handler_attrs', 'js_urls')
_UNUSUAL_ASSET_KEYS = ('fetch_failures',)
_ABOUT_COMPANY_ID_RE = re.compile(r'^JobDetails_AboutTheCompany_')
_COMPANY_LOGO_ALT_RE = re.compile(r'^Company logo for,\s*(?P<company>.+?)\.?$')
_COMPANY_SLUG_RE = re.compile(r'linkedin\.com/company/(?P<slug>[^/?#]+)')
# The About page's own labels, matched on text: LinkedIn's class names are hashed.
_ABOUT_WEBSITE_LABEL = 'Website'
_ABOUT_TITLE_RE = re.compile(r'^(?:\(\d+\)\s*)?(?P<name>.+): About \| LinkedIn$')
_LINKEDIN_REDIRECT_PATH = '/safety/go'
_ABOUT_AFFILIATED_HEADING = 'Affiliated pages'
_ABOUT_PARENT_RELATION = 'Parent'
_FOLLOWERS_RE = re.compile(r'^[\d,.]+[KkMm]?\s+followers$')
# The company card's industry / size line: 'IT Services and IT Consulting • 10001+ employees • ...'.
_EMPLOYEES_RE = re.compile(r'^[\d,.+\-–]+[KkMm]?\+?\s+employees$')
# The header card's separator between the location, the posting age and the applicant count.
_TOP_CARD_SEPARATOR = '·'
# Company and title, in that order, before the location.
_TOP_CARD_MIN_LINES_BEFORE_LOCATION = 2
_HEADING_TAGS = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')
_SECTION_HEADING_TAGS = ('h1', 'h2')
_NON_CONTENT_TAGS = ('script', 'noscript', 'style', 'template')
_UNSAFE_PATH_CHARS_RE = re.compile(r'[/\\:\x00]')
_DIGITS_RE = re.compile(r'\d+')
_EXTENSION_BY_MIME = {
    'image/png': 'png', 'image/jpeg': 'jpg', 'image/gif': 'gif', 'image/webp': 'webp',
    'image/svg+xml': 'svg', 'text/css': 'css',
}
_PAGE_SECTIONS_HEADER = (
    '# LinkedIn job-page sections code could not place, and what was decided about each.\n'
    '# Keyed by signature (heading or first line, digits as N). `decision: remove` strips the\n'
    '# section before the extractor reads the page; `keep` leaves it. Written by the agent when a\n'
    '# new section appears (decided_by names the model); edit `decision` by hand to overrule it.\n'
)


@dataclass
class HeaderCard:
    '''What the job page's header card states, read by code (header_card()); '' where it does not say.'''
    company: str = ''
    title: str = ''
    location: str = ''
    posted: str = ''            # the posting age as written, e.g. 'Reposted 6 days ago'
    workplace: str = ''         # 'remote' / 'hybrid' / 'onsite', from the badge (LINKEDIN_WORKPLACE_BADGES)
    employment_type: str = ''   # one of LINKEDIN_EMPLOYMENT_TYPES as written
    salary: str = ''            # LinkedIn's own pay badge, e.g. '100K EUR/yr - 120K EUR/yr'
    closed: bool = False        # the card says one of LINKEDIN_CLOSED_PHRASES


@dataclass
class JobPage:
    '''What the extractor reads, and how it came to be.'''
    text: str
    source: str  # 'dom' (de-cluttered page) or 'snapshot' (fallback: budgeted a11y snapshot)
    removed: list[dict] = field(default_factory=list)
    company_slug: str = ''   # the poster's LinkedIn page, from the About-the-company card; '' if absent
    listed_location: str = ''   # the header card's location (listed_location()); '' if absent
    header: HeaderCard = field(default_factory=HeaderCard)   # empty on the snapshot path
    posting_company: str = ''   # the poster as the page's logo names it (posting_company()); '' if absent
    dom_chars: int = 0          # the captured page before scripts and clutter were removed
    removed_chars: int = 0      # what clutter removal took out of the text
    markdown: str = ''          # the same lines as `text` with headings, bullets and bold marked; '' on the snapshot path

    @property
    def model_text(self) -> str:
        '''What the models read and their citations are checked against: the Markdown, else the text.'''
        return self.markdown or self.text


@dataclass
class CompanyAbout:
    '''What a company's LinkedIn About page states about who it is.'''
    slug: str
    name: str
    website: str = ''
    parent_name: str = ''
    parent_slug: str = ''
    # The public page's "Affiliated pages", unlabelled: parent, subsidiaries and sister pages
    # alike. Each counts as the same organization when matching (2026-11-06, the user's choice).
    affiliated: tuple[str, ...] = ()
    page_url: str = ''   # where it was read when not LinkedIn itself (an archived copy)
    # The Company Identity source to record (company_domain.SOURCE_*): LinkedIn's page, live or
    # archived, unless a reader read something else (Exa's own profile, 2026-11-12).
    source: str = SOURCE_LINKEDIN


class NotAnAboutPageError(RuntimeError):
    '''The page loaded but does not read as a company's About page. Not a transport failure.'''


class LinkedInBlockedError(RuntimeError):
    '''A CAPTCHA, verification or "unusual activity" page. The run must stop, never retry into it.'''


# The posting's age as LinkedIn prints it in the job header ("17 hours ago", "Reposted 3 days ago").
# Read by code because a model asked for it once returned '2025-10-14 (posted 16-17 hours ago)' for a
# page saying '17 hours ago', and the invented year hard-rated a fresh job as stale (2026-10-16).
# High precision only: the phrase must fill its line, or be followed by nothing but the applicant
# count, which is how Exa joins the two ("1 hour ago 26 applicants": 87 of 179 Exa reads, 2026-12-07,
# all missed by the line-only pattern). Anything looser goes to Read Posting Age's cited LLM answer
# (posting_age.py) rather than to a wider regex.
_POSTED_AGE_PHRASE = r'(?:(?:re)?posted\s+)?\d+\s+(?:minute|hour|day|week|month)s?\s+ago'
_APPLICANT_CLAUSE = r'(?:\s+(?:·\s*)?(?:over\s+)?\d[\d,]*\s+applicants?)?'
_POSTED_AGE_LINE_RE = re.compile(
    rf'^\s*(?P<age>{_POSTED_AGE_PHRASE}){_APPLICANT_CLAUSE}\s*$', re.IGNORECASE | re.MULTILINE)
# A cue that the header may state the age in a shape the strict pattern does not accept.
_POSTED_AGE_CUE_RE = re.compile(
    r'\b\d+\s+(?:minute|hour|day|week|month)s?\s+ago\b|\b(?:re)?posted\b', re.IGNORECASE)


def posted_age_from_text(text: str) -> str:
    '''The age from text that is exactly one age line (as posted_age_from_page accepts it), or ''.'''
    found = _POSTED_AGE_LINE_RE.fullmatch((text or '').strip())
    return norm(found.group('age')) if found else ''


def posted_age_from_page(page_text: str) -> str:
    '''The header's "N units ago" as written, without an applicant count, or '' when no line has it.'''
    found = _POSTED_AGE_LINE_RE.search(page_text or '')
    return norm(found.group('age')) if found else ''


def posting_age_uncertain(page_text: str) -> bool:
    '''True when the strict reading found no age but the header region mentions one (Read Posting Age
    then asks a model). Decides only whether to ask; what it matches is never used as the age.'''
    if posted_age_from_page(page_text):
        return False
    return bool(_POSTED_AGE_CUE_RE.search((page_text or '')[:POSTING_AGE_HEADER_MAX_CHARS]))


def norm(text: str | None) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()


def _own_text(el: Tag) -> str:
    return norm(''.join(el.find_all(string=True, recursive=False)))


def _contains(ancestor: Tag, el: Tag) -> bool:
    return ancestor is el or any(parent is ancestor for parent in el.parents)


# --- JS-free archive -----------------------------------------------------------------------------

def strip_js(soup: BeautifulSoup) -> dict:
    '''Remove every script, script preload, inline handler and javascript: URL. Returns counts.'''
    counts = {'scripts': 0, 'script_links': 0, 'handler_attrs': 0, 'js_urls': 0}
    for el in soup.find_all(['script', 'noscript']):
        el.decompose()
        counts['scripts'] += 1
    for el in soup.find_all('link'):
        rel = ' '.join(el.get('rel') or [])
        if 'modulepreload' in rel or el.get('as') == 'script':
            el.decompose()
            counts['script_links'] += 1
    for el in soup.find_all(True):
        for attr in [a for a in el.attrs if a.lower().startswith('on')]:
            del el[attr]
            counts['handler_attrs'] += 1
        for attr in ('href', 'src', 'action'):
            if str(el.get(attr, '')).strip().lower().startswith('javascript:'):
                el[attr] = '#'
                counts['js_urls'] += 1
    return counts


def company_dir_name(company: str) -> str:
    """The company's name as written, made safe as one path component."""
    return _UNSAFE_PATH_CHARS_RE.sub('_', company).strip().strip('.') or 'unknown'


def _load_asset_index(directory: Path) -> dict:
    path = directory / ASSET_INDEX_NAME
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError) as ex:
        raise RuntimeError(f'asset index {path} is unreadable: {type(ex).__name__}: {ex}') from ex


def _http_get(url: str) -> requests.Response:
    '''A plain GET with no cookies or session: page assets never go through the logged-in browser.'''
    return requests.get(url, timeout=JOB_PAGE_ASSET_FETCH_TIMEOUT_SECONDS)


def store_asset_once(url: str, directory: Path) -> tuple[Path, bool]:
    """The local copy of url in directory, fetched only when not already there. (path, downloaded).

    Keyed by URL in the directory's index and named by content hash, so the same bytes behind two
    URLs are one file. Fetched with plain requests — no cookies, never the logged-in browser.
    Raises RuntimeError with the URL on any failure.
    """
    index = _load_asset_index(directory)
    if url in index and (directory / index[url]).exists():
        return directory / index[url], False
    try:
        resp = _http_get(url)
    except requests.RequestException as ex:
        raise RuntimeError(f'fetching {url} failed: {type(ex).__name__}: {ex}') from ex
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(
            f'fetching {url} returned HTTP {resp.status_code} {resp.reason}: {snippet(resp.text)}'
        )
    mime = resp.headers.get('content-type', '').split(';')[0].strip()
    name = f'{hashlib.sha256(resp.content).hexdigest()[:CONTENT_HASH_CHARS]}.{_EXTENSION_BY_MIME.get(mime, "bin")}'
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / name).exists():
            (directory / name).write_bytes(resp.content)
        index[url] = name
        (directory / ASSET_INDEX_NAME).write_text(yaml.safe_dump(index, allow_unicode=True), encoding='utf-8')
    except OSError as ex:
        raise RuntimeError(f'storing {url} in {directory} failed: {type(ex).__name__}: {ex}') from ex
    return directory / name, True


def reading_document_skeleton(header: HeaderCard, *, include_salary: bool = False) -> tuple[BeautifulSoup, Tag]:
    '''The extractor document's shared header: company, title, location, posted age (and salary when
    asked) on their own lines, then the LINKEDIN_JOB_DESCRIPTION_HEADING heading. Returns
    (document, main); each reader appends its own description body.'''
    doc = BeautifulSoup('<html><body><main></main></body></html>', 'lxml')
    main = doc.main
    lines = (header.company, header.title, header.location, header.posted, header.salary if include_salary else '')
    for line in lines:
        if line:
            p = doc.new_tag('p')
            p.string = line
            main.append(p)
    heading = doc.new_tag('h2')
    heading.string = LINKEDIN_JOB_DESCRIPTION_HEADING
    main.append(heading)
    return doc, main


def posting_company(soup: BeautifulSoup) -> str | None:
    """The posting company as the page's own logo alt text names it ('Company logo for, X.')."""
    for img in soup.find_all('img'):
        if m := _COMPANY_LOGO_ALT_RE.match(norm(img.get('alt', ''))):
            return m.group('company')
    return None


def company_page_url(slug: str) -> str:
    """The poster's LinkedIn company page, or '' when the job page names none."""
    return LINKEDIN_COMPANY_URL.format(slug=slug) if slug else ''


def posting_company_slug(soup: BeautifulSoup) -> str:
    """The poster's LinkedIn company slug, from the About-the-company card ('' when it has none).

    Only that card: the rest of the page links other companies (similar jobs, people's employers).
    """
    about_company = soup.find(id=_ABOUT_COMPANY_ID_RE)
    if about_company is None:
        return ''
    for link in about_company.find_all('a', href=True):
        if m := _COMPANY_SLUG_RE.search(str(link['href'])):
            return m.group('slug')
    return ''


def localize_assets(soup: BeautifulSoup, company: str | None, html_path: Path) -> dict:
    """Keep the posting company's logo and the stylesheet as local files; blank every other image.

    The logo is the top card's image (alt 'Company logo for, X.') and the company card's first
    image; nothing else on the page is the company's. People's photos and other companies' logos
    are never downloaded. A failed fetch blanks that image and is logged once, here.
    """
    counts = {'logos_kept': 0, 'downloaded': 0, 'images_blanked': 0, 'fetch_failures': 0, 'stylesheets': 0}
    about_company = soup.find(id=_ABOUT_COMPANY_ID_RE)
    company_card_logo = about_company.find('img') if about_company is not None else None
    logo_dir = COMPANY_ASSETS_DIR / company_dir_name(company) if company else None
    for img in soup.find_all('img'):
        src = str(img.get('src', ''))
        img.attrs.pop('srcset', None)
        is_logo = _COMPANY_LOGO_ALT_RE.match(norm(img.get('alt', ''))) or img is company_card_logo
        if logo_dir is not None and is_logo and src.startswith('http'):
            try:
                local, downloaded = store_asset_once(src, logo_dir)
                img['src'] = os.path.relpath(local, html_path.parent)
                counts['logos_kept'] += 1
                counts['downloaded'] += int(downloaded)
                continue
            except RuntimeError as ex:
                logger.warning(f'Company logo for {company!r} not kept, blanking it: {ex}')
                counts['fetch_failures'] += 1
        img['src'] = ''
        img['data-removed'] = 'image'
        counts['images_blanked'] += 1
    stylesheet_dir = html_path.parent / STYLESHEET_DIR_NAME
    for link in soup.find_all('link', rel='stylesheet'):
        href = str(link.get('href', ''))
        if not href.startswith('http'):
            continue
        try:
            local, downloaded = store_asset_once(href, stylesheet_dir)
            link['href'] = os.path.relpath(local, html_path.parent)
            counts['stylesheets'] += 1
            counts['downloaded'] += int(downloaded)
        except RuntimeError as ex:
            logger.warning(f'Stylesheet not stored, the archived page links the original: {ex}')
            counts['fetch_failures'] += 1
    return counts


def raw_html_path(candidate: dict) -> Path:
    return tools_generic.raw_posting_path(candidate).with_suffix('.html')


def save_raw_html(candidate: dict, soup: BeautifulSoup, meta: dict) -> Path | None:
    '''Write the JS-free page beside the raw posting. A failure is logged, never fatal.'''
    path = raw_html_path(candidate)
    header = yaml.safe_dump(meta, sort_keys=True, allow_unicode=True).replace('--', '- -')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'<!--\n{header}-->\n{soup}', encoding='utf-8')
    except OSError as ex:
        logger.warning(
            f'Could not archive the page HTML for {candidate_reference(candidate)} at {path}: '
            f'{type(ex).__name__}: {ex} — continuing without it.'
        )
        return None
    return path


# --- De-cluttering ---------------------------------------------------------------------------------

def _is_protected(el: Tag, protected: list[Tag]) -> bool:
    return any(_contains(el, p) or _contains(p, el) for p in protected)


def _section_root(el: Tag, protected: list[Tag]) -> Tag:
    '''Climb from a matched element to the largest ancestor that holds only its own section.'''
    node = el
    while node.parent is not None and node.parent.name not in ('main', 'body', '[document]'):
        parent = node.parent
        other_heading = any(h is not el and not _contains(node, h) for h in parent.find_all(_SECTION_HEADING_TAGS))
        if other_heading or any(_contains(parent, p) for p in protected):
            break
        node = parent
    return node


def protected_regions(soup: BeautifulSoup) -> list[Tag]:
    """What no removal rule may touch: the description, the company card's anchors and the logo.

    The logo stands in for the top card: a removal's section-root climb stops below any ancestor
    holding it, so a clutter section that shares a container with the top card ("Use AI to assess
    how you fit" can) is removed without taking the title and location with it.
    """
    about_job = soup.find(id=_ABOUT_JOB_ID_RE)
    logo = soup.find('img', alt=_COMPANY_LOGO_ALT_RE)
    return [el for el in (about_job, logo) if el is not None] + company_card_anchors(soup)


def remove_known_clutter(soup: BeautifulSoup) -> list[dict]:
    """Apply the fixed removal lists. Returns what was removed, for the log and the model's note."""
    protected = protected_regions(soup)
    removed = []
    for tag in LINKEDIN_REMOVE_TAGS:
        for el in soup.find_all(tag):
            if el.decomposed or _is_protected(el, protected):
                continue
            removed.append({'what': f'<{tag}>', 'chars': len(norm(el.get_text(' ')))})
            el.decompose()
    for label in LINKEDIN_REMOVE_ARIA_LABELS:
        for el in soup.find_all(attrs={'aria-label': label}):
            if el.decomposed or _is_protected(el, protected):
                continue
            removed.append({'what': f'aria-label {label!r}', 'chars': len(norm(el.get_text(' ')))})
            el.decompose()
    for pattern in LINKEDIN_REMOVE_LINK_HREF_PATTERNS:
        for el in soup.find_all('a', href=re.compile(pattern)):
            if el.decomposed or _is_protected(el, protected):
                continue
            removed.append({'what': f'link {pattern!r}', 'chars': len(norm(el.get_text(' ')))})
            el.decompose()
    for phrase in LINKEDIN_REMOVE_SECTION_PHRASES:
        for el in soup.find_all(True):
            if el.decomposed or not _own_text(el).startswith(phrase):
                continue
            root = _section_root(el, protected)
            if _is_protected(root, protected):
                continue
            removed.append({'what': phrase, 'chars': len(norm(root.get_text(' ')))})
            root.decompose()
    return removed


def remove_expand_button(soup: BeautifulSoup) -> list[dict]:
    """Drop the description's hidden '… more' button (LINKEDIN_EXPAND_BUTTON_TEXT) from code's copy.

    The description is protected from every removal rule, and this button sits inside it.
    """
    removed = []
    about_job = soup.find(id=_ABOUT_JOB_ID_RE)
    for button in (about_job.find_all('button', attrs={'aria-hidden': 'true'}) if about_job is not None else []):
        if norm(button.get_text(' ')) == LINKEDIN_EXPAND_BUTTON_TEXT:
            removed.append({'what': f'button {LINKEDIN_EXPAND_BUTTON_TEXT!r}', 'chars': len(LINKEDIN_EXPAND_BUTTON_TEXT)})
            button.decompose()
    return removed


def keep_anchors(main: Tag) -> list[Tag]:
    """Elements known to carry the posting's facts: the top card, the description, the company card.

    The top card has no id: it is the largest ancestor of the company logo that holds no section
    heading and not the description — so a new section beside it is still caught. The company card is anchored on its heading, its follower count and its
    description box, NOT on the whole company section, so anything new LinkedIn adds inside that
    section is still caught as an unknown block (the employee-posts carousel lived there).
    """
    anchors: list[Tag] = []
    about_job = main.find(id=_ABOUT_JOB_ID_RE)
    if about_job is not None:
        anchors.append(about_job)
    if (top := top_card(main)) is not None:
        anchors.append(top)
    return anchors + company_card_anchors(main)


def top_card(main: Tag) -> Tag | None:
    """The posting's header card: the largest ancestor of the company logo that holds no section
    heading and not the description. None when either anchor is missing."""
    about_job = main.find(id=_ABOUT_JOB_ID_RE)
    logo = main.find('img', alt=_COMPANY_LOGO_ALT_RE)
    if logo is None or about_job is None:
        return None
    top = logo
    while (top.parent is not None and top.parent is not main and not _contains(top.parent, about_job)
           and top.parent.find(_SECTION_HEADING_TAGS) is None):
        top = top.parent
    return top


def header_card(soup: BeautifulSoup) -> HeaderCard:
    """What the posting's header card states, read in code so no model has to predict it.

    The card lines run company, title, location, then '·' between the location and the posting
    age, '·' again before the applicant count, then the badges: pay (when LinkedIn shows one),
    workplace type, employment type, and Apply or a closed notice. Matched on that text structure
    and the badges' exact words, never on LinkedIn's hashed class names. An empty HeaderCard when
    the card cannot be found or lacks the shape.
    """
    main = soup.find('main') or soup.body or soup
    card = top_card(main)
    if card is None:
        return HeaderCard()
    # The separator is its own text node on the live page, inline in the text on older markup.
    text = card.get_text('\n').replace(_TOP_CARD_SEPARATOR, f'\n{_TOP_CARD_SEPARATOR}\n')
    lines = [line for line in (norm(line) for line in text.split('\n')) if line]
    separators = [i for i, line in enumerate(lines) if line == _TOP_CARD_SEPARATOR]
    # Company and title come first, so the location is at least the third line.
    if not separators or separators[0] - 1 < _TOP_CARD_MIN_LINES_BEFORE_LOCATION:
        return HeaderCard()
    first = separators[0]
    badges = lines[separators[1] + 2:] if len(separators) > 1 else lines[first + 2:]
    return HeaderCard(
        company=lines[0], title=lines[1], location=lines[first - 1],
        posted=posted_age_from_text(lines[first + 1]) if first + 1 < len(lines) else '',
        workplace=next((LINKEDIN_WORKPLACE_BADGES[b] for b in badges if b in LINKEDIN_WORKPLACE_BADGES), ''),
        employment_type=next((b for b in badges if b in LINKEDIN_EMPLOYMENT_TYPES), ''),
        salary=next((b for b in badges if mentions_pay(b)), ''),
        closed=any(b in LINKEDIN_CLOSED_PHRASES for b in badges),
    )


def listed_location(soup: BeautifulSoup) -> str:
    """The location LinkedIn's header card lists for the posting, or '' when it cannot be found.

    Read in code because it is on the page: the extractor reads the body, which can disagree. For
    Lucentive (job 4481299924) the card said 'Eu, Normandy, France', LinkedIn's geocoding of
    "EU" to a Normandy town, while the body said 'EU-based ... Portugal hub' (2026-10-21).
    """
    return header_card(soup).location


_MARKDOWN_HEADING_MARKER_RE = re.compile(r'^#+\s+')


def job_description(text: str) -> str:
    """The posting's own text: the lines after the LINKEDIN_JOB_DESCRIPTION_HEADING line and before
    the LINKEDIN_COMPANY_SECTION_HEADING line, cut by code from the page text the extractor read.
    To the end of the text when the company heading is missing; '' when the description heading is
    (the snapshot path), so the caller decides what to read instead. Reads the Markdown too: a
    heading line matches with its `#` marker.
    """
    lines = (text or '').split('\n')
    bare = [_MARKDOWN_HEADING_MARKER_RE.sub('', line) for line in lines]
    if LINKEDIN_JOB_DESCRIPTION_HEADING not in bare:
        return ''
    start = bare.index(LINKEDIN_JOB_DESCRIPTION_HEADING) + 1
    end = bare.index(LINKEDIN_COMPANY_SECTION_HEADING, start) if LINKEDIN_COMPANY_SECTION_HEADING in bare[start:] else len(lines)
    return '\n'.join(lines[start:end])


def is_closed_text(text: str) -> bool:
    '''Whether page text says the posting no longer takes applications (LINKEDIN_CLOSED_PHRASES).'''
    folded = (text or '').casefold()
    return any(phrase.casefold() in folded for phrase in LINKEDIN_CLOSED_PHRASES)


def company_card_anchors(root: Tag) -> list[Tag]:
    """The company card's heading, name/followers/industry block and description box."""
    about_company = root.find(id=_ABOUT_COMPANY_ID_RE)
    if about_company is None:
        return []
    anchors = []
    heading = about_company.find(_SECTION_HEADING_TAGS)
    if heading is not None:
        anchors.append(heading)
    for line_re in (_FOLLOWERS_RE, _EMPLOYEES_RE):
        line = about_company.find(string=lambda s, rx=line_re: bool(rx.match(norm(s))))
        if line is None:
            continue
        # The name/followers block and the industry/size line: climb to the largest ancestor that
        # still holds no heading, no description box and no other anchor line.
        node = line.parent
        while (node.parent is not None and node.parent is not about_company
               and node.parent.find(_SECTION_HEADING_TAGS) is None
               and node.parent.find(attrs={'data-testid': 'expandable-text-box'}) is None
               and not any(_contains(node.parent, a) for a in anchors)):
            node = node.parent
        anchors.append(node)
    blurb = about_company.find(attrs={'data-testid': 'expandable-text-box'})
    if blurb is not None:
        anchors.append(blurb)
    return anchors


def unknown_blocks(main: Tag) -> list[Tag]:
    '''Maximal subtrees of <main> holding no keep anchor and some visible text.'''
    anchors = keep_anchors(main)
    blocks: list[Tag] = []

    def walk(el: Tag) -> None:
        for child in el.find_all(True, recursive=False):
            if any(child is a for a in anchors) or child.name in _NON_CONTENT_TAGS:
                continue
            if any(_contains(child, a) for a in anchors):
                walk(child)
            elif re.search(r'[^\W\d_]', child.get_text(' ')):
                blocks.append(child)

    walk(main)
    return blocks


def block_signature(block: Tag) -> str:
    '''A stable name for a block across jobs: its heading, else aria-label, else its first line.'''
    heading = block.find(_HEADING_TAGS)
    text = (norm(heading.get_text(' ')) if heading is not None else '') or norm(block.get('aria-label', ''))
    if not text:
        text = next((norm(line) for line in block.get_text('\n').splitlines() if norm(line)), '')
    words = _DIGITS_RE.sub('N', text).split()
    return ' '.join(words[:PAGE_SECTION_SIGNATURE_MAX_WORDS])


def load_section_decisions() -> dict | None:
    '''The cached verdicts, or None when the file is unreadable (then nothing may rewrite it).'''
    if not PAGE_SECTIONS_PATH.exists():
        return {}
    try:
        loaded = yaml.safe_load(PAGE_SECTIONS_PATH.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError) as ex:
        logger.warning(
            f'{PAGE_SECTIONS_PATH} is unreadable ({type(ex).__name__}: {ex}) — unknown page sections '
            f'are kept this run, and the file is left as it is for you to fix.'
        )
        return None
    if not isinstance(loaded, dict):
        logger.warning(f'{PAGE_SECTIONS_PATH} must hold a mapping, got {type(loaded).__name__} — left as it is.')
        return None
    return loaded


def _write_section_decisions(decisions: dict) -> None:
    try:
        PAGE_SECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PAGE_SECTIONS_PATH.write_text(
            _PAGE_SECTIONS_HEADER + yaml.safe_dump(decisions, sort_keys=True, allow_unicode=True), encoding='utf-8')
    except OSError as ex:
        logger.warning(f'Could not write {PAGE_SECTIONS_PATH}: {type(ex).__name__}: {ex} — the verdicts '
                       f'apply to this page only and will be asked again.')


def _classify_prompt(candidate: dict, samples: list[tuple[str, str]]) -> str:
    listed = '\n\n'.join(f'[{i}] signature: {sig}\ntext:\n{text}' for i, (sig, text) in enumerate(samples, 1))
    return (
        f'Below are blocks of text from a LinkedIn job posting page ("{candidate.get("title", "")}" at '
        f'"{candidate.get("company", "")}"). They sit OUTSIDE the parts already known to matter (the '
        f'header card, "About the job", the company card), and nobody has classified them yet.\n\n'
        f"For each block decide whether it can be removed before a model extracts the job's facts.\n"
        f'remove=true ONLY when you are certain the block says nothing about THIS job or its '
        f'employer: advertising, Premium upsells, social posts, recommendations of other jobs, '
        f'people to contact, navigation, generic LinkedIn UI.\n'
        f'remove=false for anything about this job, its pay, location, work arrangement, '
        f'requirements, applicants or employer — and whenever you are unsure.\n\n'
        f'{listed}\n\n'
        f'For every remove=true, "quote" must copy the words of that block that show what it is '
        f'(e.g. "Try Premium for free"); code looks the quote up in the block and keeps any block '
        f'whose quote it cannot find.\n\n'
        f'Call submit_section_decisions with one decision per block: its number, remove (true or '
        f'false), a reason of a few words, and for remove=true the quote.'
    )


_CLASSIFY_TOOL_NAME = 'submit_section_decisions'
_CLASSIFY_TOOL_DESCRIPTION = 'Submit, for each numbered block, whether to remove it as clutter.'
# Each decision is checked on its own below, so one malformed verdict costs only its block.
_CLASSIFY_TOOL_PARAMETERS = {
    'type': 'object', 'required': ['decisions'],
    'properties': {'decisions': {'type': 'array', 'items': {
        'type': 'object', 'required': ['block', 'remove'],
        'properties': {'block': {'type': 'integer'}, 'remove': {'type': 'boolean'}, 'reason': {'type': 'string'},
                       'quote': {'type': 'string'}}}}},
}


async def decide_unknown_blocks(soup: BeautifulSoup, candidate: dict, stage_stats: dict | None) -> list[dict]:
    '''Remove unknown blocks that are cached, or newly judged, as clutter. Returns what was removed.'''
    main = soup.find('main')
    if main is None:
        return []
    blocks = unknown_blocks(main)
    if not blocks:
        return []
    decisions = load_section_decisions()
    by_signature: dict[str, list[Tag]] = {}
    for block in blocks:
        by_signature.setdefault(block_signature(block), []).append(block)

    unseen = [sig for sig in by_signature if decisions is not None and sig not in decisions]
    if unseen:
        samples = [(sig, truncate_reported(
            norm(by_signature[sig][0].get_text(' ')), PAGE_SECTION_SAMPLE_MAX_CHARS,
            f'unknown page section {sig!r} shown to the classifier')) for sig in unseen]
        try:
            arguments, reply = await chat_openrouter_tool(
                _classify_prompt(candidate, samples), _CLASSIFY_TOOL_NAME, _CLASSIFY_TOOL_DESCRIPTION,
                _CLASSIFY_TOOL_PARAMETERS, model=model_for('page_sections'))
            if stage_stats is not None:
                stage_stats['cost'] += reply.cost_usd
            verdicts = arguments['decisions']
        except Exception as ex:
            if stage_stats is not None and isinstance(ex, UnusableToolCallError):
                stage_stats['cost'] += ex.cost_usd
            logger.warning(
                f'Page-section classification failed for {candidate_reference(candidate)} '
                f'({unwrap_exception(ex)}) — keeping {len(unseen)} unknown section(s): {unseen}'
            )
            verdicts = []
        for verdict in verdicts:
            try:
                sig = unseen[int(verdict['block']) - 1]
            except (KeyError, ValueError, TypeError, IndexError) as ex:
                logger.warning(f'Ignoring a malformed page-section verdict {verdict!r}: {type(ex).__name__}: {ex}')
                continue
            decision = 'remove' if verdict.get('remove') is True else 'keep'
            if decision == 'remove':
                # Verify Source Reference: "this block is clutter" stands only on words of the block.
                sample = norm(by_signature[sig][0].get_text(' '))
                grounded = (await evidence.verify_claims(
                    'page_section', f'{candidate_reference(candidate)} section {sig!r}',
                    [evidence.Claim('remove', True, str(verdict.get('quote') or ''))], sample,
                    f'page section {sig!r}', stage_stats))['remove']
                if not grounded.accepted:
                    decision = 'keep'
            decisions[sig] = {
                'decision': decision, 'reason': str(verdict.get('reason') or ''),
                'decided_by': model_for('page_sections'), 'decided': date.today().isoformat(),
                'first_seen_job': str(candidate.get('job_id') or ''),
                'sample': snippet(norm(by_signature[sig][0].get_text(' ')), PAGE_SECTION_SAMPLE_MAX_CHARS),
            }
            logger.warning(
                f'New LinkedIn page section {sig!r} ({candidate_reference(candidate)}): {decision} — '
                f'{decisions[sig]["reason"]}. Recorded in {PAGE_SECTIONS_PATH.name}; edit it to overrule.'
            )
        if verdicts:
            _write_section_decisions(decisions)

    removed = []
    for sig, group in by_signature.items():
        entry = (decisions or {}).get(sig) or {}
        if entry.get('decision') != 'remove':
            continue
        for block in group:
            text = norm(block.get_text(' '))
            if mentions_pay(text):
                logger.warning(
                    f'Page section {sig!r} is marked remove but holds pay wording — kept '
                    f'({candidate_reference(candidate)}): {snippet(text, PAGE_SECTION_SAMPLE_MAX_CHARS)!r}')
                continue
            removed.append({'what': f'section {sig!r}', 'chars': len(text)})
            block.decompose()
    return removed


def apply_cached_section_decisions(soup: BeautifulSoup) -> list[dict]:
    '''decide_unknown_blocks without the model, for replaying saved pages: a block is removed only on
    a cached `remove` verdict and only without pay wording; an unseen one is kept.'''
    main = soup.find('main')
    decisions = load_section_decisions() or {}
    removed = []
    for block in unknown_blocks(main) if main is not None else []:
        sig = block_signature(block)
        text = norm(block.get_text(' '))
        if (decisions.get(sig) or {}).get('decision') == 'remove' and not mentions_pay(text):
            removed.append({'what': f'section {sig!r}', 'chars': len(text)})
            block.decompose()
    return removed


def page_text(soup: BeautifulSoup) -> str:
    '''The visible text of <main>, one non-empty line per line.'''
    root = soup.find('main') or soup.body or soup
    lines = (norm(line) for line in root.get_text('\n').splitlines())
    return '\n'.join(line for line in lines if line)


# --- Reading a page ----------------------------------------------------------------------------------

BrowserCall = Callable[[str, dict], Awaitable[str]]


async def _capture_dom(call: BrowserCall, what: str) -> dict:
    '''One read-only serialization of the DOM. Raises with detail when the result is unusable.'''
    raw = await call('browser_evaluate', {'function': LINKEDIN_PAGE_CAPTURE_JS})
    result = parse_evaluate_result(raw)
    if not result or not isinstance(result.get('html'), str):
        raise RuntimeError(f'{what}: page capture returned no html ({len(raw)} chars of tool output)')
    utf16_units = len(result['html'].encode('utf-16-le')) // 2
    if utf16_units != result.get('chars'):
        raise RuntimeError(
            f'{what}: page capture arrived with {utf16_units} UTF-16 units but the page sent '
            f'{result.get("chars")} — it was altered in transit')
    return result


async def _read_snapshot(candidate: dict, call: BrowserCall, reason: str) -> JobPage:
    '''The pre-2026-09-24 path: the a11y snapshot, whitespace-collapsed, middle-cut to budget.'''
    logger.warning(f"Job page {candidate.get('job_id')}: reading the accessibility snapshot instead — {reason}")
    snapshot = normalize_whitespace(await call('browser_snapshot', {}))
    budgeted = truncate_reported_middle(
        snapshot, EXTRACTOR_SNAPSHOT_MAX_CHARS, f'page snapshot for {candidate_reference(candidate)}')
    tools_generic.save_raw_posting(candidate, snapshot, 'snapshot', len(budgeted))
    return JobPage(text=budgeted, source='snapshot')


async def browse_page(call: BrowserCall, what: str) -> None:
    '''Stay on the open page a randomised time, scrolling it in a few randomised steps.

    Called after the capture, so it changes what LinkedIn sees and not what the extractor reads:
    a page left a fixed 3 s after load, never scrolled, is a robotic signature (2026-11-04). A
    failed scroll is logged and the stay continues without scrolling; it never fails the read.
    '''
    dwell = random.uniform(*preferences.stage2_page_dwell_seconds())
    steps = random.randint(*preferences.stage2_page_scroll_steps())
    weights = [random.random() + PAUSE_WEIGHT_FLOOR for _ in range(steps + 1)]
    pauses = [dwell * w / sum(weights) for w in weights]
    logger.debug(f'Staying {dwell:.1f}s on {what}, scrolling {steps} time(s)')
    scrolling = True
    for pause in pauses[:-1]:
        await asyncio.sleep(pause)
        if not scrolling:
            continue
        try:
            await call('browser_evaluate', {'function': LINKEDIN_PAGE_SCROLL_JS})
        except Exception as ex:
            logger.warning(f'Scrolling {what} failed, staying on the page without scrolling: '
                           f'{unwrap_exception(ex)}')
            scrolling = False
    await asyncio.sleep(pauses[-1])


async def read_job_page(candidate: dict, call: BrowserCall, stage_stats: dict | None = None) -> JobPage:
    '''Navigate to the posting and return the text the extractor should read.

    Falls back to the snapshot path, with a WARNING, when the capture fails or the description
    is not on the page — a markup change must degrade to the old behaviour, never to no page.
    '''
    job_id = str(candidate.get('job_id') or '')
    await call('browser_navigate', {'url': candidate['url']})
    capture: dict | None = None
    soup: BeautifulSoup | None = None
    for attempt in range(LINKEDIN_PAGE_CAPTURE_RETRIES + 1):
        await call('browser_wait_for', {'time': EXTRACT_PAGE_RENDER_WAIT_SECONDS})
        try:
            capture = await _capture_dom(call, candidate_reference(candidate))
        except Exception as ex:
            return await _read_snapshot(candidate, call, f'the DOM capture failed: {type(ex).__name__}: {ex}')
        soup = BeautifulSoup(capture['html'], 'lxml')
        if soup.find(id=_ABOUT_JOB_ID_RE) is not None:
            break
        logger.info(f'Job page {candidate_reference(candidate)}: no description yet (attempt {attempt + 1}), waiting again')
    else:
        return await _read_snapshot(candidate, call, 'the page has no JobDetails_AboutTheJob_ section')
    await browse_page(call, f'job page {candidate_reference(candidate)}')

    company_slug = posting_company_slug(soup)
    header = header_card(soup)
    if not header.title:
        logger.info(f'Job page {candidate_reference(candidate)}: the header card could not be read (title, company, posted age, badges '
                    'and the location-mismatch check fall back to the search card or the extractor)')
    js_counts = strip_js(soup)
    company = posting_company(soup) or str(candidate.get('company') or '') or None
    html_path = raw_html_path(candidate)
    asset_counts = localize_assets(soup, company, html_path)
    archive_meta = {
        'url': str(candidate.get('url') or ''), 'job_id': job_id, 'company': company or '',
        'captured': datetime.now().isoformat(timespec='seconds'), 'dom_chars': len(capture['html']),
    }
    save_raw_html(candidate, soup, archive_meta)

    removed = remove_known_clutter(soup) + remove_expand_button(soup)
    removed += await decide_unknown_blocks(soup, candidate, stage_stats)
    text = page_text(soup)
    markdown = minimal_archive.to_markdown(soup.find('main') or soup.body or soup)
    tools_generic.save_raw_posting(candidate, markdown, 'dom', len(markdown))
    # Last: the minimal archive consumes the de-cluttered soup.
    await minimal_archive.save_minimal_archive(soup, html_path, archive_meta, removed)
    removed_summary = ', '.join(f"{r['what']} ({r['chars']})" for r in removed) or 'nothing'
    # The block list, inline-script count and logo reuse are the same on every page, so INFO
    # carries totals and only what is unusual; DEBUG carries the rest.
    unusual = ''
    if any(js_counts.get(key) for key in _UNUSUAL_JS_KEYS):
        unusual += f'; JS {js_counts}'
    if any(asset_counts.get(key) for key in _UNUSUAL_ASSET_KEYS):
        unusual += f'; assets {asset_counts}'
    # Routine success is DEBUG: the Extract line already gives the page's size.
    logger.log(
        logging.INFO if unusual or not removed else logging.DEBUG,
        f"Job page {candidate_reference(candidate)}: DOM {len(capture['html']):,} chars → {len(text):,} chars of text; "
        f"removed {len(removed)} block(s) ({sum(r['chars'] for r in removed):,} chars){unusual}"
    )
    logger.debug(f'Job page {candidate_reference(candidate)}: removed {removed_summary}; JS {js_counts}; assets {asset_counts}')
    return JobPage(text=text, source='dom', removed=removed, company_slug=company_slug,
                   listed_location=header.location, header=header, posting_company=company or '', dom_chars=len(capture['html']),
                   removed_chars=sum(r['chars'] for r in removed), markdown=markdown)


def visible_block_signature(soup: BeautifulSoup) -> str:
    """The UI_BLOCK_SIGNATURES phrase in the page's VISIBLE text, or ''.

    Never the raw HTML: a healthy About page carries 'captcha' and 'security verification' in its
    inline scripts (both 2026-10-19 captures did), which would read as a block on every visit.
    """
    return visible_block_match(soup)[0]


def visible_block_match(soup: BeautifulSoup) -> tuple[str, str]:
    """(phrase, the visible text around it) for the first UI_BLOCK_SIGNATURES phrase, or ('', '').

    The context is what tells a real challenge page from a phrase that merely occurs on a healthy
    one: on 2026-11-04 an About page read as "you have been blocked", Stage 2 stopped, and the
    same page loaded normally in the user's own browser an hour later, with nothing kept to say
    which it had been.
    """
    visible = BeautifulSoup(str(soup), 'lxml')
    for tag in visible.find_all(_NON_CONTENT_TAGS):
        tag.decompose()
    text = norm(visible.get_text(' '))
    lowered = text.lower()
    for phrase in UI_BLOCK_SIGNATURES:
        at = lowered.find(phrase)
        if at >= 0:
            start = max(0, at - BLOCK_CONTEXT_CHARS)
            end = at + len(phrase) + BLOCK_CONTEXT_CHARS
            context = (('…' if start else '') + text[start:end] + ('…' if end < len(text) else ''))
            return phrase, context
    return '', ''


def _about_page_name(soup: BeautifulSoup) -> str:
    """The company's name: the title reads 'X: About | LinkedIn' since LinkedIn dropped the <h1>."""
    title = norm(soup.title.get_text(' ')) if soup.title is not None else ''
    if m := _ABOUT_TITLE_RE.match(title):
        return m.group('name')
    heading = soup.find('h1')
    return norm(heading.get_text(' ')) if heading is not None else ''


def _block_after_label(soup: BeautifulSoup, label: str) -> Tag | None:
    """The element following a label, however deep the label's wrappers go; None when absent.

    Matched on the label's text alone: `<dt>Website</dt><dd>` until 2026-10-29, then
    `<div><p>Website</p></div><div>`, and the hashed classes between them mean nothing.
    """
    found = soup.find(string=lambda text: norm(text) == label)
    for ancestor in (found.parents if found is not None else ()):
        if sibling := ancestor.find_next_sibling(True):
            return sibling
    return None


def _unwrap_linkedin_redirect(href: str) -> str:
    """The real target of LinkedIn's /safety/go/?url=... outbound link; any other href unchanged."""
    parsed = urlparse(href)
    if parsed.path.startswith(_LINKEDIN_REDIRECT_PATH):
        return parse_qs(parsed.query).get('url', [''])[0]
    return href


def parse_company_about(soup: BeautifulSoup, slug: str) -> CompanyAbout:
    """The name, Website and Parent an About page states. Raises when the page is not one.

    Website is the link after the label "Website". Parent is the "Affiliated pages" entry whose
    last line reads "Parent"; its link gives the parent's own slug.
    """
    name = _about_page_name(soup)
    if not name:
        title = norm(soup.title.get_text(' ')) if soup.title is not None else ''
        raise NotAnAboutPageError(f'LinkedIn company {slug}: neither the title ({title!r}) nor an <h1> names a '
                                  f'company, so it is not an About page (a login wall or an error page?)')
    about = CompanyAbout(slug=slug, name=name)
    website_block = _block_after_label(soup, _ABOUT_WEBSITE_LABEL)
    link = website_block.find('a', href=True) if website_block is not None else None
    if link is not None:
        target = _unwrap_linkedin_redirect(str(link['href']))
        if target.startswith(('http://', 'https://')):
            about.website = target
    affiliated = _block_after_label(soup, _ABOUT_AFFILIATED_HEADING)
    for link in (affiliated.find_all('a', href=True) if affiliated is not None else []):
        lines = [norm(line) for line in link.stripped_strings]
        m = _COMPANY_SLUG_RE.search(str(link['href']))
        if m and len(lines) > 1 and lines[-1] == _ABOUT_PARENT_RELATION:
            about.parent_name, about.parent_slug = lines[0], m.group('slug')
            break
    return about


def _keep_unreadable_about_page(slug: str, html: str, suffix: str = '') -> str:
    '''Save the page that failed to parse or read as a block; returns where it went, for the error message.'''
    path = COMPANY_ABOUT_FAILURES_DIR / f'{slug}-{date.today().isoformat()}{suffix}.html'
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding='utf-8')
    except OSError as ex:
        logger.warning(f'Could not keep the unreadable About page of {slug} at {path}: {type(ex).__name__}: {ex}')
        return f'not saved ({type(ex).__name__}: {ex})'
    return f'saved at {path}'


async def read_company_about(slug: str, call: BrowserCall) -> CompanyAbout:
    """Navigate to a company's About page and read it with one read-only DOM capture.

    Raises LinkedInBlockedError on a challenge page, and NotAnAboutPageError when the page is not
    an About page; the caller falls back to the model for the latter and stops for the former. The
    page is kept in COMPANY_ABOUT_FAILURES_DIR, since nothing else shows what it was.
    """
    url = LINKEDIN_COMPANY_ABOUT_URL.format(slug=slug)
    await call('browser_navigate', {'url': url})
    await call('browser_wait_for', {'time': COMPANY_ABOUT_PAGE_RENDER_WAIT_SECONDS})
    html = (await _capture_dom(call, f'company {slug}'))['html']
    soup = BeautifulSoup(html, 'lxml')
    blocked, context = visible_block_match(soup)
    if blocked:
        kept = _keep_unreadable_about_page(slug, html, suffix=BLOCKED_PAGE_SUFFIX)
        raise LinkedInBlockedError(
            f'LinkedIn company About page {url} shows "{blocked}" in: {context!r}; page {kept}')
    await browse_page(call, f'the About page of {slug}')
    try:
        return parse_company_about(soup, slug)
    except NotAnAboutPageError as ex:
        raise NotAnAboutPageError(f'{ex}; {url}, {len(html)} chars, {_keep_unreadable_about_page(slug, html)}') from ex


_PDF_FURNITURE_LINE_RE = re.compile('|'.join(f'(?:{p})' for p in LINKEDIN_PDF_FURNITURE_LINE_PATTERNS))


def strip_saved_page_furniture(pages: list[str]) -> list[str]:
    """Drop whole lines of LinkedIn UI from a SAVED job page's per-page text; keep everything else.

    For the applied-job PDFs (reference jobs), not live pages, which read_job_page cleans at the
    DOM. Only lines matching LINKEDIN_PDF_FURNITURE_LINE_PATTERNS in full are dropped; nothing is
    cut by position, because the PDF text is two-column and interleaved (see
    REFERENCE_JOB_PROMPT_MAX_CHARS). Pages left empty are dropped.
    """
    kept = (
        '\n'.join(line for line in page.split('\n') if not _PDF_FURNITURE_LINE_RE.fullmatch(line.strip()))
        for page in pages
    )
    return [page for page in kept if page.strip()]
