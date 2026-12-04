"""Replay every saved salary string through the old and the strict salary grammar. Free, no model calls.

Why this is a tracked script
----------------------------
On 2026-12-04 Classify Salary moved from rules that read a figure ANYWHERE in the string to a
strict grammar that reads only a string all of which fits a known shape, with everything else
sent to the model. Any string both versions answer, but differently, is either a bug in the new
grammar or a misreading the old rules made, and each one must be looked at by a person. This
script lists them, plus how many strings the grammar reads, how many go to the model, and how many
take their currency from the posting location.

Usage:
    uv run python scripts/replay_salary_strict.py                 # old = the committed HEAD
    uv run python scripts/replay_salary_strict.py --old-rev 6785cb8

Reads `run_dir/saved_jobs-*/*.md` (each posting's `Salary:` and `Location:` lines) and the location
cache, read-only. Writes `run_dir/replays/salary-strict-{timestamp}.md`.
"""

import argparse
import logging
import re
import subprocess
import sys
import types
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from agentic_job_search import location, salary
from agentic_job_search.preferences import RUN_DIR

logger = logging.getLogger('replay_salary_strict')

REPO_ROOT = Path(__file__).parent.parent
SALARY_MODULE_PATH = 'src/agentic_job_search/salary.py'
REPORT_DIR = RUN_DIR / 'replays'
# `[ \t]*`, never `\s*`: an empty field must not swallow the next line (backtest_location_gate.py).
SALARY_LINE_RE = re.compile(r'^Salary:[ \t]*(\S.*)$', re.MULTILINE)
LOCATION_LINE_RE = re.compile(r'^Location:[ \t]*(\S.*)$', re.MULTILINE)
READING_FIELDS = ('kind', 'minimum', 'maximum', 'currency', 'period')


def load_old_salary_module(rev: str) -> types.ModuleType:
    '''The salary module as committed at `rev`, imported under another name.'''
    try:
        source = subprocess.run(['git', 'show', f'{rev}:{SALARY_MODULE_PATH}'], cwd=REPO_ROOT, check=True,
                                capture_output=True, text=True).stdout
    except subprocess.CalledProcessError as ex:
        raise RuntimeError(f'git show {rev}:{SALARY_MODULE_PATH} failed ({ex.returncode}): {ex.stderr}') from ex
    module = types.ModuleType('salary_old')
    module.__file__ = f'{rev}:{SALARY_MODULE_PATH}'
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


def saved_salaries() -> dict[str, str]:
    '''Every distinct `Salary:` line of the saved postings, with the `Location:` of its first posting.'''
    found: dict[str, str] = {}
    for path in sorted(RUN_DIR.glob('saved_jobs-*/*.md')):
        try:
            text = path.read_text(encoding='utf-8')
        except OSError as ex:
            logger.warning(f'Skipping {path}: {type(ex).__name__}: {ex}')
            continue
        if not (match := SALARY_LINE_RE.search(text)):
            continue
        location_match = LOCATION_LINE_RE.search(text)
        found.setdefault(match.group(1).strip(), location_match.group(1).strip() if location_match else '')
    return found


def cached_countries(location_text: str) -> list[str]:
    """The location cache's countries for this string, or [] when it was never classified."""
    entry = location._load_cache().get(location.cache_key(location_text)) or {}
    return list(entry.get('countries') or [])


def new_reading(text: str, location_text: str) -> tuple[dict, str]:
    """(the strict reading with the location rule applied, 'strict'|'location'|'escalated')."""
    facts = salary.classify_salary(text)
    if facts['kind'] == 'unclassified':
        return facts, 'escalated'
    if facts['kind'] == salary.SALARY_KIND_ABSENT or facts['currency']:
        return facts, 'strict'
    currency, _ = salary.currency_for_location(cached_countries(location_text), location_text)
    sign = salary.bare_currency_sign(text)
    fits = currency and (sign != '$' or currency in salary.DOLLAR_SIGN_CURRENCIES) and (
        sign != 'kr' or currency in salary.KRONA_SIGN_CURRENCIES)
    if fits:
        return dict(facts, currency=currency), 'location'
    return facts, 'escalated'


def compare(old_module: types.ModuleType) -> str:
    salaries = saved_salaries()
    outcomes: Counter = Counter()
    disagreements, escalated_old_read, location_examples = [], [], []
    for text, location_text in salaries.items():
        old = old_module.classify_salary(text)
        new, outcome = new_reading(text, location_text)
        outcomes[outcome] += 1
        if outcome == 'escalated':
            if old['kind'] != 'unclassified':
                escalated_old_read.append((text, old))
            continue
        if outcome == 'location':
            location_examples.append((text, location_text, new['currency']))
        differs = [f for f in READING_FIELDS
                   if old[f] != new[f] and not (f == 'currency' and outcome == 'location' and not old[f])]
        if differs:
            disagreements.append((text, differs, old, new))

    total = len(salaries)
    lines = [f'# Salary strict-grammar replay — {datetime.now():%Y-%m-%d %H:%M}', '',
             f'{total} distinct `Salary:` strings from `saved_jobs-*`.', '',
             '| outcome | strings | share |', '|---|---|---|']
    for outcome in ('strict', 'location', 'escalated'):
        lines.append(f'| {outcome} | {outcomes[outcome]} | {outcomes[outcome] / total:.0%} |' if total else f'| {outcome} | 0 | - |')
    lines += ['', f'## Both answer, differently ({len(disagreements)}) — review each', '',
              '| string | fields | old | new |', '|---|---|---|---|']
    for text, differs, old, new in disagreements:
        lines.append(f'| {text} | {", ".join(differs)} | '
                     f'{"; ".join(f"{f}={old[f]!r}" for f in differs)} | {"; ".join(f"{f}={new[f]!r}" for f in differs)} |')
    lines += ['', f'## Currency from the posting location ({len(location_examples)})', '',
              '| string | location | currency |', '|---|---|---|']
    lines += [f'| {t} | {loc} | {cur} |' for t, loc, cur in location_examples]
    lines += ['', f'## Escalated, though the old rules read them ({len(escalated_old_read)})', '',
              'The model reads these now (once each, cached). Listed so a common shape the grammar should '
              'learn stands out.', '', '| string | old reading |', '|---|---|']
    lines += [f'| {t} | {old["kind"]} {old["minimum"]}–{old["maximum"]} {old["currency"]} {old["period"]} |'
              for t, old in escalated_old_read]
    return '\n'.join(lines) + '\n'


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname).1s %(name)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--old-rev', default='HEAD', help='git revision of the old salary.py (default HEAD)')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR, help=f'where to write the report (default {REPORT_DIR})')
    args = parser.parse_args()
    report = compare(load_old_salary_module(args.old_rev))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    path = args.report_dir / f'salary-strict-{datetime.now():%Y%m%d-%H%M%S}.md'
    path.write_text(report, encoding='utf-8')
    logger.info(f'Salary replay report written to {path}')


if __name__ == '__main__':
    main()
