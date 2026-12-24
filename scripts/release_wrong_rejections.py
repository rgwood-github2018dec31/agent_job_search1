'''Release of jobs a hard rule rejected wrongly, once the rule is fixed.

Two rules are checked, each with its current code:
- sponsorship (`agent.sponsorship_rejected`): until 2026-10-27 "no sponsorship" rejected a posting in any
  country, and until 2026-12-24 "anywhere in Canada or the United States" was rejected for naming the US;
- posting language (`agent.correct_posting_language`): until 2026-12-24 an English posting under LinkedIn
  labels in another language was rejected as written in that language.
Each such job has a processed record, so every later run deduped it away.

A job qualifies when its saved posting is an auto-reject by one of these rules, saved within
JOB_STALE_AGE_DAYS, and the fixed rule now passes it (another rule may still reject it). Releasing
it moves its processed record(s) and the saved auto-reject posting to run_dir/_pending_delete/. The next
run rates it, and notifies it if it rates high enough, when a search lists it again; `--write-ids`
writes the jobs as a `--job-ids` file, to rate them now without waiting for that.

Usage:
    uv run python scripts/release_wrong_rejections.py                 # dry run: list them
    uv run python scripts/release_wrong_rejections.py --write-ids run_dir/wrong_rejections.tsv
    uv run python scripts/release_wrong_rejections.py --apply         # release them
'''

import argparse
import logging
import re
import shutil
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import agentic_job_search.tools_generic as tools
from agentic_job_search.agent import correct_posting_language, foreign_posting_language, sponsorship_rejected
from agentic_job_search.config import JOB_STALE_AGE_DAYS

logger = logging.getLogger('release_wrong_rejections')

SPONSORSHIP_REJECTION_GLOB = 'saved_jobs-*/job_posting-*-auto_rejected_job_without_explicit_visa_sponsorship-*.md'
LANGUAGE_REJECTION_GLOB = 'saved_jobs-*/job_posting-*-auto_rejected_posting_written_in_an_unsupported_language_*.md'
SAVED_NAME_RE = re.compile(r'job_posting-(?P<job_id>\d+)-rating_\d+-(?P<company>[^-]+)-')
SAVED_DIR_DATE_FORMAT = '%Y%b%d'
FIELD_RE = r'^{name}: (?P<value>.*)$'


def _field(text: str, name: str) -> str:
    match = re.search(FIELD_RE.format(name=re.escape(name)), text, re.MULTILINE)
    return match['value'].strip() if match else ''


def _sponsorship_still_rejects(text: str) -> bool:
    return sponsorship_rejected(_field(text, 'Location'), text)


def _language_still_rejects(text: str) -> bool:
    # The saved posting is header lines, a blank line, then the description.
    description = text.strip().partition('\n\n')[2]
    extract = {'posting_language': _field(text, 'Posting written in'), 'description': description}
    correct_posting_language(extract, _field(text, 'Company'))
    return bool(foreign_posting_language(extract))


RULES = {SPONSORSHIP_REJECTION_GLOB: _sponsorship_still_rejects, LANGUAGE_REJECTION_GLOB: _language_still_rejects}


def find_wrong_rejections(run_dir: Path) -> list[dict]:
    '''Recent auto-rejects that the fixed rules would let through, with a processed record.'''
    return [job for glob, still_rejects in RULES.items() for job in _wrong_rejections_by(run_dir, glob, still_rejects)]


def _wrong_rejections_by(run_dir: Path, glob: str, still_rejects: Callable[[str], bool]) -> list[dict]:
    oldest = date.today() - timedelta(days=JOB_STALE_AGE_DAYS)
    jobs = []
    for posting in sorted(run_dir.glob(glob)):
        saved_on = datetime.strptime(posting.parent.name.removeprefix('saved_jobs-'), SAVED_DIR_DATE_FORMAT).date()
        if saved_on < oldest:
            continue
        if not (name := SAVED_NAME_RE.match(posting.name)):
            raise ValueError(f'Cannot read the job id from saved posting name {posting.name!r} ({posting})')
        # The auto-reject heading itself says 'sponsorship', which would hide a posting that never does.
        text = posting.read_text(encoding='utf-8').partition('\n')[2]
        location = _field(text, 'Location')
        if still_rejects(text):
            logger.info(f"still rejected by the fixed rule: {name['job_id']} {name['company']} ({location})")
            continue
        records = list((run_dir / 'processed_jobs').glob(f"job_posting-linkedin-{name['job_id']}-*.yaml"))
        if not records:
            logger.info(f"no processed record, nothing to release: {name['job_id']} {name['company']}")
            continue
        jobs.append({
            'job_id': name['job_id'], 'company': _field(text, 'Company') or name['company'],
            'title': _field(text, 'Title'), 'location': location, 'saved_on': saved_on,
            'posting': posting, 'records': records,
        })
    return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--apply', action='store_true', help='release the jobs (default: list them only)')
    parser.add_argument('--write-ids', type=Path, metavar='FILE', help='write the jobs as a --job-ids file')
    args = parser.parse_args()

    jobs = find_wrong_rejections(tools.RUN_DIR)
    for job in jobs:
        logger.info(f"wrongly rejected: {job['job_id']}  {job['company']} — {job['title']}  "
                    f"({job['location']}; saved {job['saved_on']})")
    logger.info(f'{len(jobs)} wrongly rejected job(s) within JOB_STALE_AGE_DAYS')

    if args.write_ids:
        args.write_ids.write_text(
            ''.join(f"{j['job_id']}\t{j['title']}\t{j['company']}\n" for j in jobs), encoding='utf-8')
        logger.info(f'Wrote {args.write_ids}')
    if not args.apply:
        logger.info('Dry run: nothing released (pass --apply)')
        return

    backup_dir = tools.RUN_DIR / '_pending_delete' / f"wrong_rejections-{datetime.now().strftime('%Y%b%d')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        for path in [*job['records'], job['posting']]:
            shutil.move(path, backup_dir / path.name)
        logger.info(f"{job['job_id']} {job['company']}: released for the next run")
    logger.info(f'Processed records and saved auto-rejects moved to {backup_dir}')


if __name__ == '__main__':
    main()
