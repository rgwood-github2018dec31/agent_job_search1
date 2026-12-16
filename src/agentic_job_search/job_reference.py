'''Job Reference: how a log line names a job — its source, then its id(s): `linkedin:4500848539`.

One format everywhere (the user's rule, 2026-12-16), so every line says where the job description
came from and a grep for `linkedin:4500848539` finds every line about that job. Several ids of one
source share the prefix: `linkedin:4500848539,4500824788`.
'''
from collections.abc import Iterable, Mapping

# The source a job reference falls back to when a record carries no site; every job so far is LinkedIn's.
JOB_REFERENCE_DEFAULT_SITE = 'linkedin'


def job_reference(site: str | None, job_ids: str | int | Iterable[str | int]) -> str:
    '''`<site>:<id>[,<id>...]`, for one job id or several of the same source.'''
    if isinstance(job_ids, (str, int)):
        ids = [str(job_ids)]
    else:
        ids = [str(job_id) for job_id in job_ids]
    return f'{site or JOB_REFERENCE_DEFAULT_SITE}:{",".join(ids)}'


def candidate_reference(candidate: Mapping) -> str:
    '''The job reference of a candidate (or any record with `site` and `job_id`).'''
    return job_reference(candidate.get('site'), candidate.get('job_id') or '?')


def site_job_references(pairs: Iterable[tuple[str, str]]) -> str:
    '''Job references for (site, job_id) pairs, one group per site: `linkedin:1,2 indeed:3`.'''
    by_site: dict[str, list[str]] = {}
    for site, job_id in pairs:
        by_site.setdefault(site or JOB_REFERENCE_DEFAULT_SITE, []).append(str(job_id))
    return ' '.join(job_reference(site, ids) for site, ids in by_site.items())
