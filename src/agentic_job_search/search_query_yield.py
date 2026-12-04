'''Search Query Yield: how much each Stage 1a query added that no earlier query of its run had.

Over 2026-11-20..12-04 the first query of a run ("Principal AI Engineer") listed 50 of 50 cards new
to the run, while "Staff AI Engineer", "Senior AI Engineer" and "AI Architect" mostly listed the same
LinkedIn page 1 again (typically 6-15 of 50 new). A seniority variant of one title does not search
anything new. This module keeps that measurement per query across runs in
`run_dir/search_query_yield.yaml` (hand-readable, rewritten by each run), and names the queries
whose recent share stays low, so Stage 1a can be told to choose something else. The cut-off is
decided in code (`SEARCH_QUERY_LOW_YIELD_SHARE`); the model only chooses the replacement.
'''

import logging
from datetime import date
from typing import Any

from agentic_job_search import cache_io
from agentic_job_search.config import (
    SEARCH_QUERY_LOW_YIELD_SHARE,
    SEARCH_QUERY_YIELD_HISTORY_RUNS,
    SEARCH_QUERY_YIELD_MIN_RUNS,
)
from agentic_job_search.preferences import RUN_DIR

logger = logging.getLogger(__name__)

SEARCH_QUERY_YIELD_PATH = RUN_DIR / 'search_query_yield.yaml'


def record_run(per_query: dict[str, tuple[int, int, int]], today: date | None = None) -> None:
    """Add this run's yield: {query: (listings checked, new to the run, new to the pipeline)}.

    One entry per query and day (a query searched again the same day, as on a remote re-run, is
    replaced); the newest SEARCH_QUERY_YIELD_HISTORY_RUNS are kept. A file that cannot be written
    costs the measurement, never the run (cache_io logs it).
    """
    if not per_query:
        return
    day = (today or date.today()).isoformat()
    history = cache_io.load(SEARCH_QUERY_YIELD_PATH, 'search query yield')
    for query, (checked, new_to_run, new_to_pipeline) in per_query.items():
        runs = [r for r in history.get(query) or [] if isinstance(r, dict) and r.get('date') != day]
        runs.append({'date': day, 'checked': checked, 'new_to_run': new_to_run, 'new_to_pipeline': new_to_pipeline})
        history[query] = runs[-SEARCH_QUERY_YIELD_HISTORY_RUNS:]
    cache_io.save(SEARCH_QUERY_YIELD_PATH, history, 'search query yield')


def new_to_run_share(runs: list[dict[str, Any]]) -> float | None:
    '''Listings new to the run over listings checked, across `runs`; None with nothing checked.'''
    checked = sum(int(r.get('checked') or 0) for r in runs)
    return sum(int(r.get('new_to_run') or 0) for r in runs) / checked if checked else None


def low_yield_queries() -> dict[str, float]:
    '''{query: its new-to-run share} for every query of at least SEARCH_QUERY_YIELD_MIN_RUNS recent
    runs whose share is below SEARCH_QUERY_LOW_YIELD_SHARE, lowest first.'''
    history = cache_io.load(SEARCH_QUERY_YIELD_PATH, 'search query yield')
    low = {}
    for query, runs in history.items():
        runs = [r for r in runs or [] if isinstance(r, dict)]
        if len(runs) < SEARCH_QUERY_YIELD_MIN_RUNS:
            continue
        share = new_to_run_share(runs)
        if share is not None and share < SEARCH_QUERY_LOW_YIELD_SHARE:
            low[query] = share
    return dict(sorted(low.items(), key=lambda item: item[1]))


def previous_share(query: str, today: date | None = None) -> float | None:
    """The query's new-to-run share over its recorded runs before today; None without one."""
    day = (today or date.today()).isoformat()
    history = cache_io.load(SEARCH_QUERY_YIELD_PATH, 'search query yield')
    runs = [r for r in history.get(query) or [] if isinstance(r, dict) and r.get('date') != day]
    return new_to_run_share(runs)
