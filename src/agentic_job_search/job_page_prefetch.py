'''Read Job Pages Ahead: Stage 2's job pages are read while Stage 1b is still searching.

A page read can be slow for reasons that have nothing to do with the job: the signed-out reader
waits about a minute between requests (linkedin_signed_out's pacer), and Exa often has no content
on its first try and serves the page minutes later. On 2026-11-07, 19 Exa retries took about 10 of
Stage 2's 29 minutes. Stage 1b searches for about 25 minutes, so reading each page as soon as
Stage 1b queues its job moves that wait out of Stage 2 entirely.

Each reader brings its own policy. The signed-out reader scrapes LinkedIn from this machine, so it
reads one page at a time (a burst risks a ban). Exa fetches from its own servers: its pages are
asked for several at once, and a page Exa has no content for yet is parked and asked again after
JOB_PAGE_PREFETCH_RETRY_DELAYS_SECONDS while the others are read (2026-12-09).

The prefetcher only reads. What the page is turned into, and what is recorded in the job's trace,
is decided in Stage 2 when it takes the result, because the job trace only exists from then on.
'''
import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import Generic, TypeVar

from agentic_job_search.config import JOB_PAGE_PREFETCH_POLL_SECONDS
from agentic_job_search.job_reference import JOB_REFERENCE_DEFAULT_SITE, job_reference
from agentic_job_search.linkedin_page import LinkedInBlockedError

logger = logging.getLogger(__name__)

PageT = TypeVar('PageT')


class JobPagePrefetcher(Generic[PageT]):
    '''Reads queued jobs' pages with `reader`, from the moment Stage 1b queues them.

    `candidates` returns the run's live candidate list; pages are read in its order, except that a
    page Stage 2 is waiting for goes first. At most `concurrency` reads run at once. Each result, a
    page or the read's exception, is handed to Stage 2 once: asking for the same job again (Stage 2's
    second read of a failed page) reads it again. A LinkedInBlockedError stops all reading: it is
    raised for that job and for every job asked for after it, and nothing is read again.

    A read whose exception `not_ready` accepts is parked rather than failed, and read again after the
    next of `retry_delays` (at most `waiting_retry_delay` once Stage 2 is waiting for that job, and at
    once when Stage 2 asks for a job that is parked). With the delays used up, the exception is
    handed to Stage 2 like any other.
    '''

    def __init__(self, candidates: Callable[[], list[dict]], reader: Callable[[dict], Awaitable[PageT]],
                 label: str, concurrency: int = 1,
                 not_ready: Callable[[BaseException], bool] | None = None,
                 retry_delays: Sequence[float] = (), waiting_retry_delay: float = 0) -> None:
        if concurrency < 1:
            raise ValueError(f'{label} prefetch: concurrency must be at least 1, got {concurrency}')
        self._candidates = candidates
        self._reader = reader
        self._label = label                              # names the reader in log lines and errors
        self.site = JOB_REFERENCE_DEFAULT_SITE           # the job pages read are this source's
        self.concurrency = concurrency
        self._not_ready = not_ready
        self.retry_delays = tuple(retry_delays)
        self._waiting_retry_delay = waiting_retry_delay
        self._results: dict[str, asyncio.Future] = {}    # read or being read, not yet handed over
        self._reading: set[str] = set()                  # a read has started; its result is not yet handed over
        self._waiting: list[str] = []                    # asked for by Stage 2, not yet handed over
        self._handed_over: set[str] = set()              # read again only when asked for again
        self._parked: dict[str, datetime] = {}           # not ready yet: read again from this time on
        self._retries: dict[str, int] = {}               # times a job was parked
        self._served_first = 0                           # reads that got the page on the first try
        self._served_after_park = 0                      # reads that got it after one or more parks
        self._never_ready: set[str] = set()              # jobs still not ready after the last delay
        self._in_flight: set[asyncio.Task] = set()
        self._blocked: LinkedInBlockedError | None = None
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f'{self._label} job page prefetch')

    async def stop(self) -> None:
        '''Stop reading. Pages read but never asked for, and the parking counts, are reported.'''
        tasks = [t for t in (self._task, *self._in_flight) if t is not None and not t.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        unused = [job_id for job_id, fut in self._results.items()
                  if fut.done() and not fut.cancelled() and job_id not in self._waiting]
        for job_id in unused:
            if (ex := self._results[job_id].exception()) is not None:
                logger.info(f'{self._label} prefetch: {job_reference(self.site, job_id)} was never reached in Stage 2; its read had '
                            f'failed: {type(ex).__name__}: {ex}')
        if unused:
            logger.info(f'{self._label} prefetch: {len(unused)} page(s) read but never reached in Stage 2')
        if self._retries:
            logger.info(f'{self._label} prefetch: {self._served_first} page(s) served on the first try, '
                        f'{self._served_after_park} after waiting for them ({len(self._retries)} job(s) '
                        f'parked), {len(self._never_ready)} never ready, {len(self._parked)} still parked at stop')

    def _future(self, job_id: str) -> asyncio.Future:
        return self._results.setdefault(job_id, asyncio.get_running_loop().create_future())

    def _due(self, job_id: str) -> bool:
        return job_id not in self._parked or datetime.now() >= self._parked[job_id]

    def _next(self) -> dict | None:
        by_id = {str(c.get('job_id')): c for c in self._candidates()}
        for job_id in self._waiting:
            if job_id in by_id and job_id not in self._reading and self._due(job_id):
                return by_id[job_id]
        for job_id, candidate in by_id.items():
            if job_id not in self._reading and job_id not in self._handed_over and self._due(job_id):
                return candidate
        return None

    async def _run(self) -> None:
        while self._blocked is None:
            while len(self._in_flight) < self.concurrency and (candidate := self._next()) is not None:
                job_id = str(candidate.get('job_id'))
                self._reading.add(job_id)
                task = asyncio.create_task(self._read(job_id, candidate), name=f'{self._label} read of {job_reference(self.site, job_id)}')
                self._in_flight.add(task)
                task.add_done_callback(self._in_flight.discard)
            if self._in_flight:
                await asyncio.wait(self._in_flight, timeout=JOB_PAGE_PREFETCH_POLL_SECONDS,
                                   return_when=asyncio.FIRST_COMPLETED)
            else:
                await asyncio.sleep(JOB_PAGE_PREFETCH_POLL_SECONDS)
        logger.error(f'{self._label} prefetch stopped, no further reads this run: {self._blocked}')

    async def _read(self, job_id: str, candidate: dict) -> None:
        '''One read of one job; its result goes to the job's future, or the job is parked.'''
        future = self._future(job_id)
        try:
            page = await self._reader(candidate)
        except LinkedInBlockedError as ex:
            self._blocked = ex
            future.set_exception(ex)
        except Exception as ex:
            retries = self._retries.get(job_id, 0)
            if self._not_ready is not None and self._not_ready(ex):
                if retries < len(self.retry_delays):
                    self._park(job_id, retries, ex)
                    return
                self._never_ready.add(job_id)
            # Kept for Stage 2, which logs it with the job when it reaches the job (or stop() does).
            future.set_exception(ex)
        else:
            if self._retries.get(job_id):
                self._served_after_park += 1
                logger.info(f'{self._label} prefetch: {job_reference(self.site, job_id)} served after {self._retries[job_id]} wait(s)')
            else:
                self._served_first += 1
            future.set_result(page)
        self._parked.pop(job_id, None)

    def _park(self, job_id: str, retries: int, ex: Exception) -> None:
        delay = self.retry_delays[retries]
        if job_id in self._waiting:
            delay = min(delay, self._waiting_retry_delay)   # Stage 2 is waiting: do not hold it for minutes
        self._retries[job_id] = retries + 1
        self._parked[job_id] = datetime.now() + timedelta(seconds=delay)
        self._reading.discard(job_id)
        # The short reason when the reader gives one (2026-12-16: the whole OpenRouter reply made this a
        # 3,000-char INFO line, six times a run). The whole reply is logged if the job is never ready: Stage 2
        # warns with it when it reaches the job.
        reason = getattr(ex, 'reason', None) or f'{type(ex).__name__}: {ex}'
        logger.info(f'{self._label} prefetch: {job_reference(self.site, job_id)} not ready (wait {retries + 1} of '
                    f'{len(self.retry_delays)}), again after {self._parked[job_id]:%H:%M:%S}: {reason}')

    async def page(self, candidate: dict) -> PageT:
        '''The job's page, waiting for it to be read if it has not been yet. Raises the read's exception.'''
        job_id = str(candidate.get('job_id'))
        if job_id not in self._waiting:
            self._waiting.append(job_id)
        if job_id in self._parked:
            self._parked[job_id] = datetime.now()   # Stage 2 has reached it: read it now
        future = self._future(job_id)
        try:
            if not future.done():
                if self._blocked is not None:
                    raise LinkedInBlockedError(f'{job_reference(self.site, job_id)} not read: {self._label} reading stopped earlier '
                                               f'this run ({self._blocked})')
                if self._task is None or self._task.done():
                    raise RuntimeError(f'{job_reference(self.site, job_id)}: the {self._label} prefetch is not running '
                                       f'({self._task_state()})')
                await asyncio.wait({future, self._task}, return_when=asyncio.FIRST_COMPLETED)
                if not future.done():
                    if self._blocked is not None:
                        raise LinkedInBlockedError(f'{job_reference(self.site, job_id)} not read: {self._label} reading stopped '
                                                   f'({self._blocked})')
                    raise RuntimeError(f'{job_reference(self.site, job_id)}: the {self._label} prefetch ended before reading it '
                                       f'({self._task_state()})')
            return future.result()
        finally:
            if future.done():
                self._results.pop(job_id, None)
                self._reading.discard(job_id)
                self._waiting.remove(job_id)
                self._handed_over.add(job_id)

    def _task_state(self) -> str:
        if self._task is None:
            return 'never started'
        if self._task.cancelled():
            return 'cancelled'
        if self._task.done() and (ex := self._task.exception()) is not None:
            return f'{type(ex).__name__}: {ex}'
        return 'stopped'
