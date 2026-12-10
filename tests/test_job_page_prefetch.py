"""Read Job Pages Ahead (job_page_prefetch.JobPagePrefetcher): reads queued jobs' pages during Stage 1b."""
import asyncio

import pytest
from agentic_job_search import job_page_prefetch, linkedin_page


def _candidate(job_id):
    return {'site': 'linkedin', 'job_id': job_id, 'url': f'https://www.linkedin.com/jobs/view/{job_id}/'}


@pytest.fixture
def fake_reads(monkeypatch):
    '''A page reader: records the order of reads; `fail[job_id]` raises instead.'''
    order: list[str] = []
    fail: dict[str, Exception] = {}

    async def read(candidate):
        job_id = candidate['job_id']
        order.append(job_id)
        await asyncio.sleep(0)
        if job_id in fail:
            raise fail[job_id]
        return linkedin_page.JobPage(text=f'page {job_id}', source='test')

    monkeypatch.setattr(job_page_prefetch, 'JOB_PAGE_PREFETCH_POLL_SECONDS', 0)
    return read, order, fail


async def test_pages_are_read_ahead_in_queue_order_as_jobs_are_queued(fake_reads):
    read, order, _ = fake_reads
    queued = [_candidate('1')]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Signed-out')
    prefetcher.start()
    assert (await prefetcher.page(queued[0])).text == 'page 1'
    queued.append(_candidate('2'))   # queued later, while Stage 1b searches on
    assert (await prefetcher.page(queued[1])).text == 'page 2'
    await prefetcher.stop()
    assert order == ['1', '2']


async def test_a_failed_read_is_raised_for_its_job_only(fake_reads):
    read, _order, fail = fake_reads
    fail['1'] = ValueError('no title')
    queued = [_candidate('1'), _candidate('2')]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Signed-out')
    prefetcher.start()
    with pytest.raises(ValueError, match='no title'):
        await prefetcher.page(queued[0])
    assert (await prefetcher.page(queued[1])).text == 'page 2'
    await prefetcher.stop()


async def test_a_challenge_stops_all_reading_and_is_raised_for_every_later_job(fake_reads):
    read, order, fail = fake_reads
    fail['1'] = linkedin_page.LinkedInBlockedError('HTTP 429')
    queued = [_candidate('1'), _candidate('2'), _candidate('3')]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Signed-out')
    prefetcher.start()
    with pytest.raises(linkedin_page.LinkedInBlockedError, match='429'):
        await prefetcher.page(queued[0])
    with pytest.raises(linkedin_page.LinkedInBlockedError, match='stopped earlier'):
        await prefetcher.page(queued[2])
    await prefetcher.stop()
    assert order == ['1']   # nothing was requested after the challenge


async def test_a_job_asked_for_again_is_read_again(fake_reads):
    '''Stage 2 reads a failed page a second time (a7514cd): the prefetched failure must not come back.'''
    read, order, fail = fake_reads
    fail['1'] = ValueError('Exa had no content')
    queued = [_candidate('1'), _candidate('2')]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Exa')
    prefetcher.start()
    with pytest.raises(ValueError, match='no content'):
        await prefetcher.page(queued[0])
    del fail['1']
    assert (await prefetcher.page(queued[0])).text == 'page 1'
    assert (await prefetcher.page(queued[1])).text == 'page 2'
    await prefetcher.stop()
    assert order.count('1') == 2 and order.count('2') == 1, 'read again once asked, and only then'


async def test_a_page_stage2_waits_for_is_read_before_the_rest(fake_reads):
    read, order, _ = fake_reads
    queued = [_candidate(str(i)) for i in range(1, 6)]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Exa')
    prefetcher.start()
    assert (await prefetcher.page(queued[4])).text == 'page 5'
    await prefetcher.stop()
    assert order.index('5') <= 1, 'asked for while the first read was under way, so read next'


async def test_a_page_read_but_never_asked_for_is_reported_at_stop(fake_reads, caplog):
    read, _order, _ = fake_reads
    queued = [_candidate('1'), _candidate('2')]
    prefetcher = job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Exa')
    prefetcher.start()
    assert (await prefetcher.page(queued[0])).text == 'page 1'
    for _ in range(len(queued) * 2):
        await asyncio.sleep(0)   # let the read-ahead reach job 2
    with caplog.at_level('INFO'):
        await prefetcher.stop()
    assert any('Exa prefetch: 1 page(s) read but never reached' in r.message for r in caplog.records)


class NotReady(Exception):
    '''Stands in for ExaPageNotReadyError: Exa has no content for the page yet.'''


@pytest.fixture
def exa_like_reads(monkeypatch):
    '''A reader where `not_ready[job_id]` is how many more reads of that job come back NotReady.'''
    order: list[str] = []
    not_ready: dict[str, int] = {}

    async def read(candidate):
        job_id = candidate['job_id']
        order.append(job_id)
        await asyncio.sleep(0)
        if not_ready.get(job_id, 0) > 0:
            not_ready[job_id] -= 1
            raise NotReady(f'no content for {job_id} yet')
        return linkedin_page.JobPage(text=f'page {job_id}', source='test')

    monkeypatch.setattr(job_page_prefetch, 'JOB_PAGE_PREFETCH_POLL_SECONDS', 0)
    return read, order, not_ready


def _exa_like(queued, read, retry_delays, concurrency=2):
    return job_page_prefetch.JobPagePrefetcher(lambda: queued, read, 'Exa', concurrency=concurrency,
                                               not_ready=lambda ex: isinstance(ex, NotReady),
                                               retry_delays=retry_delays, waiting_retry_delay=0)


async def test_a_page_not_ready_is_parked_and_read_again_later_on_its_own(exa_like_reads, caplog):
    read, order, not_ready = exa_like_reads
    not_ready['1'] = 1
    queued = [_candidate('1'), _candidate('2')]
    prefetcher = _exa_like(queued, read, retry_delays=(0.05,))
    prefetcher.start()
    for _ in range(200):
        if order.count('1') == 2:
            break
        await asyncio.sleep(0.01)
    assert order.count('1') == 2, 'read again after its wait without Stage 2 asking'
    assert order.index('2') < order.index('1', 1), 'job 2 was read while job 1 waited'
    assert (await prefetcher.page(queued[0])).text == 'page 1'
    assert (await prefetcher.page(queued[1])).text == 'page 2'
    with caplog.at_level('INFO'):
        await prefetcher.stop()
    assert any('1 after waiting for them' in r.message for r in caplog.records)


async def test_a_page_never_ready_hands_its_error_to_stage2_after_the_last_wait(exa_like_reads):
    read, order, not_ready = exa_like_reads
    not_ready['1'] = 99
    queued = [_candidate('1')]
    prefetcher = _exa_like(queued, read, retry_delays=(0.01, 0.01))
    prefetcher.start()
    with pytest.raises(NotReady):
        await prefetcher.page(queued[0])
    await prefetcher.stop()
    assert order.count('1') == 3, 'first read and one per wait'


async def test_a_parked_page_stage2_asks_for_is_read_at_once(exa_like_reads):
    read, order, not_ready = exa_like_reads
    not_ready['1'] = 1
    queued = [_candidate('1')]
    prefetcher = _exa_like(queued, read, retry_delays=(3600,))   # an hour: only Stage 2's ask can wake it
    prefetcher.start()
    for _ in range(50):
        await asyncio.sleep(0)
    assert order == ['1']
    page = await asyncio.wait_for(prefetcher.page(queued[0]), timeout=5)
    assert page.text == 'page 1' and order == ['1', '1']
    await prefetcher.stop()


async def test_no_more_reads_run_at_once_than_the_readers_concurrency(monkeypatch):
    monkeypatch.setattr(job_page_prefetch, 'JOB_PAGE_PREFETCH_POLL_SECONDS', 0)
    running, peak = 0, 0

    async def read(candidate):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return linkedin_page.JobPage(text=f'page {candidate["job_id"]}', source='test')

    for concurrency in (1, 3):
        running, peak = 0, 0
        queued = [_candidate(str(i)) for i in range(6)]
        prefetcher = job_page_prefetch.JobPagePrefetcher(lambda q=queued: q, read, 'Exa', concurrency=concurrency)
        prefetcher.start()
        for candidate in queued:
            await prefetcher.page(candidate)
        await prefetcher.stop()
        assert peak == concurrency, f'concurrency {concurrency}: {peak} reads overlapped'


def test_signed_out_reads_one_page_at_a_time_and_never_parks():
    '''The signed-out reader scrapes LinkedIn from this machine: a burst risks a ban. Raising this is a
    deliberate decision, not a tuning knob (JOB_PAGE_PREFETCH_SIGNED_OUT_CONCURRENCY).'''
    from agentic_job_search import agent, config
    assert config.JOB_PAGE_PREFETCH_SIGNED_OUT_CONCURRENCY == 1
    prefetcher = agent.make_job_page_prefetcher(config.LINKEDIN_PAGE_READER_SIGNED_OUT_HTTP_GET, {})
    assert prefetcher.concurrency == 1 and prefetcher.retry_delays == ()


def test_exa_reads_several_pages_at_once_and_parks_pages_not_ready():
    from agentic_job_search import agent, config
    prefetcher = agent.make_job_page_prefetcher(config.LINKEDIN_PAGE_READER_EXA_VIA_OPENROUTER, {})
    assert prefetcher.concurrency == config.JOB_PAGE_PREFETCH_EXA_CONCURRENCY > 1
    assert prefetcher.retry_delays == config.JOB_PAGE_PREFETCH_RETRY_DELAYS_SECONDS
    assert agent.make_job_page_prefetcher(config.LINKEDIN_PAGE_READER_SIGNED_IN_BROWSER, {}) is None
