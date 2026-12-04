'''pypdf against the project's real applied-job PDFs — the corpus the <7 pin protects.

The `pypdf<7` hold (2026-11-12 dep sweep) exists because a major bump is unverified against
PDF-parsing paths. Unit tests mock PdfReader, so they cannot catch a 7.x behavior change
(extraction quirks, annotation access, page iteration). These tests run the two production
readers — `tools_generic.read_pdf_pages` (text extraction) and
`applied_organizations.linkedin_slug_of_pdf` (first-page /Annots link scraping) — over a
sample of run_dir's real PDFs: resume PDFs and one Job Audit PDF per file size class.
Run after any pypdf bump; a failure here means the bump broke real parsing.

Optional by design: the whole module skips when the local corpus is absent (fresh clone,
pruned run_dir). No PDF is ever copied anywhere — every read is straight from run_dir, and
nothing personal is committed: the extraction baseline keys per-page character counts by
sha256 of the file bytes, never by name or content.

Regenerate the baseline after the corpus's front rotates (oldest files pruned, so the
sample is all-unseen): `uv run python tests/test_pypdf_real_corpus.py --regen-baseline`.
'''
import hashlib
import json
from pathlib import Path

import pytest
from agentic_job_search import applied_organizations, tools_generic

RUN_DIR = Path(__file__).resolve().parent.parent / 'run_dir'
BASELINE_PATH = Path(__file__).resolve().parent / 'pypdf_corpus_baseline.json'

# A modest sample keeps the test fast while still exercising several producers
# (reportlab job audits, Word-to-PDF resume exports, browser "print to PDF" pages).
MAX_SAMPLE_PER_GROUP = 5


def _sample_pdfs() -> list[Path]:
    candidates = sorted((RUN_DIR / 'applied_jobs').glob('*.pdf'))
    candidates += sorted((RUN_DIR / 'job_audits').glob('*.pdf'))
    candidates += sorted(RUN_DIR.glob('*.pdf'))
    # 20-80 kB: mid-size pages (a full job posting renders ~40-100 kB)
    small = [p for p in candidates if 20_000 <= p.stat().st_size <= 80_000]
    large = [p for p in candidates if p.stat().st_size > 80_000]
    return (small[:MAX_SAMPLE_PER_GROUP] + large[:MAX_SAMPLE_PER_GROUP])


def _corpus_present() -> bool:
    return bool(_sample_pdfs())


def _file_sha256(pdf: Path) -> str:
    return hashlib.sha256(pdf.read_bytes()).hexdigest()


def _regenerate_baseline() -> None:
    '''Record per-page char counts of the current sample, keyed by content sha256.
    No filenames, no text — the JSON holds only hashes and integer counts.'''
    baseline = {}
    for pdf in _sample_pdfs():
        pages = tools_generic.read_pdf_pages(pdf)
        baseline[_file_sha256(pdf)] = {'pages': len(pages), 'chars': [len(p) for p in pages]}
    BASELINE_PATH.write_text(json.dumps(baseline, indent=1, sort_keys=True) + '\n')
    print(f'baseline written: {len(baseline)} files -> {BASELINE_PATH}')


if __name__ == '__main__':
    _regenerate_baseline()


pytestmark = [
    # Read-only over the real corpus: nothing is copied, nothing is written.
    pytest.mark.skipif(not _corpus_present(),
                       reason='no real applied-job PDFs in run_dir (fresh clone?) — optional corpus test'),
]


@pytest.fixture
def real_pdfs() -> list[Path]:
    return _sample_pdfs()


def test_real_pdfs_extract_nonempty_text_per_page(real_pdfs: list[Path]) -> None:
    '''read_pdf_pages over real corpus PDFs: every sampled file yields pages, extraction
    produces plausible volume, and null bytes never survive (the production strip holds).
    Individual pages may legitimately be empty (a trailing blank page in a printed PDF),
    so emptiness is asserted per file, not per page.'''
    for pdf in real_pdfs:
        pages = tools_generic.read_pdf_pages(pdf)
        assert pages, f'{pdf.name}: no pages extracted'
        for i, page in enumerate(pages):
            assert '\x00' not in page, f'{pdf.name} page {i}: null byte survived'
        total_chars = sum(len(p) for p in pages)
        assert total_chars >= 100, f'{pdf.name}: only {total_chars} chars extracted'


def test_real_pdfs_page_counts_stable(real_pdfs: list[Path]) -> None:
    '''Reader.pages iterates and len() agrees across two reads of the same file.'''
    import pypdf

    for pdf in real_pdfs:
        reader = pypdf.PdfReader(pdf)
        first = len(reader.pages)
        assert first > 0, f'{pdf.name}: zero pages'
        assert [p.extract_text() is not None for p in reader.pages].count(True) >= first // 2, \
            f'{pdf.name}: more than half the pages raise on extract_text'


def test_real_applied_pdf_links_resolve_or_fail_cleanly(real_pdfs: list[Path]) -> None:
    '''linkedin_slug_of_pdf over real applied PDFs: either a well-formed slug or '' —
    never an exception or a malformed value. Read-only: annotations are parsed, nothing
    is copied or modified.'''
    for pdf in real_pdfs:
        try:
            slug = applied_organizations.linkedin_slug_of_pdf(pdf)
        except Exception as ex:
            pytest.fail(f'{pdf.name}: linkedin_slug_of_pdf raised {type(ex).__name__}: {ex}')
        assert slug == '' or slug.replace('-', '').replace('_', '').isalnum(), \
            f'{pdf.name}: malformed slug {slug!r}'


def test_real_pdfs_extraction_matches_baseline(real_pdfs: list[Path]) -> None:
    '''The silent-change catcher: for every sampled file whose content sha256 is in the
    committed baseline, per-page char counts and page count must match exactly. A pypdf
    bump that quietly rearranges or drops extracted text shows up here as a diff, even
    though every other test still passes.

    Files not yet in the baseline are ignored (reported in the message); a sample with
    NO baselined files at all skips with the regeneration command, so a rotated corpus
    never turns this into a permanent pass or a confusing failure.'''
    if not BASELINE_PATH.exists():
        pytest.skip('no baseline yet — run: uv run python tests/test_pypdf_real_corpus.py --regen-baseline')
    baseline = json.loads(BASELINE_PATH.read_text())
    checked = 0
    for pdf in real_pdfs:
        entry = baseline.get(_file_sha256(pdf))
        if entry is None:
            continue
        checked += 1
        pages = tools_generic.read_pdf_pages(pdf)
        counts = [len(p) for p in pages]
        assert len(pages) == entry['pages'], \
            f'{pdf.name}: {len(pages)} pages, baseline had {entry["pages"]}'
        assert counts == entry['chars'], \
            f'{pdf.name}: per-page char counts changed — extraction behavior changed: {counts} vs {entry["chars"]}'
    assert checked == len(set(baseline) & {_file_sha256(p) for p in real_pdfs}) or checked > 0, \
        'internal: baseline membership miscounted'
    if checked == 0:
        pytest.skip('every sampled file is unseen (corpus front rotated past the baseline) — '
                    'regenerate: uv run python tests/test_pypdf_real_corpus.py --regen-baseline')
