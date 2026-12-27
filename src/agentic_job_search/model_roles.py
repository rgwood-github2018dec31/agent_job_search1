'''Choose Model Per Task and Log Models In Use.

Every task that asks a model has a remote option and a local option (the user's choice, 2026-12-16). A run-scoped
switch (--local / --remote, set_sides) picks one side per task, and the other side is never asked in its place:
the fallbacks a task already had (rating fallbacks, Anthropic paths, the salary local fallback) are unchanged.
A task whose work exists on one side only (an Exa page fetch, local vision OCR) carries the reason instead of a
second option, and asking for the missing side is refused before the run starts.

Everything is read from the config module at call time, so a constant changed for one run (MODEL_NAME_SCRAPER) or
a run-scoped override (--scraper-model, --rating-model) is what model_for() answers and what the startup log shows.
'''
import logging
from dataclasses import dataclass

from utils_tools_n_agents_common.models import (
    ANTHROPIC_MODEL_NAME_LOW,
    ANTHROPIC_MODEL_NAME_MEDIUM,
    OLLAMA_MODEL_NAME_TRIAGE,
    route_for,
)

import agentic_job_search.config as config

logger = logging.getLogger(__name__)

SIDE_REMOTE = 'remote'
SIDE_LOCAL = 'local'
SIDES = (SIDE_REMOTE, SIDE_LOCAL)
ALL_TASKS = 'all'


@dataclass(frozen=True)
class TaskModels:
    '''One task's two options and which one it uses unless a run switches it.'''
    task: str
    purpose: str
    remote: str | None
    local: str | None
    default_side: str
    one_sided_reason: str = ''

    def model(self, side: str) -> str | None:
        return self.remote if side == SIDE_REMOTE else self.local


# (task, config constant naming its configured model, what the task does). The configured model is the task's
# default; its route decides which side that is, and the other side is MODEL_NAME_REMOTE_OPTION or
# MODEL_NAME_LOCAL_OPTION.
_TWO_SIDED = (
    ('query', 'MODEL_NAME_QUERY', 'Stage 1a: search queries from the resume'),
    ('scraper', 'MODEL_NAME_SCRAPER', 'Stage 1b: drives the LinkedIn search'),
    ('company_overlap', 'MODEL_NAME_COMPANY_OVERLAP', 'Stage 1: is an overlapping card company an applied one'),
    ('extractor', 'MODEL_NAME_EXTRACTOR', 'Stage 2: facts from the job page (submit_job_extract)'),
    ('gate_fields', 'MODEL_NAME_GATE_FIELDS', 'Stage 2: relocation, residency scope, language requirement, workplace type'),
    ('posting_age', 'MODEL_NAME_POSTING_AGE', "Stage 2: the header's posting age when regex is unsure"),
    ('role_languages_estimate', 'MODEL_NAME_ROLE_LANGUAGES_ESTIMATE', "Stage 2: the team's working languages"),
    ('location_classify', 'MODEL_NAME_LOCATION_CLASSIFY', 'Stage 2: geography of a location string'),
    ('location_guess', 'MODEL_NAME_LOCATION_GUESS', 'Stage 2: would the user live in an unlisted country'),
    ('evidence', 'MODEL_NAME_EVIDENCE', 'Stage 2: relocates citations regex could not find'),
    ('page_sections', 'MODEL_NAME_PAGE_SECTIONS', 'Stage 2: keep or remove an unseen job-page section'),
    ('company_identity', 'MODEL_NAME_COMPANY_IDENTITY', "Stage 2: a company's domain and parent"),
    ('company_match', 'MODEL_NAME_COMPANY_MATCH', 'Stage 2: blacklist confirmation and recruiter-repost check'),
    ('organization_search', 'MODEL_NAME_ORGANIZATION_SEARCH', 'Stage 2: already-applied organization search'),
    ('related_organizations', 'MODEL_NAME_RELATED_ORGANIZATIONS', 'Applied records: related organizations'),
    ('salary', 'MODEL_NAME_SALARY', 'Stage 2: salary strings the strict grammar could not read'),
    ('salary_estimate', 'MODEL_NAME_SALARY_ESTIMATE', 'Notify: pay estimate for a posting with none'),
    ('rating', 'MODEL_NAME_RATING', 'Stage 2: the 1-5 rating'),
    ('reference_summary', 'MODEL_NAME_REFERENCE_SUMMARY', 'Start: the ideal-role profile from applied jobs'),
    ('applied_job_metadata', 'MODEL_NAME_APPLIED_JOB_METADATA', 'Start: company and title of applied-job PDFs'),
    ('pdf_categorize', 'MODEL_NAME_PDF_CATEGORIZE', 'Start: category of each new PDF in the save directory'),
)

# (task, config constant, what it does, why it has one side only).
_ONE_SIDED = (
    ('page_fetch', 'MODEL_NAME_PAGE_FETCH', 'Stage 2: Exa fetch of job and company pages',
     'Exa server tool via OpenRouter'),
    ('web_search', 'MODEL_NAME_WEB_SEARCH', 'Stage 2: Exa web search',
     'Exa server tool via OpenRouter'),
    ('pdf_ocr', 'MODEL_NAME_LOCAL_OCR', 'Start: reads scanned PDFs',
     'needs vision; scans may be personal'),
    ('coverage_harvest', 'MODEL_NAME_COVERAGE_HARVEST', "Coverage: reads LinkedIn's job emails",
     'needs claude -p with Gmail'),
)

# Run-scoped overrides that name one model for a task outright (CLI --scraper-model, --rating-model).
_OVERRIDE_ATTRIBUTES = {'scraper': 'SCRAPER_MODEL_OVERRIDE', 'rating': 'RATING_MODEL_OVERRIDE'}

# The side each switched task uses this run (set_sides); a task not here uses its default side.
_chosen_sides: dict[str, str] = {}


def _side_of_model(model: str) -> str:
    return SIDE_LOCAL if route_for(model) == 'ollama' else SIDE_REMOTE


def tasks() -> dict[str, TaskModels]:
    '''Every task, in log order, with its two options as config holds them now.'''
    found: dict[str, TaskModels] = {}
    for task, attribute, purpose in _TWO_SIDED:
        configured = getattr(config, attribute)
        side = _side_of_model(configured)
        remote = configured if side == SIDE_REMOTE else config.MODEL_NAME_REMOTE_OPTION
        local = configured if side == SIDE_LOCAL else config.MODEL_NAME_LOCAL_OPTION
        found[task] = TaskModels(task, purpose, remote, local, side)
    for task, attribute, purpose, reason in _ONE_SIDED:
        configured = getattr(config, attribute)
        side = _side_of_model(configured)
        found[task] = TaskModels(task, purpose, configured if side == SIDE_REMOTE else None,
                                 configured if side == SIDE_LOCAL else None, side, reason)
    return found


def side_of(task: str) -> str:
    '''The side `task` uses this run. Raises KeyError naming the known tasks for an unknown one.'''
    known = tasks()
    if task not in known:
        raise KeyError(f'unknown model task {task!r}; known: {", ".join(known)}')
    return _chosen_sides.get(task, known[task].default_side)


def override_for(task: str) -> str | None:
    '''The model a run-scoped override names for `task` (--scraper-model, --rating-model), else None.'''
    attribute = _OVERRIDE_ATTRIBUTES.get(task)
    return getattr(config, attribute) if attribute else None


def model_for(task: str) -> str:
    '''The model `task` asks this run: its run-scoped override, else the option on its chosen side.'''
    if override := override_for(task):
        return override
    model = tasks()[task].model(side_of(task))
    if model is None:   # set_sides refuses this; reached only if config lost an option mid-run
        raise RuntimeError(f'model task {task!r} has no {side_of(task)} option: {tasks()[task].one_sided_reason}')
    return model


def parse_task_list(value: str) -> list[str]:
    '''The task names in a --local / --remote value: comma-separated, or "all". Raises ValueError on an unknown name.'''
    known = tasks()
    names = [name.strip() for name in value.split(',') if name.strip()]
    if names == [ALL_TASKS]:
        return list(known)
    unknown = [name for name in names if name not in known]
    if unknown or not names:
        raise ValueError(f'unknown model task(s) {unknown or [value]}; known: {", ".join(known)}, or {ALL_TASKS}')
    return names


def set_sides(local: list[str] = (), remote: list[str] = (), *, explicit_all: bool = False) -> list[str]:
    '''Choose the side of each named task for this run; returns the tasks whose side changed.

    A task named for a side it does not have raises ValueError with its reason, unless it was only swept in by
    "all" (`explicit_all` False and the task one-sided), where it keeps its one side and is skipped.
    A task named for both sides raises ValueError.
    '''
    both = sorted(set(local) & set(remote))
    if both:
        raise ValueError(f'model task(s) {both} named for both --local and --remote')
    known = tasks()
    changed = []
    for side, names in ((SIDE_LOCAL, local), (SIDE_REMOTE, remote)):
        for task in names:
            entry = known[task]
            if entry.model(side) is None:
                if entry.one_sided_reason and not explicit_all:
                    continue
                raise ValueError(f'model task {task!r} has no {side} option: {entry.one_sided_reason}')
            if side != entry.default_side:
                changed.append(task)
            _chosen_sides[task] = side
    return changed


def reset_sides() -> None:
    '''Back to every task's default side (tests, and a second run in one process).'''
    _chosen_sides.clear()


def describe_model(model: str) -> str:
    '''The model with its route, and for a local model its runtime, size and quantization when recorded.'''
    route = route_for(model)
    if route == 'ollama':
        detail = config.LOCAL_MODEL_DESCRIPTIONS.get(model, 'local; size and quantization not recorded')
        return f'{model} ({detail})'
    return f'{model} ({route})'


def _shown_fallback_model(model: str) -> str:
    '''A model as the fallback lines name it: the shared local option by that name, else describe_model.'''
    if model == config.MODEL_NAME_LOCAL_OPTION:
        return f'{model} (local option)'
    return describe_model(model)


def _fallback_paths() -> list[tuple[str, list[str]]]:
    '''The fallback chains active this run, in task order: (label, models from primary to last resort).

    Only paths that can happen on the run's chosen sides and overrides are included: a task already on
    Anthropic has none, and salary on the local model asks no second local model. The scraper's local
    query re-run and whole-run Anthropic handover are separate paths; a remote scraper has only the latter.
    '''
    from agentic_job_search.salary import salary_local_fallback_model  # salary imports this module

    paths: list[tuple[str, list[str]]] = []
    for task in tasks():
        primary = model_for(task)
        route = route_for(primary)
        if task == 'query' and route != 'anthropic':
            paths.append((task, [primary, ANTHROPIC_MODEL_NAME_MEDIUM]))
        elif task == 'scraper' and route != 'anthropic':
            if route == 'ollama':
                paths.append((f'{task} (query fails)', [primary, config.SCRAPER_REMOTE_MODEL]))
            paths.append((f'{task} (run fails)', [primary, ANTHROPIC_MODEL_NAME_LOW]))
        elif task in ('company_match', 'extractor', 'applied_job_metadata', 'pdf_categorize') \
                and route != 'anthropic':
            paths.append((task, [primary, ANTHROPIC_MODEL_NAME_LOW]))
        elif task == 'salary' and route != 'ollama':
            fallback = salary_local_fallback_model()
            if fallback != primary:
                paths.append((task, [primary, fallback]))
        elif task == 'rating':
            # rate_job asks the primary then MODEL_NAME_RATING_FALLBACKS; no Anthropic step follows them.
            paths.append((task, list(dict.fromkeys((primary, *config.MODEL_NAME_RATING_FALLBACKS)))))
        elif task == 'reference_summary':
            paths.append((task, list(dict.fromkeys((primary, OLLAMA_MODEL_NAME_TRIAGE, ANTHROPIC_MODEL_NAME_LOW)))))
    return paths


def model_role_lines() -> list[str]:
    '''The startup log's lines: the shared options once, one per task, then the active fallbacks.

    A task's line names a model only when it differs from its side's shared option (MODEL_NAME_REMOTE_OPTION or
    MODEL_NAME_LOCAL_OPTION) or is a run override; its other option only when it differs from that side's shared
    option, or why there is none. Each fallback line repeats the primary so "a -> b" reads as what runs now and
    what answers if it fails.
    '''
    known = tasks()
    width = max(map(len, known))
    shared = {SIDE_REMOTE: config.MODEL_NAME_REMOTE_OPTION, SIDE_LOCAL: config.MODEL_NAME_LOCAL_OPTION}
    lines = [f'  {side} option: {describe_model(shared[side])}' for side in SIDES]
    for task, entry in known.items():
        override = override_for(task)
        side = _side_of_model(override) if override else side_of(task)
        chosen = override or entry.model(side)
        other_side = SIDE_LOCAL if side == SIDE_REMOTE else SIDE_REMOTE
        other = entry.model(other_side)
        bits = []
        if override or chosen != shared[side]:
            bits.append(describe_model(chosen))
        if override:
            bits.append('(run override)')
        elif side != entry.default_side:
            bits.append('(switched)')
        if other is None:
            bits.append(f'(no {other_side} option: {entry.one_sided_reason})')
        elif other != shared[other_side]:
            bits.append(f'(other {other_side} option: {describe_model(other)})')
        detail = ' '.join(bits)
        lines.append(f'  {task:<{width}}  {side:<6}' + (f'  {detail}' if detail else '')
                     + f' — {entry.purpose}')
    paths = _fallback_paths()
    lines.append("  fallbacks (if a task's model fails or its answer is unusable):")
    label_width = max((len(label) for label, _models in paths), default=0)
    for label, models in paths:
        lines.append(f'    {label:<{label_width}}  ' + ' -> '.join(_shown_fallback_model(model) for model in models))
    return lines


def log_model_roles() -> None:
    '''Log Models In Use: every task's model this run, its route and its other option, then the fallbacks.'''
    switched = [task for task in tasks() if side_of(task) != tasks()[task].default_side]
    logger.info(f'Models this run ({len(tasks())} tasks'
                + (f'; switched: {", ".join(switched)}' if switched else '; every task on its default side') + '):\n'
                + '\n'.join(model_role_lines()))
