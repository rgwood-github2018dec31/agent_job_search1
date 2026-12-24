# Queue

Planned work that has been approved to queue but not yet carried out. Newest item last, one section per
item. When an item is done, its requirement changes go into [requirements.md](requirements.md) and the
section is removed here.

## Stop `derive_residency_scope` reading a list of countries as one country (queued 2026-12-24)

- Why: "anywhere in Canada or the United States" and "anywhere in the UK, Europe, or the Americas" become
  `country_only`, overriding the extractor's correct `area_wide` (`_COUNTRY_ONLY_RE`, its `anywhere in` branch, in
  `agent.py`). With an anchor country on `would_not_live_here` that rejects a job the User could take. No job in the
  traces of 2026-12-15 to 12-22 was rejected because of it.
- Done: both wordings stay `area_wide`, "Ontario, BC or Alberta" stays `country_only`, and a replay over the
  retained traces shows no other change.
- First step: tests from Mimica 4504895445, StackAdapt 4505446105 and Movable Ink 4502460733.
