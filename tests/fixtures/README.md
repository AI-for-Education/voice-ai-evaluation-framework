# Refactor parity fixture

`refactor_parity.json` records the workflow output before restructuring at
revision `7c51f4035c7ab847e6f82c2325c23a44b86d8505`.

Run the comparison from the repository root with your selected Python:

```bash
python -m pytest tests/test_refactor_parity.py -q
```

The generated fixture uses fixed PCM audio, all seven task categories, single
and multiple TextGrid intervals, stale base hypotheses, mixed capitalization
and punctuation, and a deterministic fake backend. Preparation, joining,
scoring, metadata handoffs and leaderboard CSV export use the real code.
The test creates its synthetic inputs in pytest's temporary workspace; no
downloaded model or private dataset is required. Keep real recordings and
dataset-derived results out of this fixture directory.

Only the temporary workspace prefix is normalized. Dynamic run timestamps and
source provenance are excluded from comparison; prediction content, schemas,
segment PCM hashes, canonical/reference normalization, detailed scores,
summaries, evaluation contract fields and leaderboard metrics are retained.

Do not regenerate this golden from refactored output to make a failure pass.
An intentional workflow behavior change needs a reviewed expectation update.
