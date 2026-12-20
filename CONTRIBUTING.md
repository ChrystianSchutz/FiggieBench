# Contributing

Use Python 3.12 or 3.13 and `uv sync --all-extras --dev --frozen`.

Before a change is reviewed:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -m "not llm"
uv build
```

Tests must use scripted providers. Do not put keys or paid calls in CI. Add a regression
test when changing statistical units, cost accounting, cancellation, resume or gating.
Preserve engine golden outcomes unless the rules explicitly change.

Research runs require a clean commit, complete seat rotations and versioned prompts.
Keep pilot and final seeds disjoint. Do not retry semantic failures, select seeds by
profit, mix benchmark tracks in a ranking or change an experiment during resume.

Source is MIT-licensed. Review model-output terms and choose an explicit dataset license
before publishing data; the source license alone is not a model-output license.
