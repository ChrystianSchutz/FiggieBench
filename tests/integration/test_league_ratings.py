from pathlib import Path

import orjson
import pytest
from typer.testing import CliRunner

from figgiebench.cli.main import app
from figgiebench.runner.artifacts import RunWriter
from figgiebench.runner.tournament import BenchmarkRunner
from tests.integration.test_run_integrity import llm_config


async def make_phase(path: Path, seed: int) -> None:
    config = llm_config().model_copy(update={"seed_start": seed})
    runner = BenchmarkRunner(config, git_sha="frozen", git_dirty=False)
    writer = RunWriter(path)
    writer.start(runner.outcome.manifest())
    outcome = await runner.run(sink=writer)
    writer.finalize(outcome.manifest())


@pytest.mark.integration
async def test_rating_merge_preserves_phases_and_shared_deal_dependence(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    await make_phase(first, 700)
    await make_phase(second, 800)
    result = CliRunner().invoke(
        app,
        ["ratings", str(first), "--with-run", str(second), "--anchor", "fund", "--samples", "100"],
    )
    assert result.exit_code == 0, result.output
    ratings = orjson.loads((first / "ratings.json").read_bytes())
    assert len(ratings["config_hashes"]) == 2
    assert ratings["independent_deals"] == 6
    assert all(row["games"] == 24 for row in ratings["ratings"])
    duplicate = CliRunner().invoke(app, ["ratings", str(first), "--with-run", str(first)])
    assert duplicate.exit_code == 1 and "double-count" in duplicate.output
    changed_path = second / "manifest.json"
    changed = orjson.loads(changed_path.read_bytes())
    changed["config"]["agents"][0]["params"]["track"] = "assisted"
    changed_path.write_bytes(orjson.dumps(changed))
    rejected = CliRunner().invoke(app, ["ratings", str(first), "--with-run", str(second)])
    assert rejected.exit_code == 1 and "changed bridge treatment" in rejected.output


@pytest.mark.integration
async def test_same_deal_in_two_phases_is_one_resampling_cluster(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    await make_phase(first, 700)
    await make_phase(second, 700)
    result = CliRunner().invoke(
        app,
        ["ratings", str(first), "--with-run", str(second), "--anchor", "fund", "--samples", "100"],
    )
    assert result.exit_code == 0, result.output
    assert orjson.loads((first / "ratings.json").read_bytes())["independent_deals"] == 3
