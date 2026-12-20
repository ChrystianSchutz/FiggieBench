"""VCS template exceptions must never leak private experiments into a release."""

import zipfile

import pytest
from scripts.check_release_artifacts import check_archive, check_members, private_path


@pytest.mark.parametrize(
    "name",
    [
        "figgiebench/results/clone/.env.example",
        "results\\clone\\.env.example",
        "figgiebench/RUN_0048_2026-10-04.md",
        "figgiebench/.env.local",
        "figgiebench/calls.jsonl",
    ],
)
def test_private_paths_cannot_hide_behind_template_names(name):
    assert private_path(name)
    with pytest.raises(ValueError, match="Private file"):
        check_members([(name, b"placeholder")])


def test_public_template_and_curated_report_are_allowed():
    assert check_members([("figgiebench/.env.example", b"placeholder")]) == 1
    assert check_members([("figgiebench/docs/blog/assisted-data.json", b"{}")]) == 1


def test_credentials_fail_without_printing_the_key():
    fake_key = b"sk-or-v1-" + b"a" * 80
    with pytest.raises(ValueError, match="Provider key pattern") as error:
        check_members([("innocent.txt", fake_key)])
    assert fake_key.decode() not in str(error.value)


def test_actual_wheel_members_are_inspected(tmp_path):
    path = tmp_path / "test.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("results/hidden/.env.example", "placeholder")
    with pytest.raises(ValueError, match="Private file"):
        check_archive(path)


@pytest.mark.parametrize("field", ["key_usage_delta", "available_credits", "ledger_delta_usd"])
def test_nested_account_counters_are_not_public_cost_evidence(field):
    content = ('{"campaign":{"' + field + '":1.23}}').encode()
    with pytest.raises(ValueError, match="Private account metadata"):
        check_members([("docs/blog/data.json", content)])


def test_own_experiment_costs_remain_publishable():
    assert check_members([("docs/blog/data.json", b'{"known_call_cost_usd":1.23}')]) == 1
