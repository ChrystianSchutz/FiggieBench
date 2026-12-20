from scripts.solver_cli_report import _full_rotations


def test_duplicate_rotation_cannot_replace_missing_hand_in_cli_comparison():
    config = {"seed_start": 17, "deals": 2, "rules": {"num_players": 4}}
    games = [{"seed": seed, "rotation": r} for seed in (17, 18) for r in range(4)]
    assert _full_rotations(config, games)
    assert not _full_rotations(config, [*games[:-1], games[0]])
    assert not _full_rotations(config, [*games, games[0]])
