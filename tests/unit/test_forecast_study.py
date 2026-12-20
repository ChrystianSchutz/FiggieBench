import numpy as np
from scripts.export_forecast_story import agrees
from scripts.forecast_study import CLOCK, Tape, arrays, forecast, table

from figgiebench.engine.actions import Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.events import GameEnded, QuotePosted


def test_export_accepts_roundoff_but_rejects_changed_evidence():
    archived = {"goal": 0, "scores": [0.6641, 0.7076]}
    assert agrees({"goal": 0, "scores": [0.6641 + 4e-16, 0.7076]}, archived)
    for changed in (
        {"goal": False, "scores": archived["scores"]},
        {"goal": 0, "scores": [0.6641]},
        {"goal": 0, "scores": [0.6642, 0.7076]},
        {"goal": 0, "scores": [float("nan"), 0.7076]},
        {"scores": archived["scores"]},
    ):
        assert not agrees(changed, archived)


def test_tape_uses_only_public_prices_and_matching_partner():
    tape = Tape()
    tape.observe(GameEnded(9, 96000, "decision_budget"))
    np.testing.assert_array_equal(tape.features(), np.zeros((4, 12)))
    tape.observe(QuotePosted(1, 1000, "seat-2", Suit.SPADES, Side.BID, 7))
    x = tape.features()
    np.testing.assert_array_equal(x[Suit.SPADES.order, :6], x[Suit.CLUBS.order, 6:])
    assert np.count_nonzero(x) == 4


def test_common_tape_keeps_seats_and_time_aligned():
    row = table((451, 0, 0, "", {}))
    x, prior, y = arrays([row], (0, 1, 2, 3))
    assert len(x) == len(CLOCK) * 4
    np.testing.assert_array_equal(x[:4], 0)
    np.testing.assert_array_equal(x[4], x[7])
    np.testing.assert_array_equal(prior[:4], prior[-4:])
    assert np.all(y[:, row["goal"]] == 1)
    neutral = {"combined": {"coefficients": np.zeros(12)}}
    np.testing.assert_allclose(
        forecast("combined", x, prior, neutral), forecast("hand", x, prior, {})
    )
