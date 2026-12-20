"""FiggieBench parameter treatments for the pinned RasmusCodes Shark v13.3."""

from __future__ import annotations

from collections.abc import Mapping

type Parameter = int | float | bool

# Each row starts from the author's complete SHARK_LIVE preset. Only these
# parameters change. Names are also the treatment IDs in the frozen study.
OVERRIDES: dict[str, dict[str, Parameter]] = {
    "tight_take": {"take_edge": 0.5, "take_frac": 0.07},
    "fast_quote": {"open_frac": 0.65, "open_markup": 1.0, "step_every": 1},
    "protected_maker": {
        "adverse": 0.30,
        "quote_frac": 0.32,
        "fill_lr_offer": 5.0,
        "fill_tau": 100.0,
    },
    "soft_tape": {
        "smart_weight": 0.35,
        "smart_cap": 4.0,
        "smart_consensus": 0.25,
        "read_weight": 0.25,
    },
    "capped_votes": {"smart_player_cap": 1.5, "smart_total_cap": 3.0, "smart_confirm": 3},
    "early_corner": {
        "consolidate_at": 0.35,
        "max_pay": 65.0,
        "buy_halflife": 4.0,
        "alpha_start": 4.5,
    },
    "release_inventory": {
        "hold_dead": 2.0,
        "hold_goal": 20.0,
        "sticky_halflife": 10.0,
        "churn_guard": 0.35,
    },
    "soft_fast": {
        "smart_weight": 0.45,
        "smart_consensus": 0.30,
        "buy_halflife": 4.0,
        "take_frac": 0.10,
        "open_frac": 0.55,
        "step_every": 2,
    },
}


def shark_parameters(preset: str, upstream_live: Mapping[str, Parameter]) -> dict[str, Parameter]:
    """Resolve a named treatment to upstream constructor overrides."""
    if preset == "shark":
        return {}
    if preset == "sharklive":
        return dict(upstream_live)
    try:
        return {**upstream_live, **OVERRIDES[preset]}
    except KeyError:
        raise ValueError(f"Unknown Shark preset {preset!r}") from None
