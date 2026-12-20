"""Prompt assembly and versioning.

Prompts are part of the benchmark, not an implementation detail. They live in
``prompts/*.md`` under version control, are composed here by fixed rules, and every run
records the SHA-256 of the exact system prompt each model received. Changing a prompt
changes the benchmark and requires a version bump.

The tracks below are the deliberate variations. They are never mixed on one
leaderboard, because they answer different questions: whether a model can *derive*
strategy, whether it can *execute* known strategy, and whether the gap to an explicit
Bayesian agent is arithmetic or judgement.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Final

from figgiebench.agents.llm.lexicon import LEXICONS, Lexicon
from figgiebench.telemetry.hashing import sha256_text

__all__ = ["PROMPT_VERSION", "Track", "TrackSpec", "build_system_prompt", "track_spec"]

PROMPT_VERSION: Final = "1.2"
"""Bump whenever any prompt file changes. Published results cite this."""

_PROMPTS = Path(__file__).parent / "prompts"


class Track(StrEnum):
    """Benchmark tracks. Results from different tracks are not comparable.

    Attributes:
        RULES_ONLY: Rules and market state, no strategic guidance. Measures whether a
            model can derive how to play from general reasoning.
        STRATEGY: Rules plus the publicly known strategy notes. Measures execution
            given the domain knowledge.
        ASSISTED: Strategy, plus the exact posterior and per-suit values computed by
            the harness and handed to the model. Isolates how much of the gap to the
            Bayesian baseline is arithmetic and state tracking rather than judgement.
        MEMORY: Rules plus a private notebook the model writes and reads across
            decisions. Measures whether carried state helps.
        DISCOVERY: The same mechanics with the assets renamed and the game's own
            vocabulary removed, so memorised strategy is harder to retrieve.
    """

    RULES_ONLY = "rules_only"
    STRATEGY = "strategy"
    ASSISTED = "assisted"
    MEMORY = "memory"
    DISCOVERY = "discovery"


@dataclass(frozen=True, slots=True)
class TrackSpec:
    """What a track includes.

    Attributes:
        track: The track itself.
        lexicon: Naming scheme the model is addressed in.
        include_strategy: Append the public strategy notes.
        include_notes: Give the model a private notebook it carries between decisions.
        include_computed: Supply the exact posterior and per-suit values with each
            observation.
    """

    track: Track
    lexicon: Lexicon
    include_strategy: bool
    include_notes: bool
    include_computed: bool


_SPECS: Final[dict[Track, tuple[str, bool, bool, bool]]] = {
    # track: (lexicon name, strategy, notes, computed)
    Track.RULES_ONLY: ("standard", False, False, False),
    Track.STRATEGY: ("standard", True, False, False),
    Track.ASSISTED: ("standard", True, False, True),
    Track.MEMORY: ("standard", False, True, False),
    Track.DISCOVERY: ("discovery", False, False, False),
}


def track_spec(track: Track | str) -> TrackSpec:
    """Resolve a track name to its specification.

    Raises:
        ValueError: If the track name is unknown.
    """
    resolved = Track(track)
    lexicon_name, strategy, notes, computed = _SPECS[resolved]
    return TrackSpec(
        track=resolved,
        lexicon=LEXICONS[lexicon_name],
        include_strategy=strategy,
        include_notes=notes,
        include_computed=computed,
    )


@lru_cache(maxsize=16)
def _read(name: str) -> str:
    """Read one prompt file."""
    return (_PROMPTS / name).read_text(encoding="utf-8").strip()


@lru_cache(maxsize=32)
def build_system_prompt(track: Track) -> str:
    """Compose the system prompt for one track.

    The same semantic instructions are used for every model. Only the response-format
    section varies, and only where a provider's structured-output syntax requires it.
    """
    spec = track_spec(track)
    lexicon = spec.lexicon
    discovery = lexicon.name == "discovery"

    sections = [_read("rules_discovery.md" if discovery else "rules_standard.md")]
    if spec.include_strategy:
        sections.append(_read("strategy.md"))
    if spec.include_computed:
        sections.append(_read("assisted.md"))
    if spec.include_notes:
        sections.append(_read("memory.md"))
    sections.append(
        _read("response.md").format(
            asset_word=lexicon.asset_word,
            paying_phrase="paying asset" if discovery else "goal suit",
        )
    )
    return "\n\n".join(sections)


def prompt_hash(track: Track) -> str:
    """SHA-256 of the composed system prompt, recorded with every decision."""
    return sha256_text(build_system_prompt(track))
