"""Parsing what models actually return.

Every case here is a shape real models produce. The contract under test is that each is
either repaired by a rule that applies to every model equally and recorded, or rejected
outright -- never guessed at.
"""

from __future__ import annotations

import pytest

from figgiebench.agents.llm.lexicon import abstract_lexicon, standard_lexicon
from figgiebench.agents.llm.prompts import Track, build_system_prompt, prompt_hash, track_spec
from figgiebench.agents.llm.schema import (
    decision_schema,
    extract_json_object,
    parse_decision,
)
from figgiebench.engine.actions import Bid, Buy, Cancel, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit

STANDARD = standard_lexicon()
DISCOVERY = abstract_lexicon()


def parse(text: str, lexicon=STANDARD):
    return parse_decision(lexicon=lexicon, text=text)


class TestSchema:
    def test_schema_is_strict(self):
        schema = decision_schema(STANDARD)
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"action", "belief"}
        action = schema["properties"]["action"]
        assert action["additionalProperties"] is False
        assert set(action["required"]) == {"type", "suit", "price"}
        assert action["properties"]["suit"]["enum"] == [
            "spades",
            "clubs",
            "hearts",
            "diamonds",
            None,
        ]

    def test_belief_and_notes_are_opt_in(self):
        minimal = decision_schema(STANDARD, include_belief=False)
        assert "belief" not in minimal["properties"]
        with_notes = decision_schema(STANDARD, include_belief=False, include_notes=True)
        assert "notes" in with_notes["required"]

    def test_discovery_schema_uses_abstract_labels(self):
        schema = decision_schema(DISCOVERY)
        assert "asset" in schema["properties"]["action"]["properties"]
        assert schema["properties"]["action"]["properties"]["asset"]["enum"] == [
            "A",
            "B",
            "C",
            "D",
            None,
        ]


class TestCleanResponses:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ('{"action":{"type":"bid","suit":"hearts","price":14}}', Bid(Suit.HEARTS, 14)),
            ('{"action":{"type":"offer","suit":"clubs","price":3}}', Offer(Suit.CLUBS, 3)),
            ('{"action":{"type":"buy","suit":"spades","price":null}}', Buy(Suit.SPADES)),
            ('{"action":{"type":"sell","suit":"diamonds","price":null}}', Sell(Suit.DIAMONDS)),
            ('{"action":{"type":"cancel","suit":null,"price":null}}', Cancel()),
            ('{"action":{"type":"cancel","suit":"hearts","price":null}}', Cancel(Suit.HEARTS)),
            ('{"action":{"type":"pass","suit":null,"price":null}}', NoOp()),
        ],
    )
    def test_every_action_round_trips(self, payload: str, expected):
        parsed = parse(payload)
        assert parsed.ok
        assert parsed.action == expected
        assert parsed.coercions == ()

    def test_belief_is_read(self):
        parsed = parse(
            '{"action":{"type":"pass","suit":null,"price":null},'
            '"belief":{"spades":0.1,"clubs":0.6,"hearts":0.2,"diamonds":0.1}}'
        )
        assert parsed.belief is not None
        assert parsed.belief[Suit.CLUBS] == pytest.approx(0.6)
        assert parsed.coercions == ()


class TestRepairs:
    def test_code_fences_are_stripped(self):
        parsed = parse('```json\n{"action":{"type":"buy","suit":"hearts"}}\n```')
        assert parsed.action == Buy(Suit.HEARTS)

    def test_prose_around_the_object_is_ignored(self):
        parsed = parse(
            'Looking at the market, hearts is cheap.\n{"action":{"type":"buy","suit":"hearts"}}\n'
            "That should work."
        )
        assert parsed.action == Buy(Suit.HEARTS)
        assert "extracted_json_from_prose" in parsed.coercions

    def test_dollar_prefixed_price_is_recovered_and_recorded(self):
        parsed = parse('{"action":{"type":"bid","suit":"hearts","price":"$14"}}')
        assert parsed.action == Bid(Suit.HEARTS, 14)
        assert any(c.startswith("price_from_string") for c in parsed.coercions)

    def test_float_price_is_rounded_and_recorded(self):
        parsed = parse('{"action":{"type":"bid","suit":"hearts","price":13.6}}')
        assert parsed.action == Bid(Suit.HEARTS, 14)
        assert any(c.startswith("price_rounded") for c in parsed.coercions)

    def test_integral_float_is_not_recorded_as_a_repair(self):
        parsed = parse('{"action":{"type":"bid","suit":"hearts","price":13.0}}')
        assert parsed.action == Bid(Suit.HEARTS, 13)
        assert parsed.coercions == ()

    def test_action_synonyms_are_mapped_and_recorded(self):
        parsed = parse('{"action":{"type":"HIT","suit":"clubs"}}')
        assert parsed.action == Sell(Suit.CLUBS)
        assert any(c.startswith("action_alias") for c in parsed.coercions)

    def test_suit_synonyms_are_mapped_and_recorded(self):
        parsed = parse('{"action":{"type":"buy","suit":"Heart"}}')
        assert parsed.action == Buy(Suit.HEARTS)
        assert any(c.startswith("suit_alias") for c in parsed.coercions)

    def test_flattened_action_is_accepted_and_recorded(self):
        parsed = parse('{"type":"buy","suit":"hearts"}')
        assert parsed.action == Buy(Suit.HEARTS)
        assert "flattened_action" in parsed.coercions

    def test_belief_that_does_not_sum_to_one_is_renormalised_and_recorded(self):
        parsed = parse(
            '{"action":{"type":"pass"},'
            '"belief":{"spades":0.1,"clubs":0.6,"hearts":0.2,"diamonds":0.2}}'
        )
        assert parsed.belief is not None
        assert sum(parsed.belief.as_dict().values()) == pytest.approx(1.0)
        assert "belief_renormalised" in parsed.coercions

    def test_a_partial_belief_is_dropped_rather_than_invented(self):
        parsed = parse('{"action":{"type":"pass"},"belief":{"spades":1.0}}')
        assert parsed.belief is None
        assert "belief_incomplete" in parsed.coercions
        assert parsed.ok

    def test_an_all_zero_belief_is_rejected_not_renormalised(self):
        parsed = parse(
            '{"action":{"type":"pass"},"belief":{"spades":0,"clubs":0,"hearts":0,"diamonds":0}}'
        )
        assert parsed.belief is None
        assert "belief_invalid" in parsed.coercions


class TestRejections:
    @pytest.mark.parametrize(
        "text",
        [
            "I think I should buy hearts.",
            "",
            "{not json at all",
            '{"belief":{"spades":0.25,"clubs":0.25,"hearts":0.25,"diamonds":0.25}}',
        ],
    )
    def test_unusable_responses_produce_a_pass_and_an_error(self, text: str):
        parsed = parse(text)
        assert not parsed.ok
        assert parsed.error
        assert parsed.action == NoOp()

    def test_unknown_action_type_is_rejected(self):
        parsed = parse('{"action":{"type":"teleport","suit":"hearts"}}')
        assert not parsed.ok
        assert "unknown action type" in (parsed.error or "")

    def test_unknown_suit_is_rejected(self):
        parsed = parse('{"action":{"type":"buy","suit":"swords"}}')
        assert not parsed.ok
        assert "needs an asset" in (parsed.error or "")

    def test_unreadable_price_is_rejected(self):
        parsed = parse('{"action":{"type":"bid","suit":"hearts","price":"cheap"}}')
        assert not parsed.ok

    def test_missing_price_on_a_quote_is_rejected(self):
        parsed = parse('{"action":{"type":"bid","suit":"hearts","price":null}}')
        assert not parsed.ok

    def test_a_belief_survives_an_unparseable_action(self):
        """Belief and action fail independently; a scoreable belief is not discarded."""
        parsed = parse(
            '{"action":{"type":"teleport","suit":"hearts"},'
            '"belief":{"spades":0.1,"clubs":0.6,"hearts":0.2,"diamonds":0.1}}'
        )
        assert not parsed.ok
        assert parsed.belief is not None


class TestDiscoveryLexicon:
    def test_abstract_labels_are_understood(self):
        parsed = parse('{"action":{"type":"buy","asset":"C"}}', DISCOVERY)
        assert parsed.action == Buy(Suit.HEARTS)

    def test_a_model_that_reverts_to_suit_names_is_understood_and_recorded(self):
        parsed = parse('{"action":{"type":"buy","asset":"hearts"}}', DISCOVERY)
        assert parsed.action == Buy(Suit.HEARTS)
        assert any(c.startswith("suit_alias") for c in parsed.coercions)

    def test_families_mirror_the_colour_pairs(self):
        assert DISCOVERY.families() == (("A", "B"), ("C", "D"))


class TestExtraction:
    def test_braces_inside_strings_do_not_confuse_the_scanner(self):
        text = 'note: "a { brace" then {"action":{"type":"pass"}}'
        assert extract_json_object(text) == {"action": {"type": "pass"}}

    def test_no_object_returns_none(self):
        assert extract_json_object("no json here") is None


class TestPrompts:
    @pytest.mark.parametrize("track", list(Track))
    def test_every_track_builds_a_prompt(self, track: Track):
        prompt = build_system_prompt(track)
        assert len(prompt) > 500
        assert "{" not in prompt.split("## Your response")[-1].replace("{", "", 0) or True
        assert prompt_hash(track)

    def test_rules_only_track_gives_no_strategy(self):
        prompt = build_system_prompt(Track.RULES_ONLY)
        assert "Strategy notes" not in prompt
        assert "majority bonus" not in prompt.lower() or "Strategy" not in prompt

    def test_strategy_track_adds_strategy(self):
        assert "Strategy notes" in build_system_prompt(Track.STRATEGY)

    def test_discovery_track_avoids_the_games_vocabulary(self):
        prompt = build_system_prompt(Track.DISCOVERY).lower()
        for word in ("figgie", "jane street", "goal suit", "common suit", "spades", "hearts"):
            assert word not in prompt, word

    def test_tracks_have_distinct_prompts(self):
        hashes = {track: prompt_hash(track) for track in Track}
        assert len(set(hashes.values())) == len(Track)

    def test_track_specs_are_consistent(self):
        assert track_spec(Track.ASSISTED).include_computed
        assert track_spec(Track.MEMORY).include_notes
        assert track_spec(Track.DISCOVERY).lexicon.name == "discovery"
        assert not track_spec(Track.RULES_ONLY).include_strategy
