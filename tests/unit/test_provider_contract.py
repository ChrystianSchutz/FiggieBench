"""The provider-facing request and response contract."""

from __future__ import annotations

from figgiebench.providers.base import LLMRequest, LLMResponse

WITH_BELIEF = {
    "type": "object",
    "properties": {"action": {"type": "string"}, "belief": {"type": "object"}},
}
WITHOUT_BELIEF = {"type": "object", "properties": {"action": {"type": "string"}}}


def make_request(**kwargs) -> LLMRequest:
    base = {"system": "rules", "user": "position", "schema": WITH_BELIEF}
    return LLMRequest(**{**base, **kwargs})


class TestCacheKey:
    def test_identical_requests_share_a_key(self):
        assert make_request().cache_key == make_request().cache_key

    def test_a_different_schema_is_a_different_question(self):
        """A belief was asked for in one and not the other: not the same call."""
        assert make_request().cache_key != make_request(schema=WITHOUT_BELIEF).cache_key

    def test_key_order_in_the_schema_does_not_matter(self):
        reordered = {"properties": WITH_BELIEF["properties"], "type": "object"}
        assert make_request().cache_key == make_request(schema=reordered).cache_key

    def test_every_sampling_parameter_is_part_of_the_key(self):
        baseline = make_request().cache_key
        assert make_request(temperature=1.0).cache_key != baseline
        assert make_request(top_p=0.5).cache_key != baseline
        assert make_request(max_output_tokens=99).cache_key != baseline
        assert make_request(reasoning_effort="high").cache_key != baseline

    def test_the_prompt_hash_covers_the_system_prompt_alone(self):
        assert make_request().prompt_hash == make_request(user="elsewhere").prompt_hash
        assert make_request().prompt_hash != make_request(system="strategy").prompt_hash


class TestTruncation:
    def test_a_length_stop_is_truncation(self):
        assert LLMResponse(text="", finish_reason="length").truncated
        assert LLMResponse(text="", finish_reason="max_tokens").truncated

    def test_a_normal_stop_is_not(self):
        assert not LLMResponse(text="", finish_reason="stop").truncated
        assert not LLMResponse(text="").truncated
