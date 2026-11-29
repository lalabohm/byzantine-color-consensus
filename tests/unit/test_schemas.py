import pytest
from pydantic import ValidationError

from byzantine_color_consensus.core.schemas import ColorSample, ConsensusResult, Vote


def test_hex_is_normalized_to_lowercase():
    assert ColorSample(hex="#D62828").hex == "#d62828"


@pytest.mark.parametrize("bad", ["d62828", "#d6282", "#zzzzzz", "red"])
def test_invalid_hex_is_rejected(bad):
    with pytest.raises(ValidationError):
        ColorSample(hex=bad)


def test_confidence_must_be_a_probability():
    with pytest.raises(ValidationError):
        Vote(agent_id="AG1", choice="A", confidence=1.5)


def test_agreed_result_needs_a_decision():
    with pytest.raises(ValidationError):
        ConsensusResult(status="agreed", decision=None, n=3, method="absolute_majority")


def test_no_quorum_result_has_no_decision():
    with pytest.raises(ValidationError):
        ConsensusResult(status="no_quorum", decision="A", n=3, method="absolute_majority")


def test_support_cannot_exceed_n():
    with pytest.raises(ValidationError):
        ConsensusResult(status="agreed", decision="A", support=4, n=3, method="absolute_majority")


def test_result_serializes_like_the_readme_json():
    result = ConsensusResult(
        status="agreed",
        decision="rosa",
        support=2,
        n=3,
        dissenters=["AG3"],
        method="absolute_majority",
    )
    data = result.model_dump()
    assert data["status"] == "agreed"
    assert data["dissenters"] == ["AG3"]
    assert data["rounds"] == 1
