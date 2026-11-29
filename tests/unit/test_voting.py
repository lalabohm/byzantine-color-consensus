import pytest

from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import Vote


def votes(*choices: str) -> list[Vote]:
    return [Vote(agent_id=f"AG{i + 1}", choice=c) for i, c in enumerate(choices)]


def test_professor_example_two_red_one_pink():
    result = simple_majority(votes("vermelho", "vermelho", "rosa"))
    assert result.status == "agreed"
    assert result.decision == "vermelho"
    assert result.support == 2
    assert result.n == 3
    assert result.dissenters == ["AG3"]


def test_unanimity_has_no_dissenters():
    result = simple_majority(votes("A", "A", "A"))
    assert result.decision == "A"
    assert result.support == 3
    assert result.dissenters == []


def test_tie_is_no_quorum():
    result = simple_majority(votes("A", "B"))
    assert result.status == "no_quorum"
    assert result.decision is None


def test_three_way_split_is_no_quorum():
    result = simple_majority(votes("vermelho", "rosa", "laranja"))
    assert result.status == "no_quorum"


def test_plurality_without_absolute_majority():
    ballot = votes("vermelho", "vermelho", "rosa", "laranja", "carmim")
    assert simple_majority(ballot).status == "no_quorum"  # 2/5 is not > 50%
    relaxed = simple_majority(ballot, absolute=False)
    assert relaxed.status == "agreed"
    assert relaxed.decision == "vermelho"
    assert relaxed.method == "plurality"


def test_one_byzantine_out_of_three_is_outvoted():
    # AG3 is Byzantine and votes for the wrong option; n = 3 >= 2f + 1 with f = 1.
    result = simple_majority(votes("A", "A", "B"))
    assert result.decision == "A"


def test_crashed_agent_simply_does_not_vote():
    # AG2 timed out, so only two votes arrive.
    ballot = [Vote(agent_id="AG1", choice="A"), Vote(agent_id="AG3", choice="A")]
    assert simple_majority(ballot).decision == "A"


def test_scores_count_every_choice():
    result = simple_majority(votes("A", "A", "B"))
    assert result.weighted_score == {"A": 2.0, "B": 1.0}


def test_empty_ballot_is_rejected():
    with pytest.raises(ValueError):
        simple_majority([])


def test_duplicate_agent_is_rejected():
    ballot = [Vote(agent_id="AG1", choice="A"), Vote(agent_id="AG1", choice="B")]
    with pytest.raises(ValueError):
        simple_majority(ballot)
