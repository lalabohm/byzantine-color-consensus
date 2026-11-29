import pytest

from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.core.schemas import Vote

AGENTS = ["AG1", "AG2", "AG3"]


def votes(*choices):
    return [Vote(agent_id=f"AG{i + 1}", choice=c) for i, c in enumerate(choices)]


def test_everyone_starts_with_weight_one():
    assert ReputationTracker(AGENTS).weights == {"AG1": 1.0, "AG2": 1.0, "AG3": 1.0}


def test_dissenter_loses_weight_and_the_others_keep_it():
    tracker = ReputationTracker(AGENTS, beta=0.6)
    result = tracker(votes("A", "A", "B"))
    assert result.decision == "A"
    assert tracker.weights == {"AG1": 1.0, "AG2": 1.0, "AG3": pytest.approx(0.6)}


def test_always_wrong_agent_is_quarantined():
    tracker = ReputationTracker(AGENTS, beta=0.6, min_weight=0.05)
    for _ in range(10):
        tracker(votes("A", "A", "B"))
    assert tracker.weights["AG3"] < 0.05  # 0.6 ** 6 ~ 0.047
    assert tracker.quarantined == {"AG3"}


def test_quarantined_votes_no_longer_count():
    tracker = ReputationTracker(AGENTS, beta=0.6, min_weight=0.05)
    for _ in range(6):
        tracker(votes("A", "A", "B"))
    # The two honest agents now disagree. Without quarantine, AG3 would break the tie.
    result = tracker(votes("A", "B", "B"))
    assert result.status == "no_quorum"


def test_a_trusted_agent_can_outweigh_two_distrusted_ones():
    tracker = ReputationTracker(AGENTS, beta=0.2)
    tracker(votes("A", "B", "A"))  # AG2 drops to 0.2
    tracker(votes("A", "A", "B"))  # AG3 drops to 0.2
    result = tracker(votes("A", "B", "B"))  # 1.0 against 0.4
    assert result.decision == "A"
    assert result.support == 1


def test_weighted_tie_is_no_quorum_and_changes_nothing():
    tracker = ReputationTracker(["AG1", "AG2"])
    result = tracker(votes("A", "B"))
    assert result.status == "no_quorum"
    assert tracker.weights == {"AG1": 1.0, "AG2": 1.0}


def test_unknown_agent_is_rejected():
    with pytest.raises(ValueError):
        ReputationTracker(["AG1"])(votes("A", "A"))


def test_duplicate_vote_is_rejected():
    tracker = ReputationTracker(AGENTS)
    with pytest.raises(ValueError):
        tracker([Vote(agent_id="AG1", choice="A"), Vote(agent_id="AG1", choice="A")])


def test_min_weight_must_be_below_one():
    with pytest.raises(ValueError):
        ReputationTracker(AGENTS, min_weight=1.0)


@pytest.mark.parametrize("beta", [0.0, 1.0, 1.5])
def test_beta_must_be_between_zero_and_one(beta):
    with pytest.raises(ValueError):
        ReputationTracker(AGENTS, beta=beta)
