import pytest
from seedcode.research.diagnostics import summarize_observations


def test_rejected_positive_gain_is_not_discovery():
    row = dict(round="1", episode=0, action="a", family="selection",
               gain=.1, work=100, qualified=False,
               decision={"reasons": ["retention"]})
    result = summarize_observations([row, row])["selection"]
    assert result["attempts"] == 1
    assert result["qualified"] == 0
    assert result["positive_unqualified"] == 1
    assert result["rejection_reasons"]["retention"] == 1


def test_invalid_work_rejected():
    with pytest.raises(ValueError):
        summarize_observations([dict(round="1", episode=0, action="a",
            family="selection", gain=0, work=0, qualified=False)])
