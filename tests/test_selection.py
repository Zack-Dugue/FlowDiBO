import pytest
import torch

from flowdibo.config import SelectionConfig
from flowdibo.objectives import Box
from flowdibo.selection import select
from flowdibo.targets import Target


@pytest.mark.parametrize("rule", ["mean", "thompson"])
def test_top_ucb_ranks_by_uncertainty_even_with_other_target_rule(rule):
    def ensemble(z):
        return torch.stack((1 - 3 * z[:, 0], 1 + z[:, 0]))

    target = Target(None, ensemble, rule, gamma=1, beta=1, thompson_member=0, version=0)
    z = torch.tensor([[0.0], [1.0]])
    box = Box(torch.zeros(1), torch.ones(1))
    assert target.acquisition(z).argmax().item() == 0
    _, selected, _ = select(z, 1, box, target, SelectionConfig(name="top_ucb"), torch.Generator())
    torch.testing.assert_close(selected, z[1:])
