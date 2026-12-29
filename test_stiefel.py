import itertools

import pytest
import torch
from torch import nn

from stiefel import (StiefelLinear, StiefelOptimizer, error, orthogonalize, tolerance)


def weight(n, k, dtype=torch.float32):
    q = torch.linalg.qr(torch.randn(max(n, k), min(n, k), dtype=dtype))[0]
    return nn.Parameter((q if n >= k else q.T).contiguous())


@pytest.mark.parametrize("shape,method,retraction", list(itertools.product(
    [(6, 6), (20, 5), (5, 20)], ["sgd", "adam"], ["cayley", "qr"])))
def test_stays_orthonormal(shape, method, retraction):
    torch.manual_seed(0)
    p = weight(*shape)
    opt = StiefelOptimizer([p], lr=0.1, method=method, momentum=0.9, retraction=retraction)
    for _ in range(50):
        p.grad = torch.randn_like(p)
        opt.step()
    tall = p if shape[0] >= shape[1] else p.mT
    assert error(p).item() <= tolerance(tall)


def test_refused_step_changes_nothing():
    a, b = weight(5, 2), weight(6, 3)
    opt = StiefelOptimizer([a, b], method="adam")
    a.grad, b.grad = torch.randn(5, 2), torch.full((6, 3), float("nan"))
    before = a.detach().clone()
    with pytest.raises(FloatingPointError):
        opt.step()
    assert torch.equal(a, before) and not opt.state


def test_orthogonalize_gain_conflict_changes_nothing():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    model[1].gain = 2.0
    before = model[0].weight.clone()
    with pytest.raises(ValueError):
        orthogonalize(model)
    assert torch.equal(model[0].weight, before) and type(model[0]) is nn.Linear


def test_search_step_zero_lr_evaluates_once():
    p, calls = weight(5, 3), []
    opt = StiefelOptimizer([p], lr=0.0)
    p.grad = torch.ones(5, 3)

    def loss():
        calls.append(1)
        return p.sum()

    assert opt.search_step(loss)[1] == 0.0 and len(calls) == 1


def test_reload():
    layer = StiefelLinear(10, 4, gain=True)
    other = StiefelLinear(10, 4, gain=True)
    other.load_state_dict(layer.state_dict())
    assert torch.equal(layer.weight, other.weight)
