"""Exercise pooled calibration and flat gradient packets with two real processes."""

import argparse
import copy

import torch
from lm_blaze import Blaze
from torch import nn
from workers import workers


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--cuda", action="store_true")
    device = "cuda" if args.parse_args().cuda else "cpu"
    torch.set_num_threads(1)
    torch.manual_seed(19)
    with workers(True, device) as team:
        assert team.count == 2
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = nn.ModuleList([nn.Linear(5, 7) for _ in range(3)]).to(device, dtype)
        single = copy.deepcopy(model)
        for regrow in [False, True]:
            cfg = {
                "task": "browser",
                "max_sites": 3,
                "initial_rank": 4,
                "budget": 3,
                "steps": 9,
                "warmup": 2,
                "interval": 1,
                "final_steps": 2,
                "regrow": regrow,
            }
            inputs = [torch.randn(6, 5, device=device, dtype=dtype) for _ in range(2)]
            with Blaze(model, **cfg) as b, Blaze(single, **cfg) as reference:
                with b.probe("browser"):
                    model[team.rank](inputs[team.rank]).float().sum().backward()
                for i in range(2):
                    with reference.probe("browser"):
                        single[i](inputs[i]).float().sum().backward()
                profile = team.calibration(b)
                b.select(profile, pooled=True)
                reference.select()
                assert b.ranks == reference.ranks == (4, 4, 0)
                for step in range(9):
                    # Every third step routes both samples to one expert.
                    route = [1, 1] if step % 3 == 0 else [0, 1]
                    if not reference.ranks[1]:
                        route = [0, 0]
                    i = team.rank
                    y = model[route[i]](inputs[i]).float().square().mean()
                    if y.requires_grad:
                        y.backward()
                    for j in range(2):
                        value = single[route[j]](inputs[j]).float().square().mean()
                        if value.requires_grad:
                            (value * 0.5).backward()
                    team.step(b)
                    reference.step()
                    assert b.ranks == reference.ranks
                    for j in range(2):
                        torch.testing.assert_close(model[j](inputs[j]), single[j](inputs[j]))
                assert sum(b.ranks) == 3
                assert (
                    b.info()["report"]["allocations"] == reference.info()["report"]["allocations"]
                    or device == "cuda"
                )
        if team.primary:
            print("Two-worker gradients and ranks match the combined-batch reference.")


if __name__ == "__main__":
    main()
