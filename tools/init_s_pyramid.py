"""Initialize the BEAR v1 S pyramid-attention variant from released S weights."""
import argparse
from pathlib import Path

import torch

from common import ROOT, config, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    source, _ = weights(args.baseline)
    model = config(ROOT / "configs/S-pyramid.yml").model
    # Only the old C5 context is retired; verify the input really is a released-S layout.
    baseline = config(ROOT / "configs/S.yml").model
    baseline.load_state_dict(source, strict=True)
    del baseline
    shared = {k: v for k, v in source.items() if not k.startswith("backbone.context.")}
    missing, unexpected = model.load_state_dict(shared, strict=False)
    fresh = {k for k in model.state_dict() if k.startswith("backbone.post_stage.")}
    if set(missing) != fresh or unexpected:
        raise ValueError(f"Expected released v1 S weights: missing {missing}, unexpected {unexpected}")
    # Make just the new residual branches identity updates on checkpoint transfer.
    # Both the local and the attention mixers end with a pointwise projection.
    for stage in model.backbone.post_stage:
        for block in stage:
            projection = block.mixer[-1] if isinstance(block.mixer, torch.nn.Sequential) else block.mixer.project
            for layer in (projection, block.mlp[-1]):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
    with args.output.open("xb") as stream:
        torch.save({"model": model.state_dict(), "last_epoch": -1}, stream)


if __name__ == "__main__":
    main()
