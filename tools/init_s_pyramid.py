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
    model = config(ROOT / "configs/S-pyramid.yml").model
    source, _ = weights(args.baseline)
    missing, unexpected = model.load_state_dict(source, strict=False)
    fresh = {key for key in model.state_dict()
             if key.startswith(("backbone.p3_attention.", "backbone.p4_attention."))}
    if set(missing) != fresh or unexpected:
        raise ValueError(f"Expected a BEAR v1 S checkpoint. Missing {missing}, unexpected {unexpected}")
    with args.output.open("xb") as stream:
        torch.save({"model": model.state_dict(), "last_epoch": -1}, stream)


if __name__ == "__main__":
    main()
