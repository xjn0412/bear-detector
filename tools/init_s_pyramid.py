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
    original = config(ROOT / "configs/S.yml").model
    original.load_state_dict(source, strict=True)
    del original
    model = config(ROOT / "configs/S-pyramid.yml").model
    # The C2 detail bridge and P4/P5 projections retain the released S interface.
    # P3 now receives 256 channels, so initialize its entire projection together.
    shared_prefixes = ("encoder.", "decoder.", "backbone.detail.", "backbone.projections.1.",
                       "backbone.projections.2.")
    shared = {k: v for k, v in source.items()
              if k.startswith(shared_prefixes) or k == "backbone.detail_scale"}
    missing, unexpected = model.load_state_dict(shared, strict=False)
    fresh = {key for key in model.state_dict() if key.startswith(
        ("backbone.stem.", "backbone.stages.", "backbone.downsample.", "backbone.projections.0.")
    )}
    if set(missing) != fresh or unexpected:
        raise ValueError(f"Unexpected transfer mismatch: missing {missing}, unexpected {unexpected}")
    with args.output.open("xb") as stream:
        torch.save({"model": model.state_dict(), "last_epoch": -1}, stream)


if __name__ == "__main__":
    main()
