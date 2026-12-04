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
    # C5 now has single-head blocks at the native width. Its old projection,
    # multi-head/SwiGLU blocks and residual scale belong to the released model.
    shared = {k: v for k, v in source.items() if not k.startswith("backbone.context.")}
    missing, unexpected = model.load_state_dict(shared, strict=False)
    fresh = {key for key in model.state_dict()
             if key.startswith(("backbone.c3_block.", "backbone.c4_block.", "backbone.context."))}
    if set(missing) != fresh or unexpected:
        raise ValueError(f"Unexpected transfer mismatch: missing {missing}, unexpected {unexpected}")
    with args.output.open("xb") as stream:
        torch.save({"model": model.state_dict(), "last_epoch": -1}, stream)


if __name__ == "__main__":
    main()
