"""Numerical checks for the three spatial mixers and the two residual paths."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultravit_blocks import ChannelPartitionedMixer, FullAttentionMixer, SparseMixer, UltraViTBlock


def reference_attention(q, k, v):
    scores = q.flatten(2).transpose(1, 2) @ k.flatten(2) / q.size(1) ** 0.5
    values = scores.softmax(-1) @ v.flatten(2).transpose(1, 2)
    return values.transpose(1, 2).reshape_as(v)


class Mixers(unittest.TestCase):
    def test_sparse(self):
        x = torch.randn(2, 192, 12, 20)
        m = SparseMixer(192)
        q, k, v = m.qkv(x).split((16, 16, 48), dim=1)
        self.assertEqual(q.shape, (2, 16, 3, 5))
        coarse = reference_attention(q, k, v)
        expected = m.project(coarse.repeat_interleave(4, 2).repeat_interleave(4, 3))
        torch.testing.assert_close(m(x), expected)

    def test_partition(self):
        x = torch.randn(2, 384, 4, 5)
        m = ChannelPartitionedMixer(384)
        q, k, v = m.qkv(x[:, :96]).split((16, 16, 96), dim=1)
        expected = m.project(torch.cat((reference_attention(q, k, v), x[:, 96:]), dim=1))
        torch.testing.assert_close(m(x), expected)

    def test_full_and_residuals(self):
        x = torch.randn(2, 768, 4, 5)
        block = UltraViTBlock(768, FullAttentionMixer(768))
        q, k, v = block.mixer.qkv(block.norm1(x)).chunk(3, dim=1)
        y = x + block.mixer.project(reference_attention(q, k, v))
        torch.testing.assert_close(block(x), y + block.mlp(block.norm2(y)))


if __name__ == "__main__":
    unittest.main()
