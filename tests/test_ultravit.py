"""Numerical and stage-order checks for the UltraViT backbone."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultravit_blocks import (ChannelPartitionedMixer, ConvMixer, FullAttentionMixer,
                             SparseMixer, UltraViTBlock, mixer_stage)


def reference_attention(q, k, v):
    scores = q.flatten(2).transpose(1, 2) @ k.flatten(2) / q.size(1) ** 0.5
    values = scores.softmax(-1) @ v.flatten(2).transpose(1, 2)
    return values.transpose(1, 2).reshape_as(v)


class Mixers(unittest.TestCase):
    def test_hybrid_stage_repeats_the_pair(self):
        stage = mixer_stage(32, 3, (ConvMixer, SparseMixer))
        self.assertEqual([type(block.mixer) for block in stage], [ConvMixer, SparseMixer] * 3)
        self.assertEqual(len({id(block.mlp) for block in stage}), 6)
        local = stage[0].mixer
        self.assertEqual(local[1].kernel_size, (5, 5))
        self.assertEqual(local[1].groups, 32)
        x = torch.randn(1, 32, 12, 20)
        actual = stage(x)
        self.assertEqual(actual.shape, x.shape)
        actual.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in stage.parameters()))

    def test_detector_stage_layout(self):
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "tools"))
        from common import config
        backbone = config(root / "configs/S-pyramid.yml").model.backbone.eval()
        self.assertEqual([len(stage.blocks) for stage in backbone.body.stages], [3, 3, 27, 3])
        self.assertIsInstance(backbone.context, torch.nn.Identity)
        baseline = config(root / "configs/S.yml")
        self.assertNotIn("post_stage_repeats", baseline.yaml_cfg["DeepStageHybrid"])
        repeats = [2, 3, 5, 1]
        expected = [(ConvMixer,), (ConvMixer, SparseMixer), (ChannelPartitionedMixer,), (FullAttentionMixer,)]
        self.assertEqual([[type(b.mixer) for b in stage] for stage in backbone.post_stage],
                         [list(mixers) * count for mixers, count in zip(expected, repeats)])
        refined, inputs = [], []
        for stage, post in zip(backbone.body.stages, backbone.post_stage):
            stage.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
            post.register_forward_hook(lambda _, args, out: refined.append(out))
        with torch.inference_mode():
            outputs = backbone(torch.zeros(1, 3, 640, 640))
        for i in range(3):
            self.assertIs(inputs[i + 1], refined[i])
        self.assertEqual([tuple(x.shape[1:]) for x in refined],
                         [(96, 160, 160), (192, 80, 80), (384, 40, 40), (768, 20, 20)])
        self.assertEqual([tuple(x.shape[1:]) for x in outputs], [(256, 80, 80), (256, 40, 40), (256, 20, 20)])

    def test_sparse(self):
        x = torch.randn(2, 192, 80, 80)
        m = SparseMixer(192)
        q, k, v = m.qkv(x).split((16, 16, 48), dim=1)
        self.assertEqual(q.shape, (2, 16, 20, 20))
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
