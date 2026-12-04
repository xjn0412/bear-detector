"""UltraViT spatial mixers from arXiv:2607.23373, Eqs. 8–13 and Fig. 1b."""
from torch import cat, nn
from torch.nn import functional as F
from timm.layers import LayerNorm2d


def single_head(query, key, value):
    """Apply attention over the spatial grid, preserving the value width."""
    batch, channels, height, width = value.shape
    q, k, v = (t.flatten(2).transpose(1, 2).unsqueeze(1) for t in (query, key, value))
    mixed = F.scaled_dot_product_attention(q, k, v)
    return mixed.squeeze(1).transpose(1, 2).reshape(batch, channels, height, width)


class ConvMixer(nn.Sequential):
    """Local spatial mixer, Eqs. 3 and 4."""
    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
            nn.Conv2d(channels, channels, 1),
        )


class SparseMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.value_width = channels // 4
        # Fig. 1b specifies a 1x1 projection with spatial stride four.
        self.qkv = nn.Conv2d(channels, 32 + self.value_width, 1, stride=4)
        self.project = nn.Conv2d(self.value_width, channels, 1)

    def forward(self, x):
        q, k, v = self.qkv(x).split((16, 16, self.value_width), dim=1)
        coarse = single_head(q, k, v)
        return self.project(F.interpolate(coarse, size=x.shape[-2:], mode="nearest"))


class ChannelPartitionedMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attended = channels // 4
        self.qkv = nn.Conv2d(self.attended, 32 + self.attended, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        selected, bypass = x.split((self.attended, x.size(1) - self.attended), dim=1)
        q, k, v = self.qkv(selected).split((16, 16, self.attended), dim=1)
        return self.project(cat((single_head(q, k, v), bypass), dim=1))


class FullAttentionMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=1)
        return self.project(single_head(q, k, v))


class UltraViTBlock(nn.Module):
    """Two pre-normalized residual branches, implementing Eqs. 1 and 2."""
    def __init__(self, channels, mixer):
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.mixer = mixer
        self.norm2 = LayerNorm2d(channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1),
        )

    def forward(self, x):
        y = x + self.mixer(self.norm1(x))
        return y + self.mlp(self.norm2(y))


def mixer_stage(channels, repeats, mixer_types):
    """Repeat the entire bracketed mixer sequence from UltraViT Fig. 1c."""
    return nn.Sequential(*[
        UltraViTBlock(channels, mixer_type(channels))
        for _ in range(repeats) for mixer_type in mixer_types
    ])


class StageDownsample(nn.Sequential):
    """Pointwise, stride-2 depthwise, pointwise, then squeeze-and-excitation."""
    def __init__(self, in_channels, out_channels):
        from timm.layers import SqueezeExcite
        super().__init__(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, 1),
            SqueezeExcite(out_channels, rd_ratio=0.25),
        )
