"""基线策略网络:obs_chunk 展平 -> MLP -> action_chunk 展平。

仅用于验证训练管线端到端可跑通(数据→归一化→前后向→loss 下降)。
正式模型(含图像编码器的 ACT / Diffusion / VLA)后续替换,数据契约不变。
"""
import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=512, layers=3):
        super().__init__()
        dims = [obs_dim] + [hidden] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, act_dim)

    def forward(self, x):
        return self.head(self.backbone(x))
