"""ACT(Action Chunking Transformer)确定性版本,针对 8GB 显存。

- 4 路相机共享一个 ResNet18 backbone,取空间特征图铺成视觉 token
- 低维 state 投影为 1 个 token
- Transformer encoder 融合所有 token
- 固定数量的可学习 action query 经 decoder 一次性预测整个 action chunk
CVAE(latent)先不加,确定性 + L1 loss 即可跑通并给出有效基线。
"""
import numpy as np
import torch
import torch.nn as nn
import torchvision


class ACTPolicyNet(nn.Module):
    def __init__(self, state_dim, act_dim_per_step, action_chunk,
                 n_cams=4, d_model=256, nhead=8, enc_layers=4, dec_layers=6,
                 dim_ff=1024, dropout=0.1):
        super().__init__()
        self.action_chunk = action_chunk
        self.act_dim_per_step = act_dim_per_step
        self.d_model = d_model
        self.n_cams = n_cams

        # 共享视觉 backbone(ResNet18 去掉 avgpool/fc,取 layer4 特征图)
        backbone = torchvision.models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # -> [B,512,h,w]
        self.img_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.cam_embed = nn.Parameter(torch.randn(n_cams, d_model) * 0.02)

        self.state_proj = nn.Linear(state_dim, d_model)
        self.state_token = nn.Parameter(torch.randn(1, d_model) * 0.02)

        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout,
                                         batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, enc_layers)
        dec = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout,
                                         batch_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.query = nn.Parameter(torch.randn(action_chunk, d_model) * 0.02)
        self.head = nn.Linear(d_model, act_dim_per_step)
        self.pos = None  # 视觉位置编码按需惰性构建

    def _vis_tokens(self, imgs):
        """imgs: [B, n_cams, 3, H, W] -> [B, n_cams*h*w, d_model]"""
        B, N = imgs.shape[:2]
        x = imgs.flatten(0, 1)                       # [B*N,3,H,W]
        f = self.backbone(x)                         # [B*N,512,h,w]
        f = self.img_proj(f)                         # [B*N,d,h,w]
        _, d, h, w = f.shape
        f = f.flatten(2).transpose(1, 2)             # [B*N,h*w,d]
        f = f.reshape(B, N, h * w, d)
        f = f + self.cam_embed[None, :, None, :]     # 相机编码
        return f.reshape(B, N * h * w, d)

    def forward(self, imgs, state):
        B = state.shape[0]
        vis = self._vis_tokens(imgs)                 # [B, Nhw, d]
        st = (self.state_proj(state)[:, None, :]     # [B,1,d]
              + self.state_token[None])
        tokens = torch.cat([st, vis], dim=1)         # [B, 1+Nhw, d]
        mem = self.encoder(tokens)
        q = self.query[None].expand(B, -1, -1)       # [B, chunk, d]
        dec = self.decoder(q, mem)                   # [B, chunk, d]
        out = self.head(dec)                         # [B, chunk, act_dim]
        return out
