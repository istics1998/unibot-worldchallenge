"""多任务 ACT v2:强化 language 条件。

相比 v1(language 仅作 encoder 的一个 token,信号弱),v2 增加:
1. FiLM 调制:language -> (gamma, beta) 直接调制 decoder 的 action query,
   让 language 强门控动作生成(视觉再强也绕不过这层调制)。
2. language 仍作 encoder token(保留上下文融合)。
3. 训练时可选 language dropout(见 train 脚本),提升对指令的依赖鲁棒性。
"""
import torch
import torch.nn as nn
import clip

from .act_model import ACTPolicyNet


class MultiTaskACTv2(nn.Module):
    def __init__(self, state_dim, act_dim_per_step, action_chunk,
                 n_cams=4, d_model=256, nhead=8, enc_layers=4, dec_layers=6,
                 dim_ff=1024, dropout=0.1, clip_model="ViT-B/32"):
        super().__init__()
        self.action_chunk = action_chunk
        self.act_dim_per_step = act_dim_per_step
        self.d_model = d_model
        self.n_cams = n_cams

        self.base = ACTPolicyNet(state_dim, act_dim_per_step, action_chunk,
                                 n_cams, d_model, nhead, enc_layers, dec_layers, dim_ff, dropout)
        clip_net, _ = clip.load(clip_model, device="cpu", jit=False)
        self.clip_model = clip_net            # 保存整个模型(为了冻结 + state_dict)
        for p in self.clip_model.parameters():
            p.requires_grad = False
        self.clip_model.eval()

        self.lang_proj = nn.Linear(512, d_model)          # language token
        # FiLM:language -> gamma,beta 调制 query
        self.film = nn.Sequential(
            nn.Linear(512, d_model), nn.GELU(),
            nn.Linear(d_model, 2 * d_model))
        # null language embedding(language dropout 时用)
        self.null_lang = nn.Parameter(torch.zeros(512))

    def _encode_lang(self, task_texts, device, drop_mask=None):
        with torch.no_grad():
            tokens = clip.tokenize(task_texts, truncate=True).to(device)
            feat = self.clip_model.encode_text(tokens).float()   # [B,512]
        if drop_mask is not None:
            feat = torch.where(drop_mask[:, None], self.null_lang[None].expand_as(feat), feat)
        return feat

    def forward(self, imgs, state, task_texts, lang_drop_mask=None):
        B = state.shape[0]
        lang_feat = self._encode_lang(task_texts, imgs.device, lang_drop_mask)  # [B,512]

        vis = self.base._vis_tokens(imgs)
        st = self.base.state_proj(state)[:, None, :] + self.base.state_token[None]
        lang_tok = self.lang_proj(lang_feat)[:, None, :]
        enc_in = torch.cat([st, lang_tok, vis], dim=1)
        mem = self.base.encoder(enc_in)

        # FiLM 调制 query
        gamma, beta = self.film(lang_feat).chunk(2, dim=-1)   # each [B,d]
        q = self.base.query[None].expand(B, -1, -1)           # [B,chunk,d]
        q = q * (1 + gamma[:, None, :]) + beta[:, None, :]    # language 门控

        dec = self.base.decoder(q, mem)
        return self.base.head(dec)
