"""多任务 ACT:在原 ACT 基础上加 language 编码器(CLIP text tower,冻结)。

forward(imgs, state, task_texts) -> action_chunk
  task_texts: batch 的任务名列表 ["G1_Dex1_HangCup", ...]
  CLIP text 编码后取 [CLS] token,加入 encoder 输入(state token 后、vis token 前)
"""
import torch
import torch.nn as nn
import clip  # openai-clip

from .act_model import ACTPolicyNet


class MultiTaskACT(nn.Module):
    def __init__(self, state_dim, act_dim_per_step, action_chunk,
                 n_cams=4, d_model=256, nhead=8, enc_layers=4, dec_layers=6,
                 dim_ff=1024, dropout=0.1, clip_model="ViT-B/32"):
        super().__init__()
        self.action_chunk = action_chunk
        self.act_dim_per_step = act_dim_per_step
        self.d_model = d_model
        self.n_cams = n_cams

        # 复用单任务 ACT 的视觉 + state 编码(不含 language)
        self.base = ACTPolicyNet(state_dim, act_dim_per_step, action_chunk,
                                 n_cams, d_model, nhead, enc_layers, dec_layers, dim_ff, dropout)
        # CLIP text encoder(冻结)
        clip_net, _ = clip.load(clip_model, device="cpu", jit=False)
        self.clip_model = clip_net  # 保存整个模型(为了冻结参数)
        for p in self.clip_model.parameters():
            p.requires_grad = False
        self.clip_model.eval()
        # CLIP 输出 512 维(ViT-B/32),投影到 d_model
        self.lang_proj = nn.Linear(512, d_model)

    def forward(self, imgs, state, task_texts):
        """
        imgs: [B, n_cams, 3, H, W]
        state: [B, state_dim]
        task_texts: list of str, len=B
        """
        B = state.shape[0]
        # 视觉 token
        vis = self.base._vis_tokens(imgs)           # [B, Nhw, d]
        # state token
        st = (self.base.state_proj(state)[:, None, :]
              + self.base.state_token[None])         # [B,1,d]
        # language token(冻结 CLIP)
        with torch.no_grad():
            tokens = clip.tokenize(task_texts, truncate=True).to(imgs.device)
            lang_feat = self.clip_model.encode_text(tokens).float()    # [B,512]
        lang = self.lang_proj(lang_feat)[:, None, :] # [B,1,d]
        # 拼接:state + lang + vis
        enc_in = torch.cat([st, lang, vis], dim=1)  # [B, 2+Nhw, d]
        mem = self.base.encoder(enc_in)
        q = self.base.query[None].expand(B, -1, -1)
        dec = self.base.decoder(q, mem)
        return self.base.head(dec)
