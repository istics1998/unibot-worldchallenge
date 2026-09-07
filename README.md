# UniBot-V1 Challenge — 通才操作策略(可复现)

宇树 (Unitree) UniBot-V1 挑战赛参赛工作区。训练一个 **单一通才模型**,在
32 个 `G1_Dex1_*` 双臂灵巧操作任务上完成模仿学习,并以 WebSocket 策略服务器
形式部署供官方评测机连接。

模型为 **MTACT (Multi-Task Action Chunking Transformer)**:ResNet18 共享视觉
主干(4 路相机)+ Transformer 编码-解码 + 学习式动作块查询,配 **冻结的 CLIP
文本编码器 (ViT-B/32) + FiLM 条件化** 做任务指令注入。约 21.2M 可训练参数。

> ⚠️ 大文件不入库:`datasets/`(约 18G)、checkpoint(每个 ~821M)均被
> `.gitignore` 排除。clone 后按下方步骤重新下载数据并训练即可复现。

---

## 一键复现

```bash
git clone https://github.com/istics1998/unibot-worldchallenge.git
cd unibot-worldchallenge

bash reproduce.sh all      # env -> data -> train,全自动
# 或分步:
bash reproduce.sh env      # 1) 建 conda 环境 + 装依赖
bash reproduce.sh data     # 2) 下载数据 + 提帧(约 18G)
bash reproduce.sh train    # 3) 训练 base + 增强微调
```

可调环境变量:`CONDA_HOME`(默认 `$HOME/miniconda3`)、`ENV_NAME`(默认
`unibot`)、`MAX_EPS`(每任务提取的最大 episode 数,默认 25)、`HF_ENDPOINT`
(默认 `https://hf-mirror.com`)。

---

## 复现细节

### 1. 环境

- Python 3.10,CUDA 12+(实测 CUDA 13.0),单张支持 AMP 的 NVIDIA GPU。
- 依赖固定版本见 [program/requirements-train.txt](program/requirements-train.txt)。
- CLIP 文本编码器用 OpenAI 官方 `openai-clip`(import 名 `clip`)。首次
  `clip.load("ViT-B/32")` 会从 OpenAI CDN 下载 338MB 权重到 `~/.cache/clip/`,
  需联网。训练时该编码器全程冻结。

### 2. 数据

- 来源:[unitreerobotics on ModelScope / HuggingFace](https://huggingface.co/unitreerobotics)
  的 32 个 `G1_Dex1_*` 数据集,LeRobot v3.0 格式,30 fps。
- 全量约 811G,不现实。复现只取**每任务前若干 episode**(`MAX_EPS=25`),
  实际得到 **32 任务 / 101,895 训练样本 / 约 18G**(纯 jpg,mp4 提帧后删除)。
- 管线([scripts/fetch_task.sh](scripts/fetch_task.sh) +
  [scripts/extract_frames.py](scripts/extract_frames.py)):
  每任务下载 4 路相机 `file-000.mp4` + 标签 parquet → 解码为 320×240 jpg
  存到 `datasets/<task>/frames/ep{eee}/{cam}/{fff}.jpg` → 删 mp4 回收磁盘。
- 4 路相机:`head_stereo_left/right`、`wrist_left/right`。

> 若 hf-mirror 不稳,标签 parquet 可改用 ModelScope 补齐:见
> [scripts/fetch_labels_ms.sh](scripts/fetch_labels_ms.sh)。

### 3. 训练

两阶段([program/train_multitask.py](program/train_multitask.py)):

| 阶段 | 权重产出 | LR | epochs | 增强 | 说明 |
|------|----------|----|--------|------|------|
| base | `multitask_32.pt` | 1e-4 | 40 | 否 | 从零训练,best val 0.0480 |
| 增强微调 r1 | `multitask_32_aug.pt` | 6e-5 | 24 | 是 | 从 base `--init-weights` 暖启动,best val 0.0486 |
| 增强微调 r2 | `multitask_32_aug2.pt` | 4e-5 | 14 | 是 | 从 r1 `--resume` 续训,best val **0.0468**(提交默认) |

关键超参:`--model v2 --control joint --chunk 16 --obs-chunk 2 --batch 8
--stride 2 --lang-drop 0.15`。优化器 AdamW(wd=1e-4)+ 余弦退火 + AMP。L1 loss。
提交默认权重为 `multitask_32_aug2.pt`(三者验证损失最优)。

图像增强(仅训练期,验证用干净图)针对 5 类泛化(光照/位置/背景/干扰物/未见
物体)设计:亮度对比度抖动、HSV 色相饱和度、仿射平移缩放(BORDER_REFLECT_101)、
高斯噪声、轻微模糊。**不做水平翻转**(会破坏左右臂语义)。

`--init-weights` 只加载模型权重、重置优化器与调度器(区别于 `--resume`)。

### 4. 部署(策略服务器)

**协议更新 2026-08-01**:主办方优化通信流程,metadata 改用 `obs_delta_indices`(替代
`data_keys`+`obs_chunk_size`,支持跳帧叠帧)+ `image_resize`(测试端缩放后传输,降低
网络延迟)+ 图像走 JPEG-95 编码。已适配:obs_chunk=2 → offsets `[-1,0]`,图像 resize
到 240×320。旧协议代码存 `demo/unibot_submission.backup_*`。

模型架构/接口在 [demo/unibot_submission/](demo/unibot_submission/) 与
[program/unibot/mt_act_policy.py](program/unibot/mt_act_policy.py) 中,训练不
改动它们。方案二「共享模型多端口」:一个 MTACTPolicy 经 `threading.Lock`
串行化 GPU 前向,服务 N 个端口(8765..8765+N-1),显存 ~2.6-2.85G 恒定。

```bash
cd demo/unibot_submission
export UNIBOT_SUBMISSION_TOKEN=<评测方下发的临时 token>
export UNIBOT_ACT_CKPT=/path/to/checkpoints/multitask_32_aug2.pt
python run_shared.py            # 起 N 端口共享服务
```

自测(官方 client 走完 5 步握手):`program/example/run_client.py`。

### 5. 防失控保护(可选,护真机)

部署侧内置 `SafetyLimiter`([program/unibot/safety.py](program/unibot/safety.py)),
由环境变量 `UNIBOT_SAFETY` 选档,**默认 off,比赛/仿真行为逐字节不变**:

| 模式 | 行为 |
|------|------|
| `off`(默认) | 不处理,原样输出(已验证的提交不受影响) |
| `clamp` | NaN/Inf 兜底 + 各关节钳到示教物理范围 `[min,max]` |
| `full` | 在 clamp 基础上再做速率限制(相邻步 + 首步相对实测位置,杜绝突跳) |

物理限位表 `action_limits.json` 由 [scripts/build_action_limits.py](program/scripts/build_action_limits.py)
扫描全部 32 任务示教数据生成(`min/max/q01/q99` + 数据驱动的 `max_step`),随包发布。
**真机建议 `UNIBOT_SAFETY=full`**;可选 `UNIBOT_SAFETY_MARGIN`(范围外扩比例)。
测试:`python test_safety.py`(off/clamp/full 三档断言)。

### 6. 本地评估 / 可视化(不占显存,CPU 可跑)

- [scripts/eval_all_tasks.py](program/scripts/eval_all_tasks.py) — 跨 32 任务的开环
  单步动作 MAE 汇总,定位强弱任务。当前 aug2:**arm MAE 均值 0.026 rad(~1.5°),
  中位 0.024,最差 PlacePhotoFrame 0.075 / StoreCups 0.061**;夹爪噪声更大。结果存
  [program/eval_all_tasks.json](program/eval_all_tasks.json)。
- [compare_pred_vs_gt.py](program/compare_pred_vs_gt.py) — 单任务单 episode:模型预测
  关节轨迹 vs 真值叠图(开环,衡量单步预测质量,非闭环成功率)。
- [replay_episode.py](program/replay_episode.py) — 4 相机示教录像回放成 WebM。

> 注:以上均为**开环单步**指标(每步用真值观测,不回灌),衡量动作预测质量;
> **闭环任务成功率只有主办方仿真能测**,本地无对应场景资产。

---

## 目录结构

```
unibot-worldchallenge/
├── reproduce.sh                  一键复现(env/data/train/all)
├── program/                      训练代码
│   ├── train_multitask.py        多任务训练主脚本
│   ├── requirements-train.txt    训练依赖(固定版本)
│   ├── unibot/                   策略 + 模型 + 数据集
│   │   ├── mt_act_policy.py      部署用策略(接口稳定)
│   │   └── train/                MTACT v2 模型、数据集、增强
│   └── example/                  官方 client/server 自测样例
├── demo/unibot_submission/       提交包(策略接口规范 + 共享部署 run_shared.py)
├── scripts/                      数据下载 / 提帧 / 校验
│   ├── fetch_task.sh             下单任务最小训练集(hf-mirror)
│   ├── extract_frames.py         解码视频为 jpg
│   ├── fetch_labels_ms.sh        从 ModelScope 补标签 parquet
│   └── build_all_tasks.sh        批量下载+提帧
├── docs/                         数据格式、清单、手册、计划
├── datasets/                     (gitignore) 下载/提帧后的数据
└── gitpush.sh                    经 api.github.com 推送(见下)
```

---

## 备注

- **checkpoint 不在仓库**(每个 ~821M)。复现请重新训练;或由维护者单独提供
  下载链接后放入 `program/checkpoints/`。
- **网络**:本工作区所在网络 `github.com` 直连不通但 `api.github.com` 可达,
  故 [gitpush.sh](gitpush.sh) 通过 GitHub Git Data API 推送。一般环境用普通
  `git push` 即可,此脚本非复现必需。
- 数据集完整清单见 [docs/DATASETS.md](docs/DATASETS.md);LeRobot 格式说明见
  [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)。
