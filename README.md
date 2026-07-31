# UniBot-V1 Challenge 工作区

宇树 (Unitree) UniBot-V1 挑战赛的工作区。整理了参赛手册链接与官方数据集信息。

## 目录结构

```
unitree/
├── README.md                本文件
├── docs/
│   ├── DATASETS.md          32 个数据集清单 (大小/文件数/链接)
│   ├── DATA_FORMAT.md       LeRobot v3.0 数据格式说明
│   └── MANUAL.md            参赛手册 (需登录访问, 见下方说明)
├── scripts/
│   ├── download.py          按需下载数据集 (走 hf-mirror 镜像)
│   └── setup_env.sh         安装依赖 (huggingface_hub 等)
├── datasets/                下载的数据集软链接/存放位置
├── data/                    工作数据
├── manifest.json            数据集元数据 (脚本生成)
└── hf_api.json              原始 collection API 响应
```

## 数据集概况

- **来源**: [UniBot-V1 Challenge Collection](https://huggingface.co/collections/unitreerobotics/unibot-v1-challenge)
- **数量**: 32 个数据集,全部为 `G1_Dex1_*` 双臂灵巧操作任务
- **格式**: LeRobot `v3.0`,机器人 `unitree_g1`,采样率 30 fps
- **合计大小**: **约 811 GB** (完整下载不现实,建议按需下载)
- **示例任务**: 挂杯子、摆盘子、试管排列、拉拉链、颜色归类、工具箱整理等

完整清单见 [docs/DATASETS.md](docs/DATASETS.md)。

> ⚠️ 磁盘空间提醒:当前分区可用约 48 GB,而全部数据集合计 811 GB。
> 请使用 `scripts/download.py` **按任务选择性下载**,不要一次性拉取全部。

## 快速开始

```bash
# 1. 安装依赖
bash scripts/setup_env.sh

# 2. 查看可下载的数据集
python3 scripts/download.py --list

# 3. 下载单个任务数据集 (走国内镜像 hf-mirror)
python3 scripts/download.py G1_Dex1_HangCup

# 4. 只下载元数据 (meta/, 极小, 用于先了解结构)
python3 scripts/download.py G1_Dex1_HangCup --meta-only
```

## 参赛手册

参赛手册托管在飞书,需登录后访问:
<https://scnhkkqlu12w.feishu.cn/docx/Uz7OdFBcDoqP1dxgH62cHW1CnMh>

该文档为受限文档,无法通过程序匿名抓取。请手动登录飞书查看,
可将关键规则 (任务、评分、时间线) 补充到 [docs/MANUAL.md](docs/MANUAL.md)。
