# UniBot-V1 挑战赛 · 完赛计划

> 目标:训练一个双臂灵巧操作策略,按官方接口封装为 `PolicyService`,通过评测器在 N 台机器人上的评测。
> 状态基线(2026-07-22):**全 32 任务通才训练正在进行中**,`MTACTPolicy` + `run_mt_server.py` 就绪。

---

## 0 · 当前进度

- [x] 盘点官方数据集:32 个 `G1_Dex1_*`,LeRobot v3.0,合计约 811 GB(见 [DATASETS.md](DATASETS.md))
- [x] 克隆提交模板 [program/](../program/),读懂接口规范(见 [program/README.zh.md](../program/README.zh.md))
- [x] 参考实现端到端跑通(joint + ee,`isaaclab45` / Python 3.10)
- [x] **参赛手册要点已整理**(见 [MANUAL.md](MANUAL.md)):**仅通才赛道、单模型全 32 任务**;joint/ee 自定;N 台机器人待通知,8765 起连续端口
- [x] 下载并跑通 `G1_Dex1_HangCup`:数据加载器 + 相机映射层 + 回放策略,client 校验通过
- [x] 视角核对:4 路相机对齐抽帧完成(见下 §1.1),**左右对应待肉眼终确认**
- [x] **全 32 任务 schema 完全一致**:unitree_g1/v3.0/30fps,state/action/相机 key 与形状一致
- [x] **控制空间定为 `joint` 起步**
- [x] **训练管线骨架跑通**(state-only, GPU),ACT 架构落地(ResNet18 + Transformer enc-dec + chunk)
- [x] **单任务 HangCup 含视觉训练收敛**:`act_hangcup.pt` (best val 0.0136)
- [x] **3 任务多模型验证收敛**:`multitask_3_v2.pt` (659MB)
- [x] **MTACTPolicy 封装完成**:`unibot/mt_act_policy.py` + `run_mt_server.py`
- [x] **全 32 任务通才训练已启动**(详见 §2 · 阶段 C):
  - 32 任务全部加载,共 101,895 样本(stride=2)
  - 图片 resize 240×320,匹配推理分辨率
  - batch=8, GPU 显存仅用 ~2GB,RTX 4060 绰绰有余
  - 预计 ~25 小时完成 40 epoch

### 手册确认的关键结论(已解除阻塞)
- **全评 32 个**:计分评测单次须含全部 32 任务,且同一模型 → **必须做通才模型**,单任务不计分。
- **joint vs ee**:参赛者自定,模型用哪个设哪个。
- **N**:组委会另行通知;须暴露 8765 起 N 个连续端口,每端口独立稳定。
- 评分:每任务 10 次(5 类泛化×2),≤180s/次;排名 = 总平均成功率 > 步骤分 > 提交时间。

---

## 1 · 关键约束(来自模板 README)

| 维度 | 约束 |
|---|---|
| 接口 | policy 类需暴露 `metadata`(属性)、`get_action(obs)`、`reset()` |
| 控制空间 | `joint`(关节目标 [7]×2)或 `ee`(末端位姿 [6]×2),**二选一互斥** |
| 观测 | 4 路相机 `cam_*_high`/`cam_*_wrist`(480×640×3 uint8)+ 低维状态 + `observation.language` |
| 时序维度 | 所有张量带前置维度:obs `T_o`、action `T_a`(chunk) |
| Token | `metadata.token` + 每步 `meta.token`,来自 `UNIBOT_SUBMISSION_TOKEN` |
| 部署 | 暴露从 8765 起的 **N 个连续端口**,每端口独立稳定完成一台机器人的 episode |
| 成绩可信度 | 记录每步时延与动作统计规律性,需保持推理时延平滑、无异常离群值 |

### ⚠️ 已发现的坑:观测 key 命名不一致(已建映射层)
- **数据集**:`observation.images.head_stereo_left/right`、`wrist_left/right`
- **提交接口**:`observation.images.cam_left_high/cam_right_high`、`cam_left_wrist/cam_right_wrist`
- 已在 [program/unibot/mapping.py](../program/unibot/mapping.py) 建映射层。另一坑:**gripper 在数据里是标量 `()`,接口要 `[1]`**,加载器已归一化。

### 1.1 视角核对结果(G1_Dex1_HangCup,episode 0)
- 4 路相机分辨率均 **640×480 → HWC `[480,640,3]`**,与接口一致 ✅
- 时间对齐(用 episode 元数据 `from_timestamp`),取 episode 中点 @107 帧
- 相似度:头部双目 left/right = **0.675**(同场景);两腕 = **−0.149**(视角独立);头 vs 腕 = 0.27
- 拓扑可确认:**2 头 + 2 腕**,符合 4 相机布局
- ✅ **左右对应已肉眼核对确认(2026-07-19)**:头部双目 left/right → 两 high 位,腕部 left/right 左右手无接反。[mapping.py](../program/unibot/mapping.py) 映射定稿。

---

## 2 · 阶段计划

### 阶段 A · 手册与规则对齐(阻塞项,最优先)
- [ ] 登录飞书,把任务清单、评分标准、时间线、算力/提交次数限制回填到 [MANUAL.md](MANUAL.md)
- [ ] 确认组委会实际评测的任务子集(32 个全评 or 抽评?)——决定训练资源分配
- [ ] 确认 `control_space` 偏好(joint vs ee)、`N`(端口/机器人数)、单步时延上限
- [ ] 领取/确认提交 token 发放流程

### 阶段 B · 数据准备
- [x] 全部 32 个任务已下载并提帧完成(约 21 GB,含 jpg 帧 + parquet)
- [x] 所有任务的 info/stats 已通读,字段一致性已确认
- [x] 数据加载器 + 相机 key 映射已实现
- [x] 训练图片 resize 策略:训练时 resize 240×320 以匹配推理

### 阶段 C · 模型与训练
- [x] **全 32 任务 schema 完全一致**:unitree_g1/v3.0/30fps,state/action/相机 key 与形状一致
- [x] **控制空间定为 `joint` 起步**
- [x] **训练管线骨架跑通**(state-only, GPU)
- [x] **接入图像编码器,ACT 架构落地**(ResNet18 + Transformer enc-dec + chunk 头)
- [x] `obs_chunk=2 / action_chunk=16`
- [x] **单任务 HangCup 含视觉训练收敛**:`act_hangcup.pt` (best val 0.0136)
- [x] **3 任务多模型验证**:`multitask_3_v2.pt` (659MB)
- [x] **MultiTaskACTv2 架构**:CLIP language 编码 + FiLM 调制,8GB 显存可训
- [~~] **全 32 任务通才模型训练中**:
  - 32 任务全部加载:101,895 样本(stride=2),train 96,801 / val 5,094
  - MultiTaskACTv2(CLIP+FiLM,21.2M 可训,CLIP 冻结),batch=8, 240×320 图片
  - **epoch 0 已完成:best val L1 = 0.1422**(权重已备份 `multitask_32_ep0.bak`)
  - ⚠️ 2026-07-22 21:00 修复:曾有 **3 个重复训练进程**同时写同一 log/ckpt(互相截断+抢 GPU),已全杀,重启为**单进程 `--resume`** 续训
  - ~37 min/epoch,40 epoch ≈ 25h,预计完成 2026-07-23 晚间
  - 检查点:val 改善时自动保存到 `checkpoints/multitask_32.pt`

> 💻 **算力约束**:本机 RTX 4060 Laptop **仅 8GB 显存**。实测训练峰值仅 2.25GB,绰绰有余。

### 阶段 D · 接入提交接口
- [x] **MTACTPolicy 封装**已完成(`unibot/mt_act_policy.py`):
  - 支持 per-task 归一化 + 平均统计回退
  - 接收 `observation.language` 自然语言指令
  - 预热、反归一化、action chunk 输出
- [x] **部署服务** `run_mt_server.py` 就绪
- [ ] 待模型训练完成后,用真实权重替换,本地 `run_server + run_client` 回归

### 阶段 E · 部署与提交
- [ ] 实现 N 端口部署(优先「每端口独立进程」最稳;显存够用,模型推理仅 1.7GB)
- [ ] 验证 8765..8765+N-1 全部可从外部访问、各端口 episode 状态隔离
- [ ] 压测每步推理时延,削峰去毛刺(成绩可信度指标)
- [ ] 写入正式 token,server 保持在线待评测器连入
- [ ] 按手册要求完成正式提交

---

## 3 · 里程碑(估算 · 手册补全后校准)

| 里程碑 | 交付物 | 状态 |
|---|---|---|
| M0 规则对齐 | MANUAL.md 补全、任务子集与 control_space 确定 | ❌ 阻塞 |
| M1 数据打通 | 32 个任务可加载+可视化,相机映射验证 | ✅ |
| M2 单任务模型 | 单任务收敛,离线指标达标 | ✅ |
| M3 接口打通 | MyPolicy(=MTACTPolicy)通过本地 client 回归 | ✅ 代码就绪,待 checkpoint |
| M4 多任务覆盖 | 32 任务模型训练收敛 | 🔄 进行中(~25h) |
| M5 部署就绪 | N 端口稳定在线,时延达标 | ❌ |
| M6 正式提交 | 按手册完成提交 | ❌ |

---

## 4 · 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 磁盘仅 9.2 GB 可用 | 训练读写空间不足 | 已删除原始 mp4 释放空间;训练仅写 checkpoint(<1GB) |
| 相机 key 命名不一致 | 部署时观测对不上,动作全错 | ✅ 映射层已实现并确认 |
| 手册规则未知(飞书) | 计划方向可能偏 | M0 为阻塞项,先投入训练不等待 |
| 多端口显存不足 | N 份模型装不下 | 推理仅 1.7GB,8GB 显存可装 4 个副本+30%余量 |
| 推理时延毛刺 | 影响成绩可信度 | chunk 推理、预热、固定 batch、去除随机分支 |
| Python 3.14(base)缺 wheel | 环境装不上 | 统一用 `isaaclab45`(Py3.10),已验证可用 |

---

## 5 · 下一步(立即可做)

1. ✅ **全 32 任务训练已启动** ← 当前重点
2. ⏳ 模型训练完成后运行 `run_mt_server.py` 验证端到端
3. 登录飞书补全 [MANUAL.md](MANUAL.md) —— 解除阻塞项
4. 准备正式 token,按手册提交
