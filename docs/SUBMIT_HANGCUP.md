# 单任务提交指引 · G1_Dex1_HangCup(ACT 基线)

单任务为**不计分调试通道**(手册 §4.1),用于验证真机链路。计分需通才模型跑全 32 任务。

## 模型现状

- 架构:ACT(ResNet18 共享视觉 + Transformer enc-dec + chunk 头),确定性,L1 loss
- 训练:96 episodes,40 epoch,**best val 0.0136**(收敛良好,无过拟合)
- 控制空间:`joint` | obs_chunk=2 | action_chunk=16
- checkpoint:`program/checkpoints/act_hangcup.pt`
- 本地验证:`run_client` 5 步全过,无 ACTION REJECTED;GPU 延迟预热后首步 43ms、稳态 ~30ms

## 提交前:平台侧操作(需要你的账号,我做不了)

1. 邮件到 `challenge_support@unitree.com` 注册团队,拿**登录 Token**(手册 §3.1)
2. 登录 <https://unibot.unitree.com>,「我的主页」→「提交模型」提交模型信息,等管理员确认
3. 预约真机时段(§3.3),每队每日一个
4. 「我的提交」→「提交测试」→ 选「**不计分测试(Single Task)**」→ 选 HangCup → 提交
5. 通过后系统生成唯一**提交 Token**(与登录 Token 不同)

## 部署:启动推理服务(单任务通常 1 个端口)

```bash
source /home/ist/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab45
cd /home/ist/桌面/unitree/program

# 用平台下发的正式提交 token 替换 <token>
UNIBOT_SUBMISSION_TOKEN=<token> \
UNIBOT_ACT_CKPT=checkpoints/act_hangcup.pt \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python run_act_server.py 8765
```

- 服务会打印 metadata 并监听 8765,保持运行等评测器连入
- 建议用 `tmux`/`screen` 守护,避免终端关闭中断
- **网络**:确保服务器能被平台访问(公网 IP 或内网穿透),防火墙放行 8765
- **多机器人计分**时须起 8765..8765+N-1 连续端口(见 README §3.5),单任务调试一般单端口即可

## 本地自测(部署前先跑一遍)

```bash
# 终端 A:起服务(GPU)
UNIBOT_VAL_GPU=1 UNIBOT_SUBMISSION_TOKEN=dev-token \
UNIBOT_ACT_CKPT=checkpoints/act_hangcup.pt python run_act_server.py 8765
# 终端 B:模拟评测器
UNIBOT_SUBMISSION_TOKEN=dev-token python example/run_client.py
# 出现 All steps passed validation 即正常
```

## 已知局限(下一步改进)

- 单任务模型,**不能计分**;计分需扩到全 32 任务通才模型
- state-only + 图像的确定性 ACT,未用 language 指令、未加 CVAE
- 训练分辨率 320×240(接口输入 480×640,推理时会 resize 对齐)
- 仅用了本地 96 episodes(完整数据 1043 episodes),扩充数据可提升表现
