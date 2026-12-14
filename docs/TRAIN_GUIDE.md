# MicroDuck S288 训练

| 任务 | Task ID |
| --- | --- |
| 速度跟踪 | `Mjlab-Velocity-Flat-S288-MicroDuck` |
| 跌倒恢复 | `Mjlab-StandUp-Flat-S288-MicroDuck` |
| 行走与跌倒恢复 | `Mjlab-VelStand-Flat-S288-MicroDuck` |
| 坐下站立 | `Mjlab-SitStand-Flat-S288-MicroDuck` |
| GroundPick | `Mjlab-GroundPick-Flat-S288-MicroDuck` |
| 翻跟头（前滚翻） | `Mjlab-Roulade-Flat-S288-MicroDuck` |

六项任务的训练与回放共用 S288 U1 Rotor PD + M6，Kp15/Kd45，减速比 288.35，延迟 3–6 个物理步。7.5 V 下输出轴力矩上限为 0.572 N·m，5.852 rad/s 后线性降至 10.9 rad/s 时为零。

启动时按 [MicroDuck 方向表](../software/training/src/mjlab_microduck/tasks/biased_backlash.py) 将 12 个被动关节限位平移 ±2°，总行程保持 4°。颈部俯仰轴与 UniRex 反向，限位为 [0°, +4°]，头部俯仰为 [−4°, 0°]。头部偏航、滚转保留 ±2°。每个物理子步对 14 个主动关节计算 `sum(max(abs(qdot) - 7, 0)^2)`，按控制周期取平均。第 0、500、1000 轮权重分别为 −0.05、−0.1、−0.2。

前滚翻另外保留躯干俯仰角速度惩罚（阈值 7 rad/s，权重 −0.1），与主动关节超速惩罚分别计算。

新配置建议从头训练。已发布的 ONNX 和真机部署仍为 M4/Kd0，复现旧训练请使用 Git 提交 `6be1d8d`。

下文以速度跟踪为例，其他任务替换 TASK_ID。

## 环境安装

在 Linux / NVIDIA CUDA 训练电脑上运行，使用 Python 3.12：

```bash
cd software/training
uv sync --locked
TASK_ID=Mjlab-Velocity-Flat-S288-MicroDuck
```

## 先做短测试，再正式训练

```bash
uv run python -m mjlab.scripts.train "$TASK_ID" \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run python -m mjlab.scripts.train "$TASK_ID" \
  --env.scene.num-envs 4096 --agent.max-iterations 5000
```

默认 seed 42，使用 TensorBoard，无需 W&B 账号。日志位于 `logs/rsl_rl/microduck_s288_velocity/<run>/`。

```bash
uv run tensorboard --logdir logs/rsl_rl/microduck_s288_velocity --port 6006
```

## Play 和继续训练

用自己的实际 checkpoint 路径替换示例：

```bash
uv run python -m mjlab.scripts.play "$TASK_ID" \
  --checkpoint-file /path/to/model_4999.pt --num-envs 1 --viewer native

uv run python -m mjlab.scripts.train "$TASK_ID" \
  --env.scene.num-envs 4096 --agent.resume True \
  --agent.load-run YOUR_RUN_DIRECTORY --agent.load-checkpoint model_2500.pt \
  --agent.max-iterations 5000
```

`load-run` 是本任务日志目录下的运行文件夹名。`max-iterations` 是本次追加的迭代数，不是累计迭代终点。仓库附带部署 ONNX；继续训练和 play 需要 PT，PT 没有提交到 Git。

## 导出带归一化的 ONNX（仅速度跟踪）

```bash
uv run python scripts/export.py \
  --checkpoint-file /path/to/model_4999.pt \
  --onnx-file ../deployment/teleop/scripts/models/my_walk.onnx
```

脚本调用 mjlab runner，导出 `actor(normalizer(obs))`，核对 61→14 维接口并附加 S288 metadata。不要只转换 MLP 权重。

内置部署入口固定校验已发布策略的 SHA256。自行训练后，需要在完成数值对比和仿真检查后，同步更新 ONNX、同名 manifest 以及 `deploy_microduck_s288_velocity.py` 中的模型哈希。不能仅重命名其他任务的模型来绕过匹配检查。

## 速度跟踪配方

- 原鸭头 MJCF，保留原部件、质量、惯量和被动传动关节。
- actor 61D / critic 76D，14D action，scale=1，50 Hz，无动作低通。
- 速度跟踪奖励包括 upright std=`sqrt(0.5)`、weight=2；airtime 0.125–0.300s、weight=3；腿部限位邻近惩罚；超过 7 rad/s 的速度惩罚及原权重课程。
- 头部指令和范围课程开启；部署键盘入口的 head command 固定零。
- PPO、命令分布、DR、termination 和其他课程保留；完整配置见 `tests/fixtures/velocity_baseline.json`，奖励表见下方链接。

[奖励与课程](05_reinforcement_learning/recipe.md) · [控制接口](05-control-contract.md) · [历史 M4 验证](10-local-validation.md)
