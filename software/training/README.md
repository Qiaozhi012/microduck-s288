# MicroDuck S288

| 任务 | Task ID |
| --- | --- |
| 速度跟踪 | `Mjlab-Velocity-Flat-S288-MicroDuck` |
| 跌倒恢复 | `Mjlab-StandUp-Flat-S288-MicroDuck` |
| 行走与跌倒恢复 | `Mjlab-VelStand-Flat-S288-MicroDuck` |
| 坐下站立 | `Mjlab-SitStand-Flat-S288-MicroDuck` |
| GroundPick | `Mjlab-GroundPick-Flat-S288-MicroDuck` |
| 翻跟头（前滚翻） | `Mjlab-Roulade-Flat-S288-MicroDuck` |

六项任务的训练与回放共用 S288 U1 Rotor PD + M6，Kp15/Kd45，减速比 288.35，延迟 3–6 个物理步。7.5 V 下输出轴力矩上限为 0.572 N·m，5.852 rad/s 后线性降至 10.9 rad/s 时为零。

启动时按 [MicroDuck 方向表](src/mjlab_microduck/tasks/biased_backlash.py) 将 12 个被动关节限位平移 ±2°，总行程保持 4°。颈部俯仰轴与 UniRex 反向，限位为 [0°, +4°]，头部俯仰为 [−4°, 0°]。头部偏航、滚转保留 ±2°。每个物理子步对 14 个主动关节计算 `sum(max(abs(qdot) - 7, 0)^2)`，按控制周期取平均。第 0、500、1000 轮权重分别为 −0.05、−0.1、−0.2。

前滚翻另外保留躯干俯仰角速度惩罚（阈值 7 rad/s，权重 −0.1），与主动关节超速惩罚分别计算。

新配置建议从头训练。已发布的 ONNX 和真机部署仍为 M4/Kd0，复现旧训练请使用 Git 提交 `6be1d8d`。

将示例中的任务 ID 换成上表对应值。

```bash
uv sync --locked
uv run python -m mjlab.scripts.train Mjlab-Velocity-Flat-S288-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 5
uv run python -m mjlab.scripts.train Mjlab-Velocity-Flat-S288-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 5000
```

[训练与回放教程](../../docs/TRAIN_GUIDE.md) · 当前导出脚本仅适用于速度跟踪。

CPU 配置回归：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --with pytest pytest tests/ -q`。
