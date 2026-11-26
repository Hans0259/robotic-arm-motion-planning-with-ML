# 多场景专家轨迹采集

## 混合采集：安全直线 + 绕障路径

新增 `--include-straight`，默认输出到独立的 `data/scenes_mixed/`。
原命令和原 `data/scenes/` 继续保持只收直线受阻任务的规则。
混合模式中，直线通过碰撞检查就保存 32 路点直线；受阻时调用 RRTConnect，
成功后重采样并检查。两类保存路径都必须通过插值有效性检查。
比例由有效起终点采样、规划成功率和去重自然决定，不保证 80/20 等固定比例。
`straight_valid` 布尔字段根据最终保存的起终点检查，表示该任务能否直连，
每个完成场景打印两类数量。该标签在断点恢复和数据划分后保留。

启动 CR10 MoveIt 并加载 ROS/工作空间环境后，在本目录运行：

```bash
python3 collect_multiscene.py --include-straight
# 中断恢复，保持与首次运行相同的数量、种子和目录：
python3 collect_multiscene.py --include-straight --resume
```

沿用默认目标 500 场景 × 200 条。采集期间不要同时运行原采集、评估、回放或场景生成。
无需重命名或覆盖旧数据。默认场景种子与旧采集相同，起终点采样分布有所变化。
因此新旧数据并存做实验时，必须统一按 scene_id/布局隔离训练验证测试，不能让新训练集
包含旧验证/测试布局后继续声称是未见场景评估。

采集完成后生成新的划分目录：

```bash
python3 prepare_dataset.py --input data/scenes_mixed --output data/splits_mixed
```

该命令仍要求计划的全部场景完成。训练现有 U-Net（从头训练，独立权重）：

```bash
python -u train_multiscene.py --architecture unet_attention \
  --data data/splits_mixed --output runs/flow_unet_mixed
```

混合任务总体成功率受简单任务占比影响，不能直接对比旧纯绕障成功率。
使用 `straight_valid` 分组评估，并保留旧实验数据、模型与结果。

默认采集 **500 个固定球形障碍物场景，每个 200 条有效轨迹，共 100,000 条**。
这里只新增数据采集与整理代码，不训练或替换模型，也不覆盖上一级已有数据。
复用上一级 `collect_dataset.py` 的 CR10 MoveIt 服务、关节限制、RRTConnect 和插值碰撞检查。

## 运行

终端 1，启动并保持 MoveIt 演示运行：

```bash
source /opt/ros/humble/setup.bash
source ~/dobot_ws/install/setup.bash
export DOBOT_TYPE=cr10
ros2 launch dobot_moveit moveit_demo.launch.py
```

终端 2，加载相同环境，先做小规模试采：

```bash
source /opt/ros/humble/setup.bash
source ~/dobot_ws/install/setup.bash
cd ~/dobot_ws/src/DOBOT_6Axis_ROS2_V4/ml_motion_planning/multi_scene
python3 collect_multiscene.py --num-environments 3 --trajectories-per-environment 5 --output data/smoke/scenes
python3 prepare_dataset.py --input data/smoke/scenes --output data/smoke/splits --val-scenes 1 --test-scenes 1
```

正式采集，默认输出 `multi_scene/data/scenes/`，与试采目录分开：

```bash
python3 collect_multiscene.py
```

每个环境的球体种子为 `1000 + scene_id`，同一环境内固定不变。
起终点使用独立的逐场景随机数生成器；`--seed` 控制起终点，`--scene-seed` 控制布局。
沿用原规则：**只保存起终点有效、直线被阻挡、RRTConnect 成功且重采样后检查有效的轨迹**。
这不是不加筛选的随机任务分布。生成 100,000 条不代表只需要 100,000 次规划尝试。
每个场景默认 10 个球，可用 `--obstacles` 调整。

场景通过共享的 MoveIt Planning Scene 设置。采集期间不要同时运行其他采集、评估、
随机场景或回放脚本，也不要手动修改障碍物，否则会影响场景与标签的一致性。

## 保存与恢复

```text
data/scenes/
  collection.json            # 此次采集的配置
  scene_0000.npz             # 完成的环境，恰好 200 条
  scene_0000.partial.npz     # 最近检查点；完成后保留，用于排查
  ...
  scene_0499.npz
```

每 10 次尝试保存一次原子检查点，包括样本、尝试次数和起终点 RNG 状态。
Ctrl+C 或服务错误退出时也会尝试保存；强制断电最多丢失最近一个检查点间隔。
RRTConnect 本身的内部随机状态不在检查点内，不保证重跑后路径逐点一致。

中断后以相同配置加 `--resume`：

```bash
python3 collect_multiscene.py --resume
```

自定义过目录、数量或种子时，恢复命令也需带回相同参数。
已完成环境会被验证并跳过，未完成环境恢复原布局和已有样本。
默认每个环境最多 10,000 次尝试；未满 200 条时保存 partial 并停止，不静默换环境或少收。
可提高尝试上限继续：

```bash
python3 collect_multiscene.py --resume --max-attempts-per-environment 30000
```

增加上限不保证困难或不可行的布局最终能收满。场景生成失败和 MoveIt 服务错误同样会停止。
同一输出目录的配置不允许混用，请勿同时向同一目录启动两个采集进程。

## 验证与划分

不需要 MoveIt：

```bash
python3 prepare_dataset.py --check-only
python3 prepare_dataset.py
```

先验证 500 个布局互不重复、同场景障碍物一致、每场景 200 条、端点/关节范围/数据形状正确，
并检查同场景起终点对没有精确重复。这里是离线结构检查，不会重新做 MoveIt 碰撞验证。
只合并已完成的 `scene_NNNN.npz`，忽略 partial。随后以种子 42 按**环境**随机划分：

| 文件 | 环境数 | 轨迹数 |
| --- | ---: | ---: |
| `data/splits/train_dataset.npz` | 400 | 80,000 |
| `data/splits/val_dataset.npz` | 50 | 10,000 |
| `data/splits/test_dataset.npz` | 50 | 10,000 |

`split.json` 记录三个集合的场景编号，集合之间无环境交叉。
输出目录必须为空，避免覆盖之前的划分结果。
每条样本保留原有 `start/goal/obstacles/obstacle_mask/trajectory`，增加 `scene_id/scene_seed`。
原有 `RobotTrajectoryDataset` 可以读取合并文件并忽略这两个额外字段。
但上一级训练/评估脚本仍指向旧数据；使用新数据时要显式修改其路径。
同一场景中的不同轨迹不是新的环境。

## 文件与离线测试

- `collect_multiscene.py`：多场景采集入口与断点续采。
- `prepare_dataset.py`：验证完整场景并按场景划分、合并。
- `scene_data.py`：NumPy 数据检查与原子保存。
- `test_multiscene.py`：假规划后端测试，不启动 ROS、不采集真实数据。

```bash
python3 -m unittest -v test_multiscene
```

## U-Net + 障碍物注意力的 Flow Matching 对照实验

借鉴 [CAMPD 第 III 节](https://arxiv.org/html/2510.14615v1#S3) 的序列 U-Net、
独立环境编码与自/交叉注意力。这里仍使用 Flow Matching 速度预测、直线残差表示和
固定首尾，不是完整 CAMPD 扩散模型复现；本轮不增加 CFG、平滑后处理或碰撞损失。

`../unet_flow_model.py` 使用一维卷积编码/解码和跳跃连接，通道为 64/128/256。
30 个中间路点下采样为 15、8，再插值恢复原长度。瓶颈自注意力处理轨迹特征，
交叉注意力以各个球体特征和时间特征为条件。障碍物不先做均值汇总，padding 由 mask
屏蔽；空场景仍可通过时间 token 正常处理。起终点通过全局条件和直线基准输入。

与当前 MLP 比较时，使用相同的数据划分、反向增强、batch size、学习率、EMA 和
约 50,000 次梯度更新。验证损失按 256 条分块加权计算，避免全验证集前向占用显存。
改变的不止参数量，因此结果应解释为结构整体对照，不是注意力单因素消融。

在已有 `dobot_pytorch` 环境中，从本目录训练：

```bash
python -u train_multiscene.py --architecture unet_attention
```

默认使用 `data/splits_completed_164`，权重保存到
`runs/flow_unet_attention_164/flow_model.pth`，不覆盖已有 MLP。需要从头训练，
不能复用 MLP 权重。若输出已存在，用 `--output runs/另一个目录` 指定新目录。
checkpoint 保存 `model_type`，评估入口自动选择结构；无此字段的旧文件按 MLP 加载。

MoveIt 启动后，在相同的 80 个验证任务上评估（种子 0，每场景 5 条，每任务 8 候选）：

```bash
python -u evaluate_multiscene.py --model runs/flow_unet_attention_164/flow_model.pth
```

不要用训练损失代替碰撞成功率。改造尚不保证避障改善，需对比同一验证任务上的
`success_at_1`、`per_candidate_success` 和 `success_at_k`。测试集留作最终评估。

离线验证（不需要 ROS 或 GPU）：

```bash
python -m unittest -v test_unet_flow
```

覆盖真实样本的梯度更新、障碍物条件响应、顺序不变性、padding/空场景、
验证分块等价性、旧新 checkpoint 兼容以及 Euler 采样首尾约束。
