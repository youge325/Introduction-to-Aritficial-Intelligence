# 深度强化学习算法对比实验 - 使用指南

## 目录
- [快速开始](#快速开始)
- [详细使用](#详细使用)
- [实验示例](#实验示例)
- [常见问题](#常见问题)

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 使用自动化脚本（推荐新手）

```bash
python quick_start.py
```

这将自动运行完整的实验流程。

### 3. 手动运行（推荐进阶用户）

#### 训练单个算法
```bash
# DQN on CartPole
python train.py --algo dqn --env CartPole-v1

# PPO on LunarLander
python train.py --algo ppo --env LunarLander-v2

# SAC on LunarLanderContinuous
python train.py --algo sac --env LunarLanderContinuous-v2 --device cuda
```

#### 训练所有算法
```bash
# CartPole环境的所有算法
python train.py --all --env CartPole-v1

# LunarLander环境的所有算法
python train.py --all --env LunarLander-v2
```

#### 生成可视化
```bash
python visualize.py --log_dir logs --save_dir results
```

#### 评估模型
```bash
python evaluate.py --run_dir logs/dqn_CartPole-v1_xxx --n_episodes 100
```

#### 超参数调优
```bash
# 网格搜索
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method grid

# 随机搜索
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method random --n_samples 20
```

## 详细使用

### 训练参数说明

#### train.py 参数
- `--algo`: 算法名称 (dqn, double_dqn, ddpg, ppo, sac, all)
- `--env`: 环境名称 (CartPole-v1, LunarLander-v2, LunarLanderContinuous-v2)
- `--device`: 计算设备 (cpu, cuda)
- `--log_dir`: 日志保存目录

#### visualize.py 参数
- `--log_dir`: 训练日志目录
- `--save_dir`: 可视化结果保存目录

#### evaluate.py 参数
- `--run_dir`: 模型所在目录
- `--n_episodes`: 评估轮数
- `--render`: 是否渲染环境
- `--device`: 计算设备

#### hyperparameter_tuning.py 参数
- `--algo`: 算法名称
- `--env`: 环境名称
- `--method`: 搜索方法 (grid, random)
- `--n_trials`: 每个配置的试验次数
- `--quick_episodes`: 快速评估的轮数
- `--n_samples`: 随机搜索的样本数

### 修改超参数

编辑 `config.py` 文件中的相应配置：

```python
# 修改DQN配置
DQN_CONFIG = {
    'lr': 1e-3,           # 学习率
    'gamma': 0.99,        # 折扣因子
    'batch_size': 64,     # 批次大小
    # ... 其他参数
}

# 修改PPO配置
PPO_CONFIG = {
    'lr': 3e-4,
    'clip_epsilon': 0.2,  # PPO裁剪参数
    # ... 其他参数
}
```

### 添加新环境

1. 在 `config.py` 中添加环境配置：
```python
ENV_CONFIGS = {
    'YourEnv-v0': {
        'max_episodes': 1000,
        'max_steps': 500,
        'target_reward': 250,
    },
}
```

2. 运行训练：
```bash
python train.py --algo ppo --env YourEnv-v0
```

## 实验示例

### 示例1: CartPole基础实验

比较DQN和PPO在CartPole上的表现：

```bash
# 训练DQN
python train.py --algo dqn --env CartPole-v1

# 训练PPO
python train.py --algo ppo --env CartPole-v1

# 生成对比图
python visualize.py
```

### 示例2: LunarLander完整对比

```bash
# 训练所有离散动作算法
python train.py --all --env LunarLander-v2

# 生成报告
python visualize.py

# 查看最佳模型性能
python evaluate.py --run_dir logs/ppo_LunarLander-v2_xxx --n_episodes 100
```

### 示例3: 超参数优化

优化PPO的超参数：

```bash
# 随机搜索20组参数
python hyperparameter_tuning.py \
    --algo ppo \
    --env CartPole-v1 \
    --method random \
    --n_samples 20 \
    --n_trials 3

# 查看结果
cat hyperparameter_tuning/ppo_CartPole-v1_random/results.json
```

### 示例4: GPU加速训练

如果有CUDA GPU：

```bash
# 使用GPU训练SAC
python train.py --algo sac --env LunarLanderContinuous-v2 --device cuda

# 使用GPU进行超参数搜索
python hyperparameter_tuning.py --algo sac --env LunarLanderContinuous-v2 --device cuda
```

## 文件结构说明

```
.
├── algorithms/          # 算法实现
│   ├── dqn.py          # DQN & Double DQN
│   ├── ddpg.py         # DDPG
│   ├── ppo.py          # PPO
│   └── sac.py          # SAC
│
├── utils/              # 工具模块
│   ├── replay_buffer.py    # 经验回放
│   ├── networks.py         # 神经网络
│   └── logger.py           # 日志记录
│
├── config.py           # 配置文件
├── train.py            # 训练脚本
├── evaluate.py         # 评估脚本
├── visualize.py        # 可视化工具
├── hyperparameter_tuning.py  # 超参数调优
├── quick_start.py      # 快速开始脚本
│
├── logs/               # 训练日志（自动创建）
├── results/            # 可视化结果（自动创建）
└── hyperparameter_tuning/  # 调优结果（自动创建）
```

## 输出文件说明

### 训练日志 (logs/)

每次训练会创建一个目录：`{algo}_{env}_{timestamp}/`

包含文件：
- `config.json`: 训练配置
- `results.json`: 训练结果
- `best_model.pth`: 最佳模型
- `final_model.pth`: 最终模型
- `events.out.tfevents.*`: TensorBoard日志

### 可视化结果 (results/)

- `learning_curves_{env}.png`: 学习曲线对比
- `comparison_{env}.png`: 算法性能对比
- `loss_{algo}_{env}.png`: 损失曲线
- `comparison_summary.csv`: 统计表格
- `experiment_report.md`: 实验报告

### 超参数调优 (hyperparameter_tuning/)

- `results.json`: 所有配置的结果
- `hyperparameter_effects.png`: 参数影响图
- `hyperparameter_heatmap.png`: 参数热力图

## 使用TensorBoard

查看训练过程：

```bash
tensorboard --logdir logs/
```

然后在浏览器打开 http://localhost:6006

## 常见问题

### Q1: 训练太慢怎么办？

**方案：**
1. 减少训练轮数（修改 `config.py` 中的 `max_episodes`）
2. 使用GPU（添加 `--device cuda`）
3. 减少评估频率（修改 `COMMON_CONFIG` 中的 `eval_interval`）

### Q2: 内存不足

**方案：**
1. 减小batch size（修改各算法的 `batch_size`）
2. 减小replay buffer大小（修改 `buffer_size`）
3. 使用更小的网络（修改 `hidden_dim`）

### Q3: 算法不收敛

**方案：**
1. 调整学习率（通常降低）
2. 修改探索策略参数
3. 增加训练轮数
4. 运行超参数调优找到更好的配置

### Q4: 如何只测试快速实验？

**方案：**
修改 `config.py`：
```python
ENV_CONFIGS = {
    'CartPole-v1': {
        'max_episodes': 100,  # 减少到100轮
        'max_steps': 500,
        'target_reward': 475,
    },
}
```

### Q5: 可视化中文乱码

**方案：**
安装中文字体或修改 `visualize.py`：
```python
plt.rcParams['font.sans-serif'] = ['Arial']  # 使用英文字体
```

### Q6: Gymnasium环境未安装

**方案：**
```bash
pip install gymnasium[all]
```

### Q7: 如何对比自己实现的算法？

**方案：**
1. 在 `algorithms/` 目录创建新的算法文件
2. 在 `config.py` 添加配置
3. 在 `train.py` 的 `create_agent` 函数添加创建逻辑
4. 运行训练和可视化

## 进阶技巧

### 1. 批量实验

创建批处理脚本：
```bash
# batch_experiments.sh
for algo in dqn ppo; do
    for env in CartPole-v1 LunarLander-v2; do
        python train.py --algo $algo --env $env
    done
done
```

### 2. 自动超参数搜索

使用更高级的超参数优化库（如Optuna）：
```bash
pip install optuna
# 然后修改 hyperparameter_tuning.py 集成Optuna
```

### 3. 分布式训练

使用Ray进行并行训练：
```bash
pip install ray
# 修改训练脚本使用Ray
```

### 4. 模型集成

训练多个模型并集成预测：
```python
# 训练5次
for i in range(5):
    python train.py --algo ppo --env CartPole-v1

# 评估时使用集成
```

## 贡献和扩展

欢迎扩展项目：
- 添加新算法（A3C, Rainbow, TD3等）
- 添加更多环境
- 改进可视化
- 优化训练效率

## 参考资源

- OpenAI Gymnasium: https://gymnasium.farama.org/
- PyTorch RL教程: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
- Stable Baselines3: https://stable-baselines3.readthedocs.io/

## 联系方式

如有问题，请查看README.md或提交issue。
