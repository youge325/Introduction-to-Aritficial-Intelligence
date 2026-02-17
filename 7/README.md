# 深度强化学习算法对比实验

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 🎯 项目简介

本项目实现了一个**完整的深度强化学习算法对比实验框架**，包含四种主流算法的从零实现、训练评估流程、可视化分析工具和超参数调优功能。

### 实现的算法

| 算法 | 类型 | 动作空间 | 特点 |
|------|------|----------|------|
| **DQN** | 值函数 | 离散 | 经典算法，样本效率高 |
| **DDPG** | 策略梯度 | 连续 | 确定性策略，适合连续控制 |
| **PPO** | 策略梯度 | 通用 | 训练稳定，应用广泛 |
| **SAC** | 策略梯度 | 连续 | 最大熵RL，样本效率最高 |

### 支持的环境

- **CartPole-v1**: 经典平衡杆，离散动作，快速训练（5-10分钟）
- **LunarLander-v2**: 月球着陆器，离散动作，中等难度（20-30分钟）
- **LunarLanderContinuous-v2**: 连续动作版本，高难度（40-60分钟）

### 比较维度

1. **训练速度** ⏱️: 达到目标性能所需的episode数
2. **最终性能** 🎯: 最大平均奖励和稳定性
3. **样本效率** 📊: 达到特定性能所需的样本数
4. **训练稳定性** 📈: 方差和收敛性分析
5. **资源消耗** 💻: 训练时间和内存使用
6. **适用性分析** 🔍: 不同环境下的表现对比

## 项目结构

```
.
├── algorithms/           # 算法实现
│   ├── dqn.py           # DQN算法
│   ├── ddpg.py          # DDPG算法
│   ├── ppo.py           # PPO算法
│   └── sac.py           # SAC算法
├── utils/               # 工具函数
│   ├── replay_buffer.py # 经验回放缓冲区
│   ├── networks.py      # 神经网络结构
│   └── logger.py        # 日志记录
├── train.py             # 训练主脚本
├── evaluate.py          # 评估脚本
├── visualize.py         # 可视化工具
├── hyperparameter_tuning.py  # 超参数调优
├── config.py            # 配置文件
└── requirements.txt     # 依赖包
```

## 🚀 快速开始

### 方法1: 自动化脚本（推荐）

**Windows用户:**
```bash
run.bat
```
双击 `run.bat` 文件，选择相应选项即可。

**所有平台:**
```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 测试环境
python test_setup.py

# 3. 运行演示（5分钟快速体验）
python demo.py

# 4. 完整实验（30-60分钟）
python quick_start.py
```

### 方法2: 手动运行

#### 训练单个算法
```bash
# DQN on CartPole
python train.py --algo dqn --env CartPole-v1

# PPO on LunarLander  
python train.py --algo ppo --env LunarLander-v2

# SAC on LunarLanderContinuous (需要更长时间)
python train.py --algo sac --env LunarLanderContinuous-v2 --device cuda
```

#### 训练所有算法
```bash
# CartPole环境的所有适用算法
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
# 随机搜索（推荐，速度快）
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method random --n_samples 20

# 网格搜索（全面但慢）
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method grid
```

#### 使用TensorBoard
```bash
tensorboard --logdir logs/
# 在浏览器打开: http://localhost:6006
```

## 📊 实验结果

训练完成后，将自动生成：

### 可视化结果 (`results/`)
- 📈 学习曲线对比图
- 📊 算法性能对比柱状图  
- 📉 损失曲线
- 📄 实验报告（Markdown格式）
- 📋 统计摘要表格（CSV格式）

### 训练日志 (`logs/`)
- 模型检查点（best_model.pth, final_model.pth）
- 训练配置（config.json）
- 详细结果（results.json）
- TensorBoard日志

详细分析请查看 `results/experiment_report.md`。

## 算法优缺点总结

### DQN
**优点**:
- 样本效率较高（经验回放）
- 适合离散动作空间
- 相对稳定

**缺点**:
- 仅适用于离散动作
- 容易高估Q值
- 需要较大的replay buffer

### DDPG
**优点**:
- 适合连续动作空间
- 样本效率高
- 确定性策略

**缺点**:
- 对超参数敏感
- 训练不稳定
- 容易陷入局部最优

### PPO
**优点**:
- 训练稳定
- 实现简单
- 适用于连续和离散动作

**缺点**:
- 样本效率相对较低
- 需要多次epoch更新
- 计算开销较大

### SAC
**优点**:
- 样本效率高
- 训练稳定
- 自动调节探索

**缺点**:
- 实现复杂
- 计算开销大
- 需要更多超参数
