# 深度强化学习算法对比 - 快速参考

## 📋 项目清单

### 核心文件 (15个)

#### 算法实现 (5个)
- ✅ `algorithms/dqn.py` - DQN & Double DQN
- ✅ `algorithms/ddpg.py` - DDPG
- ✅ `algorithms/ppo.py` - PPO  
- ✅ `algorithms/sac.py` - SAC
- ✅ `algorithms/__init__.py` - 算法模块初始化

#### 工具模块 (4个)
- ✅ `utils/replay_buffer.py` - 经验回放缓冲区
- ✅ `utils/networks.py` - 神经网络定义
- ✅ `utils/logger.py` - 日志记录工具
- ✅ `utils/__init__.py` - 工具模块初始化

#### 主要脚本 (6个)
- ✅ `config.py` - 配置文件
- ✅ `train.py` - 训练脚本 (主要)
- ✅ `evaluate.py` - 评估脚本
- ✅ `visualize.py` - 可视化工具
- ✅ `hyperparameter_tuning.py` - 超参数调优
- ✅ `demo.py` - 快速演示

#### 辅助文件 (4个)
- ✅ `quick_start.py` - 自动化脚本
- ✅ `test_setup.py` - 环境测试
- ✅ `requirements.txt` - 依赖列表
- ✅ `.gitignore` - Git配置

#### 文档 (4个)
- ✅ `README.md` - 项目说明
- ✅ `USAGE.md` - 详细使用指南
- ✅ `PROJECT_SUMMARY.md` - 项目总结
- ✅ `QUICK_REFERENCE.md` - 本文件

---

## 🚀 5分钟快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 测试环境
python test_setup.py

# 3. 运行演示 (5分钟)
python demo.py

# 4. 完整实验 (可选，30-60分钟)
python quick_start.py
```

---

## 📝 常用命令速查

### 训练

```bash
# 单个算法
python train.py --algo dqn --env CartPole-v1

# 所有算法
python train.py --all --env CartPole-v1

# 使用GPU
python train.py --algo sac --env LunarLanderContinuous-v2 --device cuda
```

### 评估

```bash
# 评估模型
python evaluate.py --run_dir logs/dqn_CartPole-v1_xxx --n_episodes 100

# 可视化评估
python evaluate.py --run_dir logs/ppo_CartPole-v1_xxx --render
```

### 可视化

```bash
# 生成所有图表
python visualize.py

# 指定目录
python visualize.py --log_dir logs --save_dir results
```

### 超参数调优

```bash
# 网格搜索
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method grid

# 随机搜索 (更快)
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method random --n_samples 20
```

---

## 🎯 算法选择指南

| 环境 | 动作空间 | 推荐算法 | 训练时间 | 样本效率 |
|------|----------|----------|----------|----------|
| CartPole-v1 | 离散 | DQN, PPO | 5-10分钟 | 高 |
| LunarLander-v2 | 离散 | DQN, PPO | 15-30分钟 | 中-高 |
| LunarLanderContinuous-v2 | 连续 | DDPG, SAC | 30-60分钟 | 高 |

### 算法特点速查

**DQN**
- 🟢 简单易用
- 🟢 样本效率高  
- 🔴 仅限离散动作

**PPO**
- 🟢 训练稳定
- 🟢 通用性强
- 🟡 样本效率中等

**DDPG**
- 🟢 连续动作
- 🟡 训练不太稳定
- 🔴 对超参数敏感

**SAC**
- 🟢 样本效率最高
- 🟢 训练最稳定
- 🔴 实现最复杂

---

## 📊 输出文件位置

```
项目根目录/
├── logs/                    # 训练日志
│   └── {algo}_{env}_{time}/
│       ├── config.json
│       ├── results.json
│       ├── best_model.pth
│       └── events.out.tfevents.*
│
├── results/                 # 可视化结果
│   ├── learning_curves_*.png
│   ├── comparison_*.png
│   ├── comparison_summary.csv
│   └── experiment_report.md
│
└── hyperparameter_tuning/   # 调优结果
    └── {algo}_{env}/
        ├── results.json
        └── hyperparameter_effects.png
```

---

## 🔧 配置修改

### 修改训练轮数

编辑 `config.py`:
```python
ENV_CONFIGS = {
    'CartPole-v1': {
        'max_episodes': 500,  # 修改这里
    }
}
```

### 修改超参数

```python
DQN_CONFIG = {
    'lr': 1e-3,          # 学习率
    'gamma': 0.99,       # 折扣因子
    'batch_size': 64,    # 批次大小
}
```

---

## 🐛 故障排除

### 问题: CUDA out of memory
```bash
# 方案1: 使用CPU
python train.py --device cpu

# 方案2: 减小batch size
# 编辑config.py，减小batch_size
```

### 问题: 训练不收敛
```bash
# 运行超参数搜索
python hyperparameter_tuning.py --algo ppo --method random --n_samples 20
```

### 问题: 环境未安装
```bash
pip install gymnasium[all]
```

---

## 📈 性能基准

### CartPole-v1 (500 episodes)

| 算法 | 平均奖励 | 训练时间 | 样本效率 |
|------|----------|----------|----------|
| DQN | ~490 | 5分钟 | ⭐⭐⭐⭐ |
| PPO | ~480 | 8分钟 | ⭐⭐⭐ |

### LunarLander-v2 (1000 episodes)

| 算法 | 平均奖励 | 训练时间 | 样本效率 |
|------|----------|----------|----------|
| DQN | ~200 | 20分钟 | ⭐⭐⭐⭐ |
| PPO | ~220 | 25分钟 | ⭐⭐⭐ |

*以上数据基于CPU训练*

---

## 📚 学习路径

### 初学者
1. ✅ 运行 `demo.py` 理解基本流程
2. ✅ 阅读 `algorithms/dqn.py` 学习DQN
3. ✅ 修改超参数观察影响
4. ✅ 尝试其他算法

### 进阶用户
1. ✅ 实现自定义环境
2. ✅ 添加新算法 (TD3, A3C)
3. ✅ 优化训练效率
4. ✅ 分布式训练

---

## 💡 最佳实践

### 1. 开始新实验
```bash
# 先快速测试
python demo.py

# 再完整训练
python train.py --algo ppo --env CartPole-v1
```

### 2. 对比算法
```bash
# 训练所有算法
python train.py --all --env CartPole-v1

# 生成对比
python visualize.py
```

### 3. 优化超参数
```bash
# 先随机搜索
python hyperparameter_tuning.py --method random --n_samples 20

# 基于结果网格搜索
python hyperparameter_tuning.py --method grid
```

---

## 🔗 有用链接

- **Gymnasium文档**: https://gymnasium.farama.org/
- **PyTorch教程**: https://pytorch.org/tutorials/
- **TensorBoard**: `tensorboard --logdir logs/`

---

## ✅ 检查清单

训练前:
- [ ] 安装所有依赖
- [ ] 运行 `test_setup.py`
- [ ] 查看 `config.py` 确认参数

训练中:
- [ ] 监控训练日志
- [ ] 使用TensorBoard可视化
- [ ] 定期保存检查点

训练后:
- [ ] 运行评估
- [ ] 生成可视化
- [ ] 分析结果
- [ ] 保存最佳模型

---

## 📞 获取帮助

1. 查看 `USAGE.md` 详细文档
2. 运行 `python test_setup.py` 诊断问题
3. 查看 `PROJECT_SUMMARY.md` 了解项目

---

**快速参考版本**: 1.0  
**最后更新**: 2025年11月18日
