# 简单深度学习框架

本项目实现了一个简单但功能完整的深度学习框架，包含自动微分、各种神经网络层、优化器和损失函数。

## 📋 项目结构

```
第三次实验/
├── autograd.py          # 自动微分和计算图核心
├── layers.py            # 神经网络层（Linear, ReLU, Dropout, BatchNorm等）
├── optimizer.py         # 优化器（SGD, Adam, RMSprop）
├── loss.py             # 损失函数（MSE, CrossEntropy等）
├── visualize.py        # 计算图可视化
├── experiment.py       # SGD vs Adam对比实验
├── test_framework.py   # 框架测试脚本
└── README.md          # 项目文档
```

## 🚀 核心特性

### 1. 自动微分与计算图
- ✅ 实现了完整的前向传播和反向传播机制
- ✅ 支持动态计算图构建
- ✅ 自动梯度计算（类似PyTorch的Autograd）
- ✅ 支持标量和张量运算

### 2. 神经网络层
- **Linear**: 全连接层（带He初始化）
- **ReLU / Sigmoid / Tanh**: 激活函数
- **Dropout**: 防止过拟合（训练/测试模式切换）
- **BatchNorm1d**: 批归一化层
- **Sequential**: 顺序容器

### 3. 优化器
- **SGD**: 随机梯度下降（支持动量和权重衰减）
- **Adam**: 自适应矩估计优化器
  - 一阶矩（动量）
  - 二阶矩（RMSprop）
  - 偏差修正
- **RMSprop**: 均方根传播

### 4. 损失函数
- **MSELoss**: 均方误差（回归）
- **CrossEntropyLoss**: 交叉熵（多分类）
- **BCELoss**: 二元交叉熵（二分类）
- **L1Loss**: 平均绝对误差

### 5. Bonus功能
- ✅ **计算图可视化**: 使用Graphviz生成计算图
- ✅ **Dropout层**: 实现了dropout正则化
- ✅ **BatchNorm层**: 实现了批归一化

## 📦 安装依赖

```bash
pip install numpy matplotlib graphviz
```

注意：Graphviz可视化需要额外安装系统工具：
- Windows: https://graphviz.org/download/
- Linux: `sudo apt-get install graphviz`
- macOS: `brew install graphviz`

## 🧪 运行测试

### 1. 测试框架基本功能
```bash
python test_framework.py
```

测试内容：
- 自动微分
- 线性层
- 激活函数
- 优化器
- 损失函数
- 完整网络
- 训练循环

### 2. 运行SGD vs Adam对比实验
```bash
python experiment.py
```

实验输出：
- `computation_graph.png`: 计算图可视化
- `sgd_vs_adam_comparison.png`: 性能对比图

## 📊 实验结果

### SGD vs Adam 对比

实验设置：
- 数据集：3分类问题，20维特征，2000样本
- 网络结构：20 → 64 → 32 → 3（带Dropout和BatchNorm）
- 训练轮数：100 epochs
- Batch size: 32

关键发现：
1. **收敛速度**: Adam通常在前期收敛更快
2. **稳定性**: SGD+momentum在后期更稳定
3. **超参数敏感度**: Adam对学习率不太敏感
4. **使用建议**: 
   - 快速原型：使用Adam（lr=0.001）
   - 最终调优：尝试SGD+momentum（lr=0.01, momentum=0.9）

## 💡 核心代码示例

### 1. 构建和训练模型

```python
from autograd import Variable
from layers import Sequential, Linear, ReLU
from optimizer import Adam
from loss import CrossEntropyLoss

# 构建模型
model = Sequential(
    Linear(10, 20),
    ReLU(),
    Linear(20, 5)
)

# 准备数据
X = Variable(X_train, requires_grad=False)
y_pred = model(X)

# 计算损失
loss_fn = CrossEntropyLoss()
loss = loss_fn(y_pred, y_train)

# 反向传播和优化
optimizer = Adam(model.parameters(), lr=0.001)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### 2. 自动微分示例

```python
from autograd import Variable

# 定义变量
x = Variable([2.0], requires_grad=True)
y = Variable([3.0], requires_grad=True)

# 前向计算
z = (x + y) * x  # z = (2 + 3) * 2 = 10

# 反向传播
z.backward()

print(f"dz/dx = {x.grad}")  # dz/dx = y + 2*x = 3 + 4 = 7
print(f"dz/dy = {y.grad}")  # dz/dy = x = 2
```

### 3. 计算图可视化

```python
from visualize import visualize_graph, print_graph_structure

# 创建计算图
x = Variable([1.0], requires_grad=True)
y = model(x)
loss = loss_fn(y, target)

# 打印文本结构
print_graph_structure(loss)

# 生成可视化图
visualize_graph(loss, filename='graph', format='png')
```

## 🔍 Adam优化器详解

Adam（Adaptive Moment Estimation）结合了两种优化技术：

### 更新规则

```
m_t = β₁ * m_{t-1} + (1 - β₁) * g_t        # 一阶矩（动量）
v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²       # 二阶矩（方差）
m̂_t = m_t / (1 - β₁ᵗ)                      # 偏差修正
v̂_t = v_t / (1 - β₂ᵗ)                      # 偏差修正
θ_t = θ_{t-1} - α * m̂_t / (√v̂_t + ε)     # 参数更新
```

### 关键特性

1. **自适应学习率**: 每个参数有独立的学习率
2. **动量机制**: 利用梯度的一阶矩（均值）
3. **RMSprop机制**: 利用梯度的二阶矩（方差）
4. **偏差修正**: 修正初期的偏差

### 默认超参数
- `lr = 0.001`: 学习率
- `β₁ = 0.9`: 一阶矩衰减率
- `β₂ = 0.999`: 二阶矩衰减率
- `ε = 1e-8`: 数值稳定性

## 📈 框架架构

```
┌─────────────────────────────────────────┐
│           Variable (计算图节点)          │
│  - data: 数据                           │
│  - grad: 梯度                           │
│  - _backward: 反向传播函数              │
│  - _prev: 父节点                        │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│            Module (层基类)               │
│  - forward(): 前向传播                   │
│  - parameters(): 返回参数                │
│  - zero_grad(): 清空梯度                 │
└─────────────────────────────────────────┘
                    ↓
┌──────────┬──────────┬──────────┬─────────┐
│  Linear  │   ReLU   │  Dropout │BatchNorm│
└──────────┴──────────┴──────────┴─────────┘
                    ↓
┌─────────────────────────────────────────┐
│          Optimizer (优化器)              │
│  - step(): 更新参数                      │
│  - zero_grad(): 清空梯度                 │
└─────────────────────────────────────────┘
```

## 📝 实现细节

### 1. 前向传播
- 构建动态计算图
- 记录操作和父节点
- 计算输出值

### 2. 反向传播
- 拓扑排序计算图
- 链式法则计算梯度
- 累积梯度到叶节点

### 3. 广播处理
- 自动处理不同形状的张量
- 正确传播梯度

## 🎯 学习要点

1. **计算图**: 理解动态计算图的构建和遍历
2. **自动微分**: 掌握链式法则和梯度累积
3. **优化器**: 理解SGD、Momentum、Adam的区别
4. **正则化**: Dropout和BatchNorm的原理和实现
5. **数值稳定性**: softmax、log等操作的稳定实现

## 📚 参考资料

- PyTorch Autograd: https://pytorch.org/docs/stable/notes/autograd.html
- Adam论文: https://arxiv.org/abs/1412.6980
- Dropout论文: https://jmlr.org/papers/v15/srivastava14a.html
- BatchNorm论文: https://arxiv.org/abs/1502.03167

## 🤝 贡献

欢迎提交问题和改进建议！

## 📄 许可

MIT License
