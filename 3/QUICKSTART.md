# 快速开始指南

## 安装

1. 安装Python依赖：
```bash
pip install -r requirements.txt
```

2. （可选）安装Graphviz用于计算图可视化：
   - Windows: 从 https://graphviz.org/download/ 下载安装
   - 安装后运行: `pip install graphviz`

## 快速测试

### 1. 测试框架基本功能
```bash
python test_framework.py
```

输出示例：
```
============================================================
深度学习框架测试
============================================================

=== 测试自动微分 ===
✓ 自动微分测试通过!

=== 测试线性层 ===
✓ 线性层测试通过!

...

✓ 所有测试通过!
============================================================
```

### 2. 运行SGD vs Adam对比实验
```bash
python experiment.py
```

这将生成：
- `sgd_vs_adam_comparison.png` - 性能对比图
- （如安装Graphviz）`computation_graph.png` - 计算图可视化

## 使用示例

### 示例1: 简单的前向和反向传播

```python
from autograd import Variable

# 定义变量
x = Variable([2.0], requires_grad=True)
y = Variable([3.0], requires_grad=True)

# 前向计算
z = (x + y) * 2

# 反向传播
z.backward()

print(f"dz/dx = {x.grad}")  # [2.]
print(f"dz/dy = {y.grad}")  # [2.]
```

### 示例2: 构建和训练神经网络

```python
import numpy as np
from autograd import Variable
from layers import Sequential, Linear, ReLU
from optimizer import Adam
from loss import CrossEntropyLoss

# 准备数据
X_train = np.random.randn(100, 10).astype(np.float32)
y_train = np.random.randint(0, 3, size=100)

# 构建模型
model = Sequential(
    Linear(10, 20),
    ReLU(),
    Linear(20, 3)
)

# 设置优化器和损失函数
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss()

# 训练
for epoch in range(10):
    # 前向传播
    X = Variable(X_train, requires_grad=False)
    y_pred = model(X)
    loss = loss_fn(y_pred, y_train)
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # 计算准确率
    acc = np.mean(np.argmax(y_pred.data, axis=1) == y_train)
    print(f"Epoch {epoch+1}: Loss={loss.data:.4f}, Acc={acc:.4f}")
```

### 示例3: 使用不同优化器

```python
from optimizer import SGD, Adam, RMSprop

# SGD with momentum
optimizer1 = SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam
optimizer2 = Adam(model.parameters(), lr=0.001)

# RMSprop
optimizer3 = RMSprop(model.parameters(), lr=0.01)
```

### 示例4: 可视化计算图

```python
from visualize import visualize_graph, print_graph_structure

# 创建一个简单的计算图
x = Variable([1.0], requires_grad=True)
y = model(x)
loss = loss_fn(y, target)

# 打印文本结构
print_graph_structure(loss)

# 生成图片（需要Graphviz）
visualize_graph(loss, filename='my_graph', format='png')
```

## 项目结构

```
第三次实验/
├── autograd.py              # 自动微分和计算图核心
├── layers.py                # 神经网络层
├── optimizer.py             # 优化器
├── loss.py                  # 损失函数
├── visualize.py             # 计算图可视化
├── experiment.py            # SGD vs Adam对比实验
├── test_framework.py        # 测试脚本
├── requirements.txt         # Python依赖
├── README.md               # 完整文档
├── 实验报告.md              # 实验报告
└── QUICKSTART.md           # 本文件
```

## 常见问题

### Q: 如何更改网络结构？

A: 修改`Sequential`中的层：
```python
model = Sequential(
    Linear(input_dim, hidden_dim),
    ReLU(),
    Dropout(0.5),           # 添加Dropout
    BatchNorm1d(hidden_dim), # 添加BatchNorm
    Linear(hidden_dim, output_dim)
)
```

### Q: 如何调整学习率？

A: 在创建优化器时设置：
```python
# SGD
optimizer = SGD(model.parameters(), lr=0.01)

# Adam
optimizer = Adam(model.parameters(), lr=0.001)
```

### Q: 如何切换训练/评估模式？

A:
```python
model.train()  # 训练模式（启用Dropout）
model.eval()   # 评估模式（禁用Dropout）
```

### Q: 为什么计算图可视化不工作？

A: 需要安装Graphviz系统工具和Python包：
1. 下载安装: https://graphviz.org/download/
2. 安装Python包: `pip install graphviz`

## 下一步

- 阅读 `README.md` 了解详细文档
- 查看 `实验报告.md` 了解实验结果
- 修改 `experiment.py` 尝试不同的网络结构和超参数

## 获取帮助

如有问题，请查看：
1. `README.md` - 完整文档
2. `实验报告.md` - 实验说明
3. 代码注释 - 每个文件都有详细注释
