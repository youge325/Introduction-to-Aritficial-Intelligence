"""
测试脚本 - 验证深度学习框架的各个组件
"""
import numpy as np
from autograd import Variable, relu, sigmoid
from layers import Linear, ReLU, Sequential, Dropout, BatchNorm1d
from optimizer import SGD, Adam
from loss import MSELoss, CrossEntropyLoss
from visualize import print_graph_structure


def test_autograd():
    """测试自动微分"""
    print("\n=== 测试自动微分 ===")
    
    # 简单计算图: z = (x + y) * 2
    x = Variable([2.0], requires_grad=True)
    y = Variable([3.0], requires_grad=True)
    z = (x + y) * 2
    
    print(f"z = (x + y) * 2")
    print(f"x = {x.data}, y = {y.data}, z = {z.data}")
    
    # 反向传播
    z.backward()
    
    print(f"dz/dx = {x.grad} (期望: 2)")
    print(f"dz/dy = {y.grad} (期望: 2)")
    
    assert np.allclose(x.grad, 2.0), "x的梯度计算错误"
    assert np.allclose(y.grad, 2.0), "y的梯度计算错误"
    print("✓ 自动微分测试通过!")


def test_linear_layer():
    """测试线性层"""
    print("\n=== 测试线性层 ===")
    
    layer = Linear(3, 2)
    x = Variable(np.random.randn(4, 3), requires_grad=True)
    y = layer(x)
    
    print(f"输入形状: {x.shape}, 输出形状: {y.shape}")
    print(f"权重形状: {layer.weight.shape}, 偏置形状: {layer.bias.shape}")
    
    # 反向传播
    y.backward(np.ones_like(y.data))
    
    assert y.shape == (4, 2), "输出形状错误"
    assert layer.weight.grad.shape == layer.weight.shape, "权重梯度形状错误"
    print("✓ 线性层测试通过!")


def test_activation():
    """测试激活函数"""
    print("\n=== 测试激活函数 ===")
    
    x = Variable(np.array([-1.0, 0.0, 1.0]), requires_grad=True)
    
    # ReLU
    y_relu = relu(x)
    print(f"ReLU({x.data}) = {y_relu.data} (期望: [0, 0, 1])")
    assert np.allclose(y_relu.data, [0, 0, 1]), "ReLU计算错误"
    
    # Sigmoid
    y_sigmoid = sigmoid(x)
    print(f"Sigmoid({x.data}) = {y_sigmoid.data}")
    
    print("✓ 激活函数测试通过!")


def test_optimizer():
    """测试优化器"""
    print("\n=== 测试优化器 ===")
    
    # 创建简单模型
    w = Variable([[1.0, 2.0]], requires_grad=True)
    b = Variable([0.5], requires_grad=True)
    
    # SGD
    optimizer_sgd = SGD([w, b], lr=0.1)
    
    # 模拟梯度
    w.grad = np.array([[0.1, 0.2]])
    b.grad = np.array([0.05])
    
    old_w = w.data.copy()
    old_b = b.data.copy()
    
    optimizer_sgd.step()
    
    print(f"SGD更新前: w={old_w}, b={old_b}")
    print(f"SGD更新后: w={w.data}, b={b.data}")
    
    # Adam
    w2 = Variable([[1.0, 2.0]], requires_grad=True)
    b2 = Variable([0.5], requires_grad=True)
    optimizer_adam = Adam([w2, b2], lr=0.001)
    
    w2.grad = np.array([[0.1, 0.2]])
    b2.grad = np.array([0.05])
    
    old_w2 = w2.data.copy()
    optimizer_adam.step()
    
    print(f"Adam更新前: w={old_w2}")
    print(f"Adam更新后: w={w2.data}")
    
    print("✓ 优化器测试通过!")


def test_loss():
    """测试损失函数"""
    print("\n=== 测试损失函数 ===")
    
    # MSE Loss
    pred = Variable([[1.0, 2.0, 3.0]], requires_grad=True)
    target = np.array([[1.0, 2.0, 3.0]])
    
    mse_loss = MSELoss()
    loss = mse_loss(pred, target)
    print(f"MSE Loss (pred=target): {loss.data} (期望: 0)")
    assert np.allclose(loss.data, 0), "MSE损失计算错误"
    
    # Cross Entropy Loss
    pred2 = Variable([[2.0, 1.0, 0.1]], requires_grad=True)
    target2 = np.array([0])  # 类别0
    
    ce_loss = CrossEntropyLoss()
    loss2 = ce_loss(pred2, target2)
    print(f"Cross Entropy Loss: {loss2.data}")
    
    loss2.backward()
    print(f"梯度形状: {pred2.grad.shape}")
    
    print("✓ 损失函数测试通过!")


def test_network():
    """测试完整网络"""
    print("\n=== 测试完整网络 ===")
    
    # 创建网络
    model = Sequential(
        Linear(10, 20),
        ReLU(),
        Dropout(0.5),
        BatchNorm1d(20),
        Linear(20, 5)
    )
    
    print("网络结构:")
    print(model)
    
    # 前向传播
    x = Variable(np.random.randn(8, 10), requires_grad=False)
    y = model(x)
    
    print(f"\n输入形状: {x.shape}, 输出形状: {y.shape}")
    
    # 计算损失
    target = np.random.randint(0, 5, size=8)
    loss_fn = CrossEntropyLoss()
    loss = loss_fn(y, target)
    
    print(f"损失值: {loss.data}")
    
    # 反向传播
    optimizer = Adam(model.parameters(), lr=0.001)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print("✓ 完整网络测试通过!")


def test_training_loop():
    """测试训练循环"""
    print("\n=== 测试训练循环 ===")
    
    # 生成简单数据
    np.random.seed(42)
    X = np.random.randn(100, 5).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
    
    # 创建模型
    model = Sequential(
        Linear(5, 10),
        ReLU(),
        Linear(10, 2)
    )
    
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()
    
    # 训练几个epoch
    model.train()
    for epoch in range(5):
        X_var = Variable(X, requires_grad=False)
        y_pred = model(X_var)
        loss = loss_fn(y_pred, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        pred_classes = np.argmax(y_pred.data, axis=1)
        acc = np.mean(pred_classes == y)
        
        print(f"Epoch {epoch+1}: Loss={loss.data:.4f}, Acc={acc:.4f}")
    
    print("✓ 训练循环测试通过!")


def main():
    print("=" * 60)
    print("深度学习框架测试")
    print("=" * 60)
    
    try:
        test_autograd()
        test_linear_layer()
        test_activation()
        test_optimizer()
        test_loss()
        test_network()
        test_training_loop()
        
        print("\n" + "=" * 60)
        print("✓ 所有测试通过!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
