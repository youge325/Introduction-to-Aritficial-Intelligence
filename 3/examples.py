"""
简单示例 - 演示框架的基本用法
"""
import numpy as np
from autograd import Variable
from layers import Sequential, Linear, ReLU, Dropout
from optimizer import SGD, Adam
from loss import MSELoss, CrossEntropyLoss


def example1_basic_autograd():
    """示例1: 基本的自动微分"""
    print("\n" + "="*60)
    print("示例1: 基本的自动微分")
    print("="*60)
    
    # 定义变量
    x = Variable([2.0], requires_grad=True)
    y = Variable([3.0], requires_grad=True)
    
    # 前向计算: z = (x + y) * x
    z = (x + y) * x
    
    print(f"\n计算: z = (x + y) * x")
    print(f"其中 x = {x.data[0]}, y = {y.data[0]}")
    print(f"结果: z = {z.data[0]}")
    
    # 反向传播
    z.backward()
    
    print(f"\n自动计算的梯度:")
    print(f"∂z/∂x = {x.grad[0]}  (理论值: y + 2*x = 3 + 4 = 7)")
    print(f"∂z/∂y = {y.grad[0]}  (理论值: x = 2)")


def example2_linear_regression():
    """示例2: 线性回归"""
    print("\n" + "="*60)
    print("示例2: 线性回归")
    print("="*60)
    
    # 生成数据: y = 2x + 1 + noise
    np.random.seed(42)
    X = np.random.randn(100, 1).astype(np.float32)
    y_true = 2 * X + 1 + np.random.randn(100, 1).astype(np.float32) * 0.1
    
    # 创建模型
    model = Linear(1, 1)
    
    # 使用SGD优化
    optimizer = SGD(model.parameters(), lr=0.01)
    loss_fn = MSELoss()
    
    print("\n训练线性回归模型...")
    print("目标: 学习 y = 2x + 1")
    
    # 训练
    for epoch in range(100):
        # 前向传播
        X_var = Variable(X, requires_grad=False)
        y_pred = model(X_var)
        loss = loss_fn(y_pred, y_true)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}: Loss = {loss.data:.6f}")
    
    # 显示学到的参数
    w = model.weight.data[0, 0]
    b = model.bias.data[0]
    print(f"\n学到的参数:")
    print(f"权重 w = {w:.4f} (目标: 2.0)")
    print(f"偏置 b = {b:.4f} (目标: 1.0)")


def example3_classification():
    """示例3: 分类任务"""
    print("\n" + "="*60)
    print("示例3: 多分类任务")
    print("="*60)
    
    # 生成数据
    np.random.seed(42)
    n_samples = 300
    n_features = 10
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # 创建3个简单的决策规则
    y = np.zeros(n_samples, dtype=np.int32)
    y[X[:, 0] > 0.5] = 0
    y[(X[:, 0] <= 0.5) & (X[:, 1] > 0)] = 1
    y[(X[:, 0] <= 0.5) & (X[:, 1] <= 0)] = 2
    
    print(f"\n数据集: {n_samples} 样本, {n_features} 特征, {n_classes} 类别")
    
    # 创建网络
    model = Sequential(
        Linear(n_features, 20),
        ReLU(),
        Linear(20, n_classes)
    )
    
    print("\n网络结构:")
    print(model)
    
    # 使用Adam优化
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()
    
    print("\n开始训练...")
    
    # 训练
    for epoch in range(50):
        # 前向传播
        X_var = Variable(X, requires_grad=False)
        y_pred = model(X_var)
        loss = loss_fn(y_pred, y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        pred_classes = np.argmax(y_pred.data, axis=1)
        accuracy = np.mean(pred_classes == y)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Loss = {loss.data:.4f}, Accuracy = {accuracy:.4f}")
    
    print(f"\n最终准确率: {accuracy:.4f}")


def example4_compare_optimizers():
    """示例4: 比较不同优化器"""
    print("\n" + "="*60)
    print("示例4: 比较SGD和Adam")
    print("="*60)
    
    # 生成数据
    np.random.seed(42)
    X = np.random.randn(200, 5).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
    
    print(f"\n数据集: 二分类问题, 200样本, 5特征")
    
    # 测试SGD
    print("\n--- 使用SGD ---")
    model_sgd = Sequential(Linear(5, 10), ReLU(), Linear(10, 2))
    optimizer_sgd = SGD(model_sgd.parameters(), lr=0.01, momentum=0.9)
    loss_fn = CrossEntropyLoss()
    
    for epoch in range(30):
        X_var = Variable(X, requires_grad=False)
        y_pred = model_sgd(X_var)
        loss = loss_fn(y_pred, y)
        
        optimizer_sgd.zero_grad()
        loss.backward()
        optimizer_sgd.step()
        
        if (epoch + 1) % 10 == 0:
            acc = np.mean(np.argmax(y_pred.data, axis=1) == y)
            print(f"Epoch {epoch+1}: Loss = {loss.data:.4f}, Acc = {acc:.4f}")
    
    sgd_final_acc = acc
    
    # 测试Adam
    print("\n--- 使用Adam ---")
    model_adam = Sequential(Linear(5, 10), ReLU(), Linear(10, 2))
    optimizer_adam = Adam(model_adam.parameters(), lr=0.001)
    
    for epoch in range(30):
        X_var = Variable(X, requires_grad=False)
        y_pred = model_adam(X_var)
        loss = loss_fn(y_pred, y)
        
        optimizer_adam.zero_grad()
        loss.backward()
        optimizer_adam.step()
        
        if (epoch + 1) % 10 == 0:
            acc = np.mean(np.argmax(y_pred.data, axis=1) == y)
            print(f"Epoch {epoch+1}: Loss = {loss.data:.4f}, Acc = {acc:.4f}")
    
    adam_final_acc = acc
    
    print(f"\n对比结果:")
    print(f"SGD  最终准确率: {sgd_final_acc:.4f}")
    print(f"Adam 最终准确率: {adam_final_acc:.4f}")


def example5_dropout_effect():
    """示例5: Dropout的效果"""
    print("\n" + "="*60)
    print("示例5: Dropout防止过拟合")
    print("="*60)
    
    # 生成容易过拟合的小数据集
    np.random.seed(42)
    X_train = np.random.randn(50, 20).astype(np.float32)
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(np.int32)
    
    X_test = np.random.randn(100, 20).astype(np.float32)
    y_test = (X_test[:, 0] + X_test[:, 1] > 0).astype(np.int32)
    
    print(f"\n训练集: 50样本 (容易过拟合)")
    print(f"测试集: 100样本")
    
    # 不使用Dropout
    print("\n--- 不使用Dropout ---")
    model1 = Sequential(
        Linear(20, 50), ReLU(),
        Linear(50, 50), ReLU(),
        Linear(50, 2)
    )
    optimizer1 = Adam(model1.parameters(), lr=0.001)
    loss_fn = CrossEntropyLoss()
    
    model1.train()
    for epoch in range(50):
        X_var = Variable(X_train, requires_grad=False)
        y_pred = model1(X_var)
        loss = loss_fn(y_pred, y_train)
        
        optimizer1.zero_grad()
        loss.backward()
        optimizer1.step()
    
    # 评估
    model1.eval()
    train_pred = model1(Variable(X_train, requires_grad=False))
    train_acc = np.mean(np.argmax(train_pred.data, axis=1) == y_train)
    
    test_pred = model1(Variable(X_test, requires_grad=False))
    test_acc = np.mean(np.argmax(test_pred.data, axis=1) == y_test)
    
    print(f"训练准确率: {train_acc:.4f}")
    print(f"测试准确率: {test_acc:.4f}")
    print(f"过拟合程度: {train_acc - test_acc:.4f}")
    
    # 使用Dropout
    print("\n--- 使用Dropout ---")
    model2 = Sequential(
        Linear(20, 50), ReLU(), Dropout(0.5),
        Linear(50, 50), ReLU(), Dropout(0.5),
        Linear(50, 2)
    )
    optimizer2 = Adam(model2.parameters(), lr=0.001)
    
    model2.train()
    for epoch in range(50):
        X_var = Variable(X_train, requires_grad=False)
        y_pred = model2(X_var)
        loss = loss_fn(y_pred, y_train)
        
        optimizer2.zero_grad()
        loss.backward()
        optimizer2.step()
    
    # 评估
    model2.eval()
    train_pred = model2(Variable(X_train, requires_grad=False))
    train_acc2 = np.mean(np.argmax(train_pred.data, axis=1) == y_train)
    
    test_pred = model2(Variable(X_test, requires_grad=False))
    test_acc2 = np.mean(np.argmax(test_pred.data, axis=1) == y_test)
    
    print(f"训练准确率: {train_acc2:.4f}")
    print(f"测试准确率: {test_acc2:.4f}")
    print(f"过拟合程度: {train_acc2 - test_acc2:.4f}")
    
    print(f"\nDropout改善: {(test_acc2 - test_acc):.4f}")


def main():
    print("="*60)
    print("深度学习框架 - 使用示例")
    print("="*60)
    
    examples = [
        ("基本自动微分", example1_basic_autograd),
        ("线性回归", example2_linear_regression),
        ("多分类任务", example3_classification),
        ("优化器比较", example4_compare_optimizers),
        ("Dropout效果", example5_dropout_effect)
    ]
    
    print("\n可用示例:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"{i}. {name}")
    print("0. 运行所有示例")
    
    choice = input("\n请选择要运行的示例 (0-5): ")
    
    try:
        choice = int(choice)
        if choice == 0:
            for name, func in examples:
                func()
        elif 1 <= choice <= len(examples):
            examples[choice-1][1]()
        else:
            print("无效选择!")
    except ValueError:
        print("请输入数字!")
    except KeyboardInterrupt:
        print("\n\n已取消.")
    
    print("\n" + "="*60)
    print("示例完成!")
    print("="*60)


if __name__ == "__main__":
    main()
