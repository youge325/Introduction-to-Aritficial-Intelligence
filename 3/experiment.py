"""
SGD vs Adam 对比实验
在MNIST数据集上训练神经网络，比较两种优化器的性能
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import time

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

from autograd import Variable
from layers import Linear, ReLU, Dropout, BatchNorm1d, Sequential
from optimizer import SGD, Adam
from loss import MSELoss, CrossEntropyLoss
from visualize import visualize_graph, print_graph_structure


# 生成模拟的二分类数据集
def generate_binary_data(n_samples=1000, n_features=20):
    """生成二分类数据"""
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # 生成非线性决策边界
    y = (X[:, 0] + 0.5 * X[:, 1]**2 + np.random.randn(n_samples) * 0.1 > 0).astype(np.int32)
    return X, y


# 生成模拟的多分类数据集
def generate_multiclass_data(n_samples=1000, n_features=20, n_classes=3):
    """生成多分类数据"""
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # 创建3个聚类
    centers = np.random.randn(n_classes, n_features).astype(np.float32) * 3
    y = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        distances = [np.sum((X[i] - center)**2) for center in centers]
        y[i] = np.argmin(distances)
    return X, y


def train_model(model, X_train, y_train, X_test, y_test, 
                optimizer, loss_fn, epochs=100, batch_size=32, verbose=True):
    """
    训练模型
    
    Returns:
        train_losses, test_losses, train_accs, test_accs
    """
    n_samples = len(X_train)
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        # Mini-batch训练
        indices = np.random.permutation(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i+batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]
            
            # 前向传播
            X_var = Variable(X_batch, requires_grad=False)
            y_pred = model(X_var)
            loss = loss_fn(y_pred, y_batch)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.data * len(batch_indices)
            
            # 计算准确率
            if isinstance(loss_fn, CrossEntropyLoss):
                pred_classes = np.argmax(y_pred.data, axis=1)
                correct += np.sum(pred_classes == y_batch)
                total += len(y_batch)
        
        train_loss = epoch_loss / n_samples
        train_acc = correct / total if total > 0 else 0
        
        # 评估测试集
        model.eval()
        X_test_var = Variable(X_test, requires_grad=False)
        y_test_pred = model(X_test_var)
        test_loss = loss_fn(y_test_pred, y_test).data
        
        if isinstance(loss_fn, CrossEntropyLoss):
            test_pred_classes = np.argmax(y_test_pred.data, axis=1)
            test_acc = np.mean(test_pred_classes == y_test)
        else:
            test_acc = 0
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    return train_losses, test_losses, train_accs, test_accs


def plot_comparison(results_dict, save_path='results_comparison.png'):
    """绘制对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 训练损失
    ax = axes[0, 0]
    for name, results in results_dict.items():
        ax.plot(results['train_losses'], label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('训练损失对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 测试损失
    ax = axes[0, 1]
    for name, results in results_dict.items():
        ax.plot(results['test_losses'], label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('测试损失对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 训练准确率
    ax = axes[1, 0]
    for name, results in results_dict.items():
        ax.plot(results['train_accs'], label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('训练准确率对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 测试准确率
    ax = axes[1, 1]
    for name, results in results_dict.items():
        ax.plot(results['test_accs'], label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('测试准确率对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n对比图已保存到: {save_path}")
    plt.close()


def main():
    print("=" * 60)
    print("简单深度学习框架 - SGD vs Adam 对比实验")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n1. 生成数据集...")
    X, y = generate_multiclass_data(n_samples=2000, n_features=20, n_classes=3)
    
    # 划分训练集和测试集
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    print(f"特征维度: {X_train.shape[1]}, 类别数: {len(np.unique(y_train))}")
    
    # 2. 定义网络结构
    print("\n2. 构建神经网络...")
    
    def create_model():
        """创建相同的网络结构"""
        return Sequential(
            Linear(20, 64),
            ReLU(),
            Dropout(0.2),
            BatchNorm1d(64),
            Linear(64, 32),
            ReLU(),
            Dropout(0.2),
            BatchNorm1d(32),
            Linear(32, 3)
        )
    
    print("网络结构:")
    print(create_model())
    
    # 3. 可视化计算图
    print("\n3. 生成计算图可视化...")
    model_viz = create_model()
    X_sample = Variable(X_train[:4], requires_grad=False)
    y_pred = model_viz(X_sample)
    loss_fn = CrossEntropyLoss()
    loss = loss_fn(y_pred, y_train[:4])
    
    print_graph_structure(loss, max_depth=5)
    visualize_graph(loss, filename='computation_graph', format='png')
    
    # 4. 使用SGD训练
    print("\n4. 使用SGD优化器训练...")
    model_sgd = create_model()
    optimizer_sgd = SGD(model_sgd.parameters(), lr=0.01, momentum=0.9)
    loss_fn = CrossEntropyLoss()
    
    start_time = time.time()
    train_losses_sgd, test_losses_sgd, train_accs_sgd, test_accs_sgd = train_model(
        model_sgd, X_train, y_train, X_test, y_test,
        optimizer_sgd, loss_fn, epochs=100, batch_size=32, verbose=True
    )
    sgd_time = time.time() - start_time
    
    print(f"\nSGD训练完成! 用时: {sgd_time:.2f}秒")
    print(f"最终测试准确率: {test_accs_sgd[-1]:.4f}")
    
    # 5. 使用Adam训练
    print("\n5. 使用Adam优化器训练...")
    model_adam = create_model()
    optimizer_adam = Adam(model_adam.parameters(), lr=0.001)
    
    start_time = time.time()
    train_losses_adam, test_losses_adam, train_accs_adam, test_accs_adam = train_model(
        model_adam, X_train, y_train, X_test, y_test,
        optimizer_adam, loss_fn, epochs=100, batch_size=32, verbose=True
    )
    adam_time = time.time() - start_time
    
    print(f"\nAdam训练完成! 用时: {adam_time:.2f}秒")
    print(f"最终测试准确率: {test_accs_adam[-1]:.4f}")
    
    # 6. 绘制对比图
    print("\n6. 生成对比图...")
    results = {
        'SGD (lr=0.01, momentum=0.9)': {
            'train_losses': train_losses_sgd,
            'test_losses': test_losses_sgd,
            'train_accs': train_accs_sgd,
            'test_accs': test_accs_sgd
        },
        'Adam (lr=0.001)': {
            'train_losses': train_losses_adam,
            'test_losses': test_losses_adam,
            'train_accs': train_accs_adam,
            'test_accs': test_accs_adam
        }
    }
    
    plot_comparison(results, save_path='sgd_vs_adam_comparison.png')
    
    # 7. 输出总结
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"\nSGD:")
    print(f"  - 最终测试准确率: {test_accs_sgd[-1]:.4f}")
    print(f"  - 最终测试损失: {test_losses_sgd[-1]:.4f}")
    print(f"  - 训练时间: {sgd_time:.2f}秒")
    
    print(f"\nAdam:")
    print(f"  - 最终测试准确率: {test_accs_adam[-1]:.4f}")
    print(f"  - 最终测试损失: {test_losses_adam[-1]:.4f}")
    print(f"  - 训练时间: {adam_time:.2f}秒")
    
    print(f"\n对比:")
    print(f"  - 准确率提升: {(test_accs_adam[-1] - test_accs_sgd[-1]):.4f}")
    print(f"  - Adam收敛速度: {'更快' if adam_time < sgd_time else '更慢'}")
    
    print("\n实验结果分析:")
    print("1. Adam通常在初期收敛更快，因为它自适应调整学习率")
    print("2. SGD+momentum在后期可能更稳定，但需要仔细调整学习率")
    print("3. Adam对超参数不太敏感，更容易使用")
    print("4. 在实际应用中，建议先尝试Adam，然后根据需要微调SGD")
    
    print("\n所有文件已生成:")
    print("  - computation_graph.png (计算图可视化)")
    print("  - sgd_vs_adam_comparison.png (性能对比图)")
    print("=" * 60)


if __name__ == "__main__":
    main()
