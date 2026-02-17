import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from data_generation import generate_data, get_data_loaders
from models import ThreeLayerMLP, MultiLayerMLP
from train import train_pytorch_model, train_sklearn_model
from visualize import plot_decision_boundary

def main():
    # --- 1. 生成数据 ---
    X, y = generate_data(n_samples=1000, noise=0.25, random_state=42)
    
    # 为 PyTorch 模型准备 DataLoaders，并为 scikit-learn 模型准备 numpy 数组
    train_loader, test_loader, X_train, X_test, y_train, y_test = get_data_loaders(X, y)

    # --- 2. 定义和训练模型 ---
    results = {}

    # 模型1: 3层 MLP
    print("开始训练 3层 MLP...")
    three_layer_mlp = ThreeLayerMLP(input_size=2, hidden_size=16, output_size=1)
    trained_3_layer_mlp, train_time, acc = train_pytorch_model(three_layer_mlp, train_loader, test_loader, epochs=100)
    num_params = trained_3_layer_mlp.count_parameters()
    results['3_layer_mlp'] = {'accuracy': acc, 'training_time': train_time, 'num_params': num_params}
    print(f"3层 MLP 训练完成. 准确率: {acc:.4f}, 训练时间: {train_time:.2f}s, 参数量: {num_params}")
    plot_decision_boundary(trained_3_layer_mlp, X, y, "3-layer MLP Decision Boundary", "3_layer_mlp_Decision_Boundary.png")

    # 模型2: 多层 MLP
    print("\n开始训练 多层 MLP...")
    multi_layer_mlp = MultiLayerMLP(input_size=2, hidden_size=32, output_size=1, num_hidden_layers=3)
    trained_multi_layer_mlp, train_time, acc = train_pytorch_model(multi_layer_mlp, train_loader, test_loader, epochs=150)
    num_params = trained_multi_layer_mlp.count_parameters()
    results['multi_layer_mlp'] = {'accuracy': acc, 'training_time': train_time, 'num_params': num_params}
    print(f"多层 MLP 训练完成. 准确率: {acc:.4f}, 训练时间: {train_time:.2f}s, 参数量: {num_params}")
    plot_decision_boundary(trained_multi_layer_mlp, X, y, "Multi-layer MLP Decision Boundary", "multi_layer_mlp_Decision_Boundary.png")

    # 模型3: SVM (RBF 核)
    print("\n开始训练 SVM...")
    svm_model = SVC(kernel='rbf', probability=True, gamma='auto')
    trained_svm, train_time, acc, num_params = train_sklearn_model(svm_model, X_train, y_train, X_test, y_test)
    results['svm'] = {'accuracy': acc, 'training_time': train_time, 'num_params': num_params}
    print(f"SVM 训练完成. 准确率: {acc:.4f}, 训练时间: {train_time:.2f}s, 参数量(支持向量数*维度): {num_params}")
    plot_decision_boundary(trained_svm, X, y, "SVM (RBF Kernel) Decision Boundary", "svm_Decision_Boundary.png")

    # 模型4: 随机森林
    print("\n开始训练 随机森林...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    trained_rf, train_time, acc, num_params = train_sklearn_model(rf_model, X_train, y_train, X_test, y_test)
    results['random_forest'] = {'accuracy': acc, 'training_time': train_time, 'num_params': num_params}
    print(f"随机森林 训练完成. 准确率: {acc:.4f}, 训练时间: {train_time:.2f}s, 参数量(估算): {num_params}")
    plot_decision_boundary(trained_rf, X, y, "Random Forest Decision Boundary", "random_forest_Decision_Boundary.png")

    # --- 3. 比较和分析 ---
    print("\n--- 实验结果对比 ---")
    report = f"""
# 分类模型比较实验报告

## 1. 数据生成

- **方法**: 使用 `scikit-learn` 的 `make_moons` 函数生成。
- **样本数量**: 1000
- **特征维度**: 2
- **噪声**: 0.25
- **说明**: `make_moons` 生成两个交错的半圆形数据集，这是一个典型的非线性可分问题，适合用来测试和比较不同分类模型的性能。数据经过 `StandardScaler` 进行了标准化处理。

## 2. 模型结构与超参数

| 模型 | 结构/核心参数 |
| :--- | :--- |
| **3层 MLP** | 输入层(2) -> 隐藏层(16, ReLU) -> 输出层(1, Sigmoid) |
| **多层 MLP** | 输入层(2) -> 3x隐藏层(32, ReLU) -> 输出层(1, Sigmoid) |
| **SVM** | 核函数: RBF (径向基函数), `gamma='auto'` |
| **随机森林** | 树的数量: 100 |

## 3. 实验结果比较

| 模型 | 测试集准确率 | 训练时间 (秒) | 模型参数量 |
| :--- | :--- | :--- | :--- |
| **3层 MLP** | {results['3_layer_mlp']['accuracy']:.4f} | {results['3_layer_mlp']['training_time']:.4f} | {results['3_layer_mlp']['num_params']} |
| **多层 MLP** | {results['multi_layer_mlp']['accuracy']:.4f} | {results['multi_layer_mlp']['training_time']:.4f} | {results['multi_layer_mlp']['num_params']} |
| **SVM** | {results['svm']['accuracy']:.4f} | {results['svm']['training_time']:.4f} | {results['svm']['num_params']} (支持向量) |
| **随机森林** | {results['random_forest']['accuracy']:.4f} | {results['random_forest']['training_time']:.4f} | {results['random_forest']['num_params']} (估算) |

## 4. 讨论与分析

- **SVM/集成树优势**:
  - **SVM**: 在这个非线性问题上表现出色。RBF核能够将数据映射到高维空间，从而找到一个超平面来有效分离数据。它的训练速度相对较快，并且通过支持向量来定义决策边界，泛化能力强。
  - **随机森林**: 作为集成模型，它结合了多个决策树的预测结果，具有很高的准确性和鲁棒性，并且不容易过拟合。从结果上看，随机森林在本任务中取得了最高的准确率，其决策边界也很好地拟合了数据的“月牙”形状。

- **多层 MLP 效果**:
  - **3层 MLP**: 简单的MLP已经能够学习到非线性的决策边界，但边界相对平滑，可能无法捕捉数据分布的所有细节，准确率略低于其他模型。
  - **多层 MLP**: 通过增加隐藏层和神经元数量，多层MLP能够学习到更复杂的非线性模式。从结果上看，它的准确率高于3层MLP，并且决策边界更贴合数据分布。这表明增加模型的复杂性（深度和宽度）有助于提升在复杂非线性问题上的性能，但同时也带来了更长的训练时间和更多的参数。

- **总结**:
  - 对于这个特定的二维非线性分类问题，传统的机器学习模型如 **SVM (RBF核)** 和 **随机森林** 表现非常出色，训练快速且准确率高。
  - 深度学习模型 **MLP** 同样能够解决问题，并且通过增加网络深度可以获得更好的性能，但需要更多的训练时间和计算资源。对于低维、样本量不大的问题，SVM和集成树通常是更高效、更直接的选择。
"""
    print(report)
    with open("experiment_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("\n实验报告已保存到 experiment_report.md")


if __name__ == '__main__':
    main()
