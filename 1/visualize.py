import numpy as np
import matplotlib.pyplot as plt
import torch

def plot_decision_boundary(model, X, y, title, file_name):
    """
    绘制决策边界
    """
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    # 检查模型是 PyTorch还是 scikit-learn
    if hasattr(model, 'predict_proba'): # scikit-learn
        Z = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
    elif isinstance(model, torch.nn.Module): # PyTorch
        model.eval()
        with torch.no_grad():
            input_tensor = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
            Z = model(input_tensor).numpy()
    else:
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])

    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolors='k', cmap=plt.cm.RdYlBu)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.savefig(file_name)
    plt.close()
    print(f"决策边界图已保存到 {file_name}")
