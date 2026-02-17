import time
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

def train_pytorch_model(model, train_loader, test_loader, epochs=100, learning_rate=0.01):
    """
    训练 PyTorch 模型
    """
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    training_time = time.time() - start_time
    
    # 在测试集上评估
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            predicted = (outputs > 0.5).float()
            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())
            
    accuracy = accuracy_score(all_labels, all_preds)
    
    return model, training_time, accuracy

def train_sklearn_model(model, X_train, y_train, X_test, y_test):
    """
    训练 scikit-learn 模型
    """
    start_time = time.time()
    model.fit(X_train, y_train.ravel())
    training_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # scikit-learn模型的参数数量不好直接获取，这里返回-1
    try:
        # 对于树模型
        num_params = model.n_estimators * model.max_features_
    except AttributeError:
        try:
            # 对于SVM
            num_params = model.support_vectors_.shape[0] * model.support_vectors_.shape[1]
        except AttributeError:
            num_params = -1 # 无法计算

    return model, training_time, accuracy, num_params
