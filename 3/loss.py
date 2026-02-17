"""
损失函数模块
"""
import numpy as np
from autograd import Variable, softmax


class Loss:
    """损失函数基类"""
    
    def __call__(self, pred, target):
        return self.forward(pred, target)
    
    def forward(self, pred, target):
        raise NotImplementedError


class MSELoss(Loss):
    """
    均方误差损失 (Mean Squared Error)
    L = 1/n * sum((pred - target)^2)
    
    常用于回归问题
    """
    
    def forward(self, pred: Variable, target):
        """
        Args:
            pred: 预测值 Variable
            target: 目标值 (numpy array or Variable)
        """
        if isinstance(target, Variable):
            target = target.data
        
        target = np.array(target, dtype=np.float32)
        diff = pred - target
        loss = (diff * diff).mean()
        return loss
    
    def __repr__(self):
        return "MSELoss()"


class CrossEntropyLoss(Loss):
    """
    交叉熵损失
    L = -1/n * sum(target * log(softmax(pred)))
    
    常用于多分类问题
    注意：输入pred是未经过softmax的logits
    """
    
    def forward(self, pred: Variable, target):
        """
        Args:
            pred: 预测的logits Variable, shape (batch_size, num_classes)
            target: 目标标签 (numpy array), shape (batch_size,) 为类别索引
                    或 (batch_size, num_classes) 为one-hot编码
        """
        if isinstance(target, Variable):
            target = target.data
        
        target = np.array(target, dtype=np.float32)
        batch_size = pred.shape[0]
        
        # 如果target是类别索引，转换为one-hot
        if target.ndim == 1:
            num_classes = pred.shape[1]
            target_onehot = np.zeros((batch_size, num_classes), dtype=np.float32)
            target_onehot[np.arange(batch_size), target.astype(int)] = 1
            target = target_onehot
        
        # 计算softmax（数值稳定版本）
        logits = pred.data
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        softmax_out = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # 计算交叉熵
        # 添加小常数避免log(0)
        log_probs = np.log(softmax_out + 1e-10)
        loss_data = -np.sum(target * log_probs) / batch_size
        
        loss = Variable(loss_data, requires_grad=True, _children=(pred,), _op='CrossEntropy')
        
        def _backward():
            if pred.requires_grad:
                # 交叉熵+softmax的梯度非常简洁：softmax(pred) - target
                pred.grad += (softmax_out - target) / batch_size
        
        loss._backward = _backward
        return loss
    
    def __repr__(self):
        return "CrossEntropyLoss()"


class BCELoss(Loss):
    """
    二元交叉熵损失 (Binary Cross Entropy)
    L = -1/n * sum(target * log(pred) + (1-target) * log(1-pred))
    
    常用于二分类问题
    """
    
    def forward(self, pred: Variable, target):
        """
        Args:
            pred: 预测概率 Variable, shape (batch_size,) 或 (batch_size, 1)
            target: 目标标签 (0 or 1), shape与pred相同
        """
        if isinstance(target, Variable):
            target = target.data
        
        target = np.array(target, dtype=np.float32)
        
        # 数值稳定性：限制pred的范围
        pred_data = np.clip(pred.data, 1e-10, 1 - 1e-10)
        
        loss_data = -np.mean(
            target * np.log(pred_data) + (1 - target) * np.log(1 - pred_data)
        )
        
        loss = Variable(loss_data, requires_grad=True, _children=(pred,), _op='BCE')
        
        def _backward():
            if pred.requires_grad:
                # BCE的梯度
                grad = -(target / pred_data - (1 - target) / (1 - pred_data)) / target.size
                pred.grad += grad
        
        loss._backward = _backward
        return loss
    
    def __repr__(self):
        return "BCELoss()"


class L1Loss(Loss):
    """
    L1损失 (Mean Absolute Error)
    L = 1/n * sum(|pred - target|)
    
    对异常值更鲁棒
    """
    
    def forward(self, pred: Variable, target):
        if isinstance(target, Variable):
            target = target.data
        
        target = np.array(target, dtype=np.float32)
        diff = pred.data - target
        loss_data = np.mean(np.abs(diff))
        
        loss = Variable(loss_data, requires_grad=True, _children=(pred,), _op='L1')
        
        def _backward():
            if pred.requires_grad:
                pred.grad += np.sign(diff) / diff.size
        
        loss._backward = _backward
        return loss
    
    def __repr__(self):
        return "L1Loss()"
