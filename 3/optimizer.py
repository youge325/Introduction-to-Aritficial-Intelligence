"""
优化器模块
实现SGD和Adam优化器
"""
import numpy as np
from typing import List
from autograd import Variable


class Optimizer:
    """优化器基类"""
    
    def __init__(self, parameters: List[Variable]):
        self.parameters = parameters
    
    def step(self):
        """执行一步参数更新"""
        raise NotImplementedError
    
    def zero_grad(self):
        """清空所有参数的梯度"""
        for p in self.parameters:
            p.zero_grad()


class SGD(Optimizer):
    """
    随机梯度下降优化器
    
    参数更新规则:
        v_t = momentum * v_{t-1} + lr * grad
        param = param - v_t
    """
    
    def __init__(self, parameters: List[Variable], lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(parameters)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        
        # 初始化动量缓存
        self.velocity = [np.zeros_like(p.data) for p in self.parameters]
    
    def step(self):
        """执行一步梯度下降"""
        for i, p in enumerate(self.parameters):
            grad = p.grad
            
            # L2正则化（权重衰减）
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.data
            
            # 更新速度
            self.velocity[i] = self.momentum * self.velocity[i] + grad
            
            # 更新参数
            p.data -= self.lr * self.velocity[i]
    
    def __repr__(self):
        return f"SGD(lr={self.lr}, momentum={self.momentum}, weight_decay={self.weight_decay})"


class Adam(Optimizer):
    """
    Adam优化器 (Adaptive Moment Estimation)
    
    参数更新规则:
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad           # 一阶矩估计（均值）
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2         # 二阶矩估计（方差）
        m_hat = m_t / (1 - beta1^t)                          # 偏差修正
        v_hat = v_t / (1 - beta2^t)                          # 偏差修正
        param = param - lr * m_hat / (sqrt(v_hat) + eps)
    
    优点：
    1. 自适应学习率：对每个参数维护不同的学习率
    2. 对梯度的一阶和二阶矩进行估计
    3. 对稀疏梯度和非平稳目标函数表现良好
    4. 超参数通常不需要太多调整
    """
    
    def __init__(self, parameters: List[Variable], 
                 lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(parameters)
        self.lr = lr
        self.beta1 = beta1  # 一阶矩的指数衰减率
        self.beta2 = beta2  # 二阶矩的指数衰减率
        self.eps = eps      # 数值稳定性
        self.weight_decay = weight_decay
        
        # 初始化一阶矩（动量）和二阶矩（RMSprop）
        self.m = [np.zeros_like(p.data) for p in self.parameters]  # 一阶矩
        self.v = [np.zeros_like(p.data) for p in self.parameters]  # 二阶矩
        self.t = 0  # 时间步
    
    def step(self):
        """执行一步Adam优化"""
        self.t += 1
        
        for i, p in enumerate(self.parameters):
            grad = p.grad
            
            # L2正则化（权重衰减）
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.data
            
            # 更新一阶矩估计（类似动量）
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            
            # 更新二阶矩估计（类似RMSprop）
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)
            
            # 偏差修正
            # 在训练初期，m和v会偏向于0，需要修正
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # 更新参数
            # 分母中的sqrt(v_hat)提供自适应学习率
            # eps防止除零
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
    
    def __repr__(self):
        return f"Adam(lr={self.lr}, beta1={self.beta1}, beta2={self.beta2}, eps={self.eps})"


class RMSprop(Optimizer):
    """
    RMSprop优化器
    Root Mean Square Propagation
    """
    
    def __init__(self, parameters: List[Variable], 
                 lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0):
        super().__init__(parameters)
        self.lr = lr
        self.alpha = alpha  # 衰减率
        self.eps = eps
        self.weight_decay = weight_decay
        
        # 梯度平方的移动平均
        self.v = [np.zeros_like(p.data) for p in self.parameters]
    
    def step(self):
        """执行一步RMSprop优化"""
        for i, p in enumerate(self.parameters):
            grad = p.grad
            
            # L2正则化
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.data
            
            # 更新梯度平方的移动平均
            self.v[i] = self.alpha * self.v[i] + (1 - self.alpha) * (grad ** 2)
            
            # 更新参数
            p.data -= self.lr * grad / (np.sqrt(self.v[i]) + self.eps)
    
    def __repr__(self):
        return f"RMSprop(lr={self.lr}, alpha={self.alpha})"
