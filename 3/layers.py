"""
神经网络层模块
包含各种常用的神经网络层
"""
import numpy as np
from autograd import Variable, relu, sigmoid, tanh
from typing import Optional


class Module:
    """所有层的基类"""
    
    def __init__(self):
        self._parameters = {}
        self.training = True
    
    def forward(self, x):
        raise NotImplementedError
    
    def __call__(self, x):
        return self.forward(x)
    
    def parameters(self):
        """返回所有参数"""
        return list(self._parameters.values())
    
    def zero_grad(self):
        """清空所有参数的梯度"""
        for p in self.parameters():
            p.zero_grad()
    
    def train(self):
        """设置为训练模式"""
        self.training = True
    
    def eval(self):
        """设置为评估模式"""
        self.training = False


class Linear(Module):
    """
    全连接层 (线性层)
    y = xW^T + b
    """
    
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        # He初始化
        std = np.sqrt(2.0 / in_features)
        self.weight = Variable(
            np.random.randn(out_features, in_features).astype(np.float32) * std,
            requires_grad=True
        )
        self._parameters['weight'] = self.weight
        
        if bias:
            self.bias = Variable(
                np.zeros(out_features, dtype=np.float32),
                requires_grad=True
            )
            self._parameters['bias'] = self.bias
        else:
            self.bias = None
    
    def forward(self, x):
        out = x.matmul(self.weight.data.T)
        if self.bias is not None:
            out = out + self.bias
        return out
    
    def __repr__(self):
        return f"Linear(in_features={self.weight.shape[1]}, out_features={self.weight.shape[0]})"


class ReLU(Module):
    """ReLU激活函数层"""
    
    def forward(self, x):
        return relu(x)
    
    def __repr__(self):
        return "ReLU()"


class Sigmoid(Module):
    """Sigmoid激活函数层"""
    
    def forward(self, x):
        return sigmoid(x)
    
    def __repr__(self):
        return "Sigmoid()"


class Tanh(Module):
    """Tanh激活函数层"""
    
    def forward(self, x):
        return tanh(x)
    
    def __repr__(self):
        return "Tanh()"


class Dropout(Module):
    """
    Dropout层
    在训练时随机丢弃一些神经元，防止过拟合
    """
    
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p  # 丢弃概率
    
    def forward(self, x):
        if self.training and self.p > 0:
            # 生成mask
            mask = (np.random.rand(*x.shape) > self.p).astype(np.float32)
            # 缩放保持期望不变
            scale = 1.0 / (1.0 - self.p)
            
            out = Variable(x.data * mask * scale,
                          requires_grad=x.requires_grad,
                          _children=(x,), _op='Dropout')
            
            def _backward():
                if x.requires_grad:
                    x.grad += out.grad * mask * scale
            
            out._backward = _backward
            return out
        else:
            return x
    
    def __repr__(self):
        return f"Dropout(p={self.p})"


class BatchNorm1d(Module):
    """
    一维批归一化层
    对每个特征进行归一化: y = (x - mean) / sqrt(var + eps) * gamma + beta
    """
    
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        # 可学习参数
        self.gamma = Variable(np.ones(num_features, dtype=np.float32), requires_grad=True)
        self.beta = Variable(np.zeros(num_features, dtype=np.float32), requires_grad=True)
        self._parameters['gamma'] = self.gamma
        self._parameters['beta'] = self.beta
        
        # 运行时统计量（不需要梯度）
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)
    
    def forward(self, x):
        if self.training:
            # 训练模式：使用当前批次的均值和方差
            batch_mean = x.data.mean(axis=0)
            batch_var = x.data.var(axis=0)
            
            # 更新运行时统计量
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            
            mean = batch_mean
            var = batch_var
        else:
            # 评估模式：使用运行时统计量
            mean = self.running_mean
            var = self.running_var
        
        # 归一化
        x_normalized = (x.data - mean) / np.sqrt(var + self.eps)
        
        # 缩放和平移
        out = Variable(x_normalized * self.gamma.data + self.beta.data,
                      requires_grad=x.requires_grad or self.gamma.requires_grad or self.beta.requires_grad,
                      _children=(x, self.gamma, self.beta), _op='BatchNorm')
        
        def _backward():
            if x.requires_grad or self.gamma.requires_grad or self.beta.requires_grad:
                N = x.data.shape[0]
                
                # beta的梯度
                if self.beta.requires_grad:
                    self.beta.grad += out.grad.sum(axis=0)
                
                # gamma的梯度
                if self.gamma.requires_grad:
                    self.gamma.grad += (out.grad * x_normalized).sum(axis=0)
                
                # x的梯度
                if x.requires_grad:
                    dx_norm = out.grad * self.gamma.data
                    
                    std_inv = 1.0 / np.sqrt(var + self.eps)
                    dx = (1.0 / N) * std_inv * (
                        N * dx_norm
                        - dx_norm.sum(axis=0)
                        - x_normalized * (dx_norm * x_normalized).sum(axis=0)
                    )
                    x.grad += dx
        
        out._backward = _backward
        return out
    
    def __repr__(self):
        return f"BatchNorm1d(num_features={self.num_features})"


class Sequential(Module):
    """
    顺序容器，按顺序执行多个层
    """
    
    def __init__(self, *layers):
        super().__init__()
        self.layers = layers
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        params = []
        for layer in self.layers:
            if isinstance(layer, Module):
                params.extend(layer.parameters())
        return params
    
    def zero_grad(self):
        for layer in self.layers:
            if isinstance(layer, Module):
                layer.zero_grad()
    
    def train(self):
        self.training = True
        for layer in self.layers:
            if isinstance(layer, Module):
                layer.train()
    
    def eval(self):
        self.training = False
        for layer in self.layers:
            if isinstance(layer, Module):
                layer.eval()
    
    def __repr__(self):
        layer_str = "\n  ".join([f"({i}): {layer}" for i, layer in enumerate(self.layers)])
        return f"Sequential(\n  {layer_str}\n)"
