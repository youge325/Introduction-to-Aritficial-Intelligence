"""
自动微分与计算图模块
实现了Variable类和基本的前向/反向传播机制
"""
import numpy as np
from typing import List, Tuple, Optional, Callable


class Variable:
    """
    计算图中的节点，支持自动求导
    
    属性:
        data: numpy数组，存储实际的数据
        grad: numpy数组，存储梯度
        requires_grad: 是否需要计算梯度
        _backward: 反向传播函数
        _prev: 父节点列表（用于构建计算图）
        _op: 操作名称（用于可视化）
    """
    
    def __init__(self, data, requires_grad=False, _children=(), _op=''):
        self.data = np.array(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data, dtype=np.float32)
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        
    def backward(self, grad=None):
        """
        反向传播，计算所有需要梯度的变量的梯度
        """
        if grad is None:
            grad = np.ones_like(self.data, dtype=np.float32)
        
        # 构建拓扑排序
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited and v.requires_grad:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        
        # 初始化当前节点的梯度
        self.grad = grad
        
        # 反向传播
        for v in reversed(topo):
            v._backward()
    
    def zero_grad(self):
        """清空梯度"""
        self.grad = np.zeros_like(self.data, dtype=np.float32)
    
    # 算术运算
    def __add__(self, other):
        other = other if isinstance(other, Variable) else Variable(other)
        out = Variable(self.data + other.data, 
                      requires_grad=self.requires_grad or other.requires_grad,
                      _children=(self, other), _op='+')
        
        def _backward():
            if self.requires_grad:
                # 处理广播
                grad = out.grad
                ndims_added = grad.ndim - self.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, dim in enumerate(self.data.shape):
                    if dim == 1:
                        grad = grad.sum(axis=i, keepdims=True)
                self.grad += grad
            
            if other.requires_grad:
                grad = out.grad
                ndims_added = grad.ndim - other.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, dim in enumerate(other.data.shape):
                    if dim == 1:
                        grad = grad.sum(axis=i, keepdims=True)
                other.grad += grad
        
        out._backward = _backward
        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Variable) else Variable(other)
        out = Variable(self.data * other.data,
                      requires_grad=self.requires_grad or other.requires_grad,
                      _children=(self, other), _op='*')
        
        def _backward():
            if self.requires_grad:
                grad = out.grad * other.data
                ndims_added = grad.ndim - self.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, dim in enumerate(self.data.shape):
                    if dim == 1:
                        grad = grad.sum(axis=i, keepdims=True)
                self.grad += grad
            
            if other.requires_grad:
                grad = out.grad * self.data
                ndims_added = grad.ndim - other.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, dim in enumerate(other.data.shape):
                    if dim == 1:
                        grad = grad.sum(axis=i, keepdims=True)
                other.grad += grad
        
        out._backward = _backward
        return out
    
    def __sub__(self, other):
        return self + (other * -1)
    
    def __neg__(self):
        return self * -1
    
    def __radd__(self, other):
        return self + other
    
    def __rmul__(self, other):
        return self * other
    
    def __rsub__(self, other):
        return other + (-self)
    
    def __truediv__(self, other):
        return self * (other ** -1)
    
    def __pow__(self, power):
        out = Variable(self.data ** power,
                      requires_grad=self.requires_grad,
                      _children=(self,), _op=f'**{power}')
        
        def _backward():
            if self.requires_grad:
                self.grad += power * (self.data ** (power - 1)) * out.grad
        
        out._backward = _backward
        return out
    
    def matmul(self, other):
        """矩阵乘法"""
        other = other if isinstance(other, Variable) else Variable(other)
        out = Variable(np.matmul(self.data, other.data),
                      requires_grad=self.requires_grad or other.requires_grad,
                      _children=(self, other), _op='@')
        
        def _backward():
            if self.requires_grad:
                self.grad += np.matmul(out.grad, other.data.T)
            if other.requires_grad:
                other.grad += np.matmul(self.data.T, out.grad)
        
        out._backward = _backward
        return out
    
    def sum(self, axis=None, keepdims=False):
        """求和操作"""
        out = Variable(self.data.sum(axis=axis, keepdims=keepdims),
                      requires_grad=self.requires_grad,
                      _children=(self,), _op='sum')
        
        def _backward():
            if self.requires_grad:
                grad = out.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis=axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
        
        out._backward = _backward
        return out
    
    def mean(self, axis=None, keepdims=False):
        """平均值操作"""
        out = Variable(self.data.mean(axis=axis, keepdims=keepdims),
                      requires_grad=self.requires_grad,
                      _children=(self,), _op='mean')
        
        def _backward():
            if self.requires_grad:
                grad = out.grad / self.data.size
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis=axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
        
        out._backward = _backward
        return out
    
    def reshape(self, *shape):
        """重塑形状"""
        out = Variable(self.data.reshape(*shape),
                      requires_grad=self.requires_grad,
                      _children=(self,), _op='reshape')
        
        def _backward():
            if self.requires_grad:
                self.grad += out.grad.reshape(self.data.shape)
        
        out._backward = _backward
        return out
    
    def __repr__(self):
        return f"Variable(data={self.data}, grad={self.grad})"
    
    @property
    def shape(self):
        return self.data.shape


# 激活函数
def relu(x: Variable) -> Variable:
    """ReLU激活函数"""
    out = Variable(np.maximum(0, x.data),
                  requires_grad=x.requires_grad,
                  _children=(x,), _op='ReLU')
    
    def _backward():
        if x.requires_grad:
            x.grad += (x.data > 0) * out.grad
    
    out._backward = _backward
    return out


def sigmoid(x: Variable) -> Variable:
    """Sigmoid激活函数"""
    sig = 1 / (1 + np.exp(-x.data))
    out = Variable(sig,
                  requires_grad=x.requires_grad,
                  _children=(x,), _op='Sigmoid')
    
    def _backward():
        if x.requires_grad:
            x.grad += sig * (1 - sig) * out.grad
    
    out._backward = _backward
    return out


def tanh(x: Variable) -> Variable:
    """Tanh激活函数"""
    t = np.tanh(x.data)
    out = Variable(t,
                  requires_grad=x.requires_grad,
                  _children=(x,), _op='Tanh')
    
    def _backward():
        if x.requires_grad:
            x.grad += (1 - t ** 2) * out.grad
    
    out._backward = _backward
    return out


def softmax(x: Variable, axis=-1) -> Variable:
    """Softmax函数"""
    exp_x = np.exp(x.data - np.max(x.data, axis=axis, keepdims=True))
    softmax_out = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    out = Variable(softmax_out,
                  requires_grad=x.requires_grad,
                  _children=(x,), _op='Softmax')
    
    def _backward():
        if x.requires_grad:
            # Jacobian of softmax
            grad = out.grad
            s = softmax_out
            x.grad += s * (grad - (grad * s).sum(axis=axis, keepdims=True))
    
    out._backward = _backward
    return out
