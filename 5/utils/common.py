"""
通用工具函数
"""
import torch
import numpy as np
from typing import List, Tuple
import time


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    计算两个边界框的IoU
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        IoU值
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-6)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, 
                        iou_threshold: float = 0.5) -> List[int]:
    """
    非极大值抑制
    
    Args:
        boxes: 边界框数组 [N, 4]
        scores: 置信度分数 [N]
        iou_threshold: IoU阈值
    
    Returns:
        保留的框索引列表
    """
    if len(boxes) == 0:
        return []
    
    # 按分数排序
    indices = np.argsort(scores)[::-1]
    keep = []
    
    while len(indices) > 0:
        # 保留得分最高的框
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
        
        # 计算IoU
        ious = np.array([compute_iou(boxes[current], boxes[i]) 
                        for i in indices[1:]])
        
        # 保留IoU小于阈值的框
        indices = indices[1:][ious < iou_threshold]
    
    return keep


class Timer:
    """计时器类"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """开始计时"""
        self.start_time = time.time()
    
    def stop(self):
        """停止计时"""
        self.end_time = time.time()
    
    def elapsed(self):
        """返回经过的时间（秒）"""
        if self.start_time is None:
            return 0
        if self.end_time is None:
            return time.time() - self.start_time
        return self.end_time - self.start_time
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


def count_parameters(model: torch.nn.Module) -> int:
    """
    统计模型参数量
    
    Args:
        model: PyTorch模型
    
    Returns:
        参数总数
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, optimizer, epoch, filepath):
    """
    保存模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前轮次
        filepath: 保存路径
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath):
    """
    加载模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        filepath: 检查点路径
    
    Returns:
        开始的epoch
    """
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    print(f"Checkpoint loaded from {filepath}, starting from epoch {epoch}")
    return epoch
