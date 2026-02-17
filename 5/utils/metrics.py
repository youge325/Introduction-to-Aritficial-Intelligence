"""
评估指标计算 - mAP等
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    计算单个类别的Average Precision (AP)
    使用11点插值法
    
    Args:
        recall: 召回率数组
        precision: 精确率数组
    
    Returns:
        AP值
    """
    # 添加哨兵值
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    
    # 计算精确率的包络线
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    
    # 计算面积
    indices = np.where(recall[1:] != recall[:-1])[0] + 1
    ap = np.sum((recall[indices] - recall[indices - 1]) * precision[indices])
    
    return ap


def compute_precision_recall(pred_boxes: List[np.ndarray], 
                              pred_scores: List[np.ndarray],
                              pred_labels: List[np.ndarray],
                              gt_boxes: List[np.ndarray],
                              gt_labels: List[np.ndarray],
                              iou_threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算精确率和召回率
    
    Args:
        pred_boxes: 预测框列表，每个元素shape [N, 4]
        pred_scores: 预测分数列表，每个元素shape [N]
        pred_labels: 预测标签列表，每个元素shape [N]
        gt_boxes: 真实框列表，每个元素shape [M, 4]
        gt_labels: 真实标签列表，每个元素shape [M]
        iou_threshold: IoU阈值
    
    Returns:
        precision, recall数组
    """
    # 收集所有预测
    all_preds = []
    for img_idx in range(len(pred_boxes)):
        for box, score, label in zip(pred_boxes[img_idx], 
                                     pred_scores[img_idx], 
                                     pred_labels[img_idx]):
            all_preds.append({
                'image_id': img_idx,
                'box': box,
                'score': score,
                'label': label
            })
    
    # 按分数排序
    all_preds.sort(key=lambda x: x['score'], reverse=True)
    
    # 统计真实目标数量
    num_gt = sum(len(labels) for labels in gt_labels)
    
    # 计算TP和FP
    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))
    
    # 记录已匹配的GT
    matched_gt = defaultdict(set)
    
    for pred_idx, pred in enumerate(all_preds):
        img_idx = pred['image_id']
        pred_box = pred['box']
        pred_label = pred['label']
        
        # 获取该图像的GT
        gt_boxes_img = gt_boxes[img_idx]
        gt_labels_img = gt_labels[img_idx]
        
        # 找到相同类别的GT
        same_class_mask = gt_labels_img == pred_label
        same_class_boxes = gt_boxes_img[same_class_mask]
        same_class_indices = np.where(same_class_mask)[0]
        
        if len(same_class_boxes) == 0:
            fp[pred_idx] = 1
            continue
        
        # 计算IoU
        ious = np.array([compute_iou_boxes(pred_box, gt_box) 
                        for gt_box in same_class_boxes])
        
        # 找到最大IoU的GT
        max_iou_idx = np.argmax(ious)
        max_iou = ious[max_iou_idx]
        gt_idx = same_class_indices[max_iou_idx]
        
        # 判断是否为TP
        if max_iou >= iou_threshold:
            if gt_idx not in matched_gt[img_idx]:
                tp[pred_idx] = 1
                matched_gt[img_idx].add(gt_idx)
            else:
                fp[pred_idx] = 1
        else:
            fp[pred_idx] = 1
    
    # 累积和
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    # 计算精确率和召回率
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
    recall = tp_cumsum / (num_gt + 1e-6)
    
    return precision, recall


def compute_iou_boxes(box1: np.ndarray, box2: np.ndarray) -> float:
    """计算两个框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-6)


def compute_map(pred_boxes: List[np.ndarray], 
                pred_scores: List[np.ndarray],
                pred_labels: List[np.ndarray],
                gt_boxes: List[np.ndarray],
                gt_labels: List[np.ndarray],
                num_classes: int,
                iou_threshold: float = 0.5) -> Dict[str, float]:
    """
    计算mAP (mean Average Precision)
    
    Args:
        pred_boxes: 预测框列表
        pred_scores: 预测分数列表
        pred_labels: 预测标签列表
        gt_boxes: 真实框列表
        gt_labels: 真实标签列表
        num_classes: 类别数
        iou_threshold: IoU阈值
    
    Returns:
        包含mAP和各类AP的字典
    """
    aps = []
    
    for class_id in range(num_classes):
        # 筛选当前类别的预测和GT
        class_pred_boxes = []
        class_pred_scores = []
        class_pred_labels = []
        class_gt_boxes = []
        class_gt_labels = []
        
        for img_idx in range(len(pred_boxes)):
            # 预测
            mask = pred_labels[img_idx] == class_id
            class_pred_boxes.append(pred_boxes[img_idx][mask])
            class_pred_scores.append(pred_scores[img_idx][mask])
            class_pred_labels.append(pred_labels[img_idx][mask])
            
            # GT
            gt_mask = gt_labels[img_idx] == class_id
            class_gt_boxes.append(gt_boxes[img_idx][gt_mask])
            class_gt_labels.append(gt_labels[img_idx][gt_mask])
        
        # 统计该类别的GT数量
        gt_count = sum(len(labels) for labels in class_gt_labels)

        if gt_count == 0:
            continue

        # 计算precision和recall
        precision, recall = compute_precision_recall(
            class_pred_boxes, class_pred_scores, class_pred_labels,
            class_gt_boxes, class_gt_labels, iou_threshold
        )
        
        # 计算AP
        if len(precision) > 0:
            ap = compute_ap(recall, precision)
        else:
            ap = 0.0

        aps.append(ap)
    
    # 计算mAP
    mAP = np.mean(aps) if len(aps) > 0 else 0.0
    
    result = {
        'mAP': mAP,
        'APs': aps
    }
    
    return result
