"""
R-CNN训练脚本
实现经典的R-CNN算法：Selective Search + CNN特征提取 + SVM分类
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import models, transforms
import numpy as np
import cv2
import pickle
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import yaml
import argparse
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset import get_dataloader
from utils.common import Timer, count_parameters, save_checkpoint


class SelectiveSearch:
    """Selective Search候选框生成"""

    def __init__(self):
        self.ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()

    def generate_proposals(self, image, max_proposals=2000):
        """
        生成候选框

        Args:
            image: numpy array, shape (H, W, 3)
            max_proposals: 最大候选框数量

        Returns:
            proposals: list of [x, y, w, h]
        """
        self.ss.setBaseImage(image)
        self.ss.switchToSelectiveSearchFast()
        rects = self.ss.process()

        # 限制候选框数量
        rects = rects[:max_proposals]

        # 转换为[x, y, w, h]格式
        proposals = []
        for rect in rects:
            x, y, w, h = rect
            proposals.append([x, y, w, h])

        return proposals


class RCNNFeatureExtractor:
    """R-CNN特征提取器"""

    def __init__(self, device='cuda'):
        self.device = device

        # 使用VGG16作为backbone
        self.model = models.vgg16(pretrained=True)
        # 移除最后的全连接层
        self.model.classifier = nn.Sequential(*list(self.model.classifier.children())[:-1])
        self.model.eval()
        self.model.to(device)

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def extract_features(self, image, proposals):
        """
        从候选框中提取特征

        Args:
            image: numpy array, shape (H, W, 3)
            proposals: list of [x, y, w, h]

        Returns:
            features: numpy array, shape (N, 4096)
            valid_proposals: list of valid proposals
        """
        features = []
        valid_proposals = []

        for proposal in proposals:
            x, y, w, h = proposal

            # 确保边界不超出图像
            x = max(0, x)
            y = max(0, y)
            w = min(w, image.shape[1] - x)
            h = min(h, image.shape[0] - y)

            # 跳过太小的框
            if w < 20 or h < 20:
                continue

            # 裁剪候选框
            roi = image[y:y+h, x:x+w]

            # 预处理
            roi_tensor = self.transform(roi).unsqueeze(0).to(self.device)

            # 提取特征
            with torch.no_grad():
                feature = self.model(roi_tensor)
                feature = feature.squeeze().cpu().numpy()

            features.append(feature)
            valid_proposals.append([x, y, x+w, y+h])  # 转换为[x1,y1,x2,y2]

        if len(features) > 0:
            features = np.array(features)
        else:
            features = np.array([])

        return features, valid_proposals


class RCNNTrainer:
    """R-CNN训练器"""

    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        self.ss = SelectiveSearch()
        self.feature_extractor = RCNNFeatureExtractor(device)

        # SVM分类器（每个类别一个）
        self.num_classes = config['dataset']['num_classes']
        self.classifiers = {}
        self.scalers = {}

        # IoU阈值
        self.iou_threshold = 0.5

    def prepare_training_data(self, dataloader):
        """
        准备训练数据：提取所有候选框的特征和标签

        Args:
            dataloader: 数据加载器

        Returns:
            features: 特征数组
            labels: 标签数组
        """
        print("Preparing training data...")

        all_features = []
        all_labels = []

        for images, targets in tqdm(dataloader, desc="Extracting features"):
            for image, target in zip(images, targets):
                # 转换为numpy
                image_np = image.permute(1, 2, 0).numpy()
                image_np = (image_np * np.array([0.229, 0.224, 0.225]) +
                           np.array([0.485, 0.456, 0.406])) * 255
                image_np = image_np.astype(np.uint8)

                # 生成候选框
                proposals = self.ss.generate_proposals(image_np, max_proposals=100)

                # 提取特征
                features, valid_proposals = self.feature_extractor.extract_features(image_np, proposals)

                if len(features) == 0:
                    continue

                # 为每个候选框分配标签
                gt_boxes = target['boxes'].numpy()
                gt_labels = target['labels'].numpy()

                labels = self._assign_labels_to_proposals(valid_proposals, gt_boxes, gt_labels)

                all_features.append(features)
                all_labels.append(labels)

        # 合并所有特征和标签
        if len(all_features) > 0:
            all_features = np.vstack(all_features)
            all_labels = np.concatenate(all_labels)
        else:
            all_features = np.array([])
            all_labels = np.array([])

        print(f"Training data prepared: {len(all_features)} samples")

        return all_features, all_labels

    def _assign_labels_to_proposals(self, proposals, gt_boxes, gt_labels):
        """
        为候选框分配标签

        Args:
            proposals: 候选框列表 [[x1,y1,x2,y2], ...]
            gt_boxes: 真实框 [[x1,y1,x2,y2], ...]
            gt_labels: 真实标签 [class_id, ...]

        Returns:
            labels: 候选框标签 [0, 1, 2, ...] (0为背景)
        """
        labels = []

        for proposal in proposals:
            max_iou = 0
            best_label = 0  # 背景

            for gt_box, gt_label in zip(gt_boxes, gt_labels):
                iou = self._compute_iou(proposal, gt_box)
                if iou > max_iou:
                    max_iou = iou
                    best_label = int(gt_label.item()) + 1  # 将正样本标签转换为1-based

            # 如果IoU足够大，认为是正样本，否则为背景
            if max_iou >= self.iou_threshold:
                labels.append(best_label)
            else:
                labels.append(0)  # 背景

        return np.array(labels)

    def _compute_iou(self, box1, box2):
        """计算IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / (union + 1e-6)

    def train_classifiers(self, features, labels):
        """
        训练SVM分类器

        Args:
            features: 特征数组
            labels: 标签数组
        """
        print("Training SVM classifiers...")

        # 为每个类别训练一个SVM
        for class_id in range(self.num_classes + 1):  # +1 for background
            if class_id == 0:
                class_name = "background"
            else:
                class_name = f"class_{class_id}"

            print(f"Training {class_name} classifier...")

            # 创建二分类标签（当前类别 vs 其他）
            binary_labels = (labels == class_id).astype(int)

            # 平衡正负样本（可选）
            pos_samples = np.sum(binary_labels == 1)
            neg_samples = np.sum(binary_labels == 0)

            if pos_samples == 0:
                print(f"  No positive samples for {class_name}, skipping")
                continue

            # 训练SVM
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)

            classifier = SVC(kernel='linear', C=1.0, probability=True)
            classifier.fit(features_scaled, binary_labels)

            self.classifiers[class_id] = classifier
            self.scalers[class_id] = scaler

            # 评估训练准确率
            pred = classifier.predict(features_scaled)
            acc = accuracy_score(binary_labels, pred)
            print(f"  Training accuracy: {acc:.4f}")

    def save_model(self, save_path):
        """保存模型"""
        model_data = {
            'classifiers': self.classifiers,
            'scalers': self.scalers,
            'config': self.config
        }

        with open(save_path, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {save_path}")

    def load_model(self, load_path):
        """加载模型"""
        with open(load_path, 'rb') as f:
            model_data = pickle.load(f)

        self.classifiers = model_data['classifiers']
        self.scalers = model_data['scalers']

        print(f"Model loaded from {load_path}")


def main():
    parser = argparse.ArgumentParser(description='Train R-CNN')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--dataset', type=str, default='bccd',
                       help='Dataset name (bccd or voc)')

    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 创建R-CNN训练器
    trainer = RCNNTrainer(config, device)

    # 准备训练数据
    print('Loading dataset...')
    train_loader = get_dataloader(
        args.dataset,
        config['dataset']['root'],
        batch_size=1,  # R-CNN需要逐张处理
        split='train'
    )

    # 提取特征和标签
    features, labels = trainer.prepare_training_data(train_loader)

    if len(features) == 0:
        print("No training data extracted!")
        return

    # 训练分类器
    trainer.train_classifiers(features, labels)

    # 保存模型
    model_path = os.path.join(config['paths']['checkpoints'], 'rcnn_model.pkl')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    trainer.save_model(model_path)

    # 保存训练信息
    train_info = {
        'model': 'R-CNN',
        'dataset': args.dataset,
        'num_classes': config['dataset']['num_classes'],
        'num_training_samples': len(features),
        'feature_dim': features.shape[1] if len(features) > 0 else 0,
        'training_time_seconds': 0,  # TODO: 添加计时
        'model_path': model_path
    }

    info_path = os.path.join(config['paths']['metrics'], 'rcnn_train_info.json')
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    import json
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(train_info, f, indent=4)

    print('\n' + '='*50)
    print('R-CNN Training completed!')
    print(f'Model saved to: {model_path}')
    print(f'Training samples: {len(features)}')
    print('='*50)


if __name__ == '__main__':
    main()
