"""
数据集加载和处理
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple


class BCCDDataset(Dataset):
    """BCCD血细胞检测数据集"""
    
    def __init__(self, root_dir: str, split: str = 'train', transform=None):
        """
        Args:
            root_dir: 数据集根目录
            split: 'train', 'val', 或 'test'
            transform: 数据增强
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # BCCD类别映射
        self.classes = ['RBC', 'WBC', 'Platelets']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 加载图像列表
        self.image_dir = os.path.join(root_dir, 'BCCD', 'JPEGImages')
        self.annotation_dir = os.path.join(root_dir, 'BCCD', 'Annotations')
        
        # 获取所有图像文件
        all_images = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.jpg')])
        
        # 划分数据集 (80% train, 10% val, 10% test)
        n = len(all_images)
        if split == 'train':
            self.images = all_images[:int(0.8 * n)]
        elif split == 'val':
            self.images = all_images[int(0.8 * n):int(0.9 * n)]
        else:  # test
            self.images = all_images[int(0.9 * n):]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # 加载图像
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # 加载标注
        xml_name = img_name.replace('.jpg', '.xml')
        xml_path = os.path.join(self.annotation_dir, xml_name)
        boxes, labels = self._parse_xml(xml_path)
        
        # 转换为tensor
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64)
        }
        
        return image, target
    
    def _parse_xml(self, xml_path: str) -> Tuple[List, List]:
        """解析VOC格式的XML标注文件"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in self.class_to_idx:
                continue
            
            label = self.class_to_idx[name]
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)
        
        return boxes, labels


class VOCDataset(Dataset):
    """Pascal VOC数据集"""
    
    def __init__(self, root_dir: str, year: str = '2007', 
                 split: str = 'train', transform=None):
        """
        Args:
            root_dir: 数据集根目录
            year: '2007' 或 '2012'
            split: 'train', 'val', 或 'test'
            transform: 数据增强
        """
        self.root_dir = root_dir
        self.year = year
        self.split = split
        self.transform = transform
        
        # VOC类别 (20类)
        self.classes = [
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow',
            'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 路径设置
        voc_root = os.path.join(root_dir, f'VOC{year}')
        self.image_dir = os.path.join(voc_root, 'JPEGImages')
        self.annotation_dir = os.path.join(voc_root, 'Annotations')
        
        # 读取图像列表
        split_file = os.path.join(voc_root, 'ImageSets', 'Main', f'{split}.txt')
        with open(split_file, 'r', encoding='utf-8') as f:
            self.image_ids = [line.strip() for line in f.readlines()]
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        
        # 加载图像
        img_path = os.path.join(self.image_dir, f'{img_id}.jpg')
        image = Image.open(img_path).convert('RGB')
        
        # 加载标注
        xml_path = os.path.join(self.annotation_dir, f'{img_id}.xml')
        boxes, labels = self._parse_xml(xml_path)
        
        # 转换
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64)
        }
        
        return image, target
    
    def _parse_xml(self, xml_path: str) -> Tuple[List, List]:
        """解析VOC格式的XML标注文件"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in self.class_to_idx:
                continue
            
            label = self.class_to_idx[name]
            bbox = obj.find('bndbox')
            xmin = int(float(bbox.find('xmin').text))
            ymin = int(float(bbox.find('ymin').text))
            xmax = int(float(bbox.find('xmax').text))
            ymax = int(float(bbox.find('ymax').text))
            
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)
        
        return boxes, labels


def get_dataloader(dataset_name: str, root_dir: str, batch_size: int = 8,
                   split: str = 'train', num_workers: int = 4) -> DataLoader:
    """
    获取数据加载器
    
    Args:
        dataset_name: 'bccd' 或 'voc'
        root_dir: 数据集根目录
        batch_size: 批次大小
        split: 数据集划分
        num_workers: 工作进程数
    
    Returns:
        DataLoader
    """
    # 数据增强
    if split == 'train':
        transform = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                 saturation=0.2, hue=0.1),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    # 创建数据集
    if dataset_name.lower() == 'bccd':
        dataset = BCCDDataset(root_dir, split, transform)
    elif dataset_name.lower() == 'voc':
        dataset = VOCDataset(root_dir, year='2007', split=split, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # 创建DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return dataloader


def collate_fn(batch):
    """自定义collate函数，处理不同数量的目标"""
    images = []
    targets = []
    
    for image, target in batch:
        images.append(image)
        targets.append(target)
    
    images = torch.stack(images, dim=0)
    
    return images, targets
