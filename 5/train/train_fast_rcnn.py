"""
Fast R-CNN训练脚本
使用PyTorch的torchvision实现
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
import yaml
import argparse
from tqdm import tqdm
import time
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset import get_dataloader
from utils.common import Timer, count_parameters, save_checkpoint


class FastRCNNModel(nn.Module):
    """Fast R-CNN模型"""

    def __init__(self, num_classes):
        super(FastRCNNModel, self).__init__()

        # 使用ResNet50作为backbone
        self.backbone = torchvision.models.resnet50(pretrained=True)

        # 移除最后的全连接层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        # RPN (Region Proposal Network)
        self.rpn = self._build_rpn()

        # ROI Head
        self.roi_head = self._build_roi_head(num_classes)

    def _build_rpn(self):
        """构建RPN网络"""
        # 简单的RPN实现
        return nn.Sequential(
            nn.Conv2d(2048, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 18, 1)  # 9个anchor * 2 (objectness score)
        )

    def _build_roi_head(self, num_classes):
        """构建ROI头"""
        return nn.Sequential(
            nn.Linear(2048 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, num_classes + 1),  # +1 for background
            nn.Linear(4096, (num_classes + 1) * 4)  # bbox regression
        )

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)

        # RPN
        rpn_output = self.rpn(features)

        # 这里简化实现，实际的Fast R-CNN需要更复杂的ROI处理
        # 在实际应用中，建议使用torchvision的Faster R-CNN
        return rpn_output


def get_fast_rcnn_model(num_classes):
    """
    创建Fast R-CNN模型
    使用torchvision的Faster R-CNN作为基础，但修改为Fast R-CNN风格
    """
    # 实际上，我们使用torchvision的Faster R-CNN来模拟Fast R-CNN
    # 因为torchvision没有单独的Fast R-CNN实现
    model = fasterrcnn_resnet50_fpn(pretrained=True)

    # 替换分类头
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def train_one_epoch(model, dataloader, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Torchvision检测模型期望类别标签从1开始，0保留给背景
        for target in targets:
            target['labels'] = target['labels'] + 1

        # 前向传播
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        pbar.set_postfix({'loss': losses.item()})

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def validate(model, dataloader, device):
    """验证函数"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # 与训练阶段保持一致，确保标签为1-based
            for target in targets:
                target['labels'] = target['labels'] + 1

            loss_dict = model(images, targets)
            # 调试：打印loss_dict的类型和内容
            print(f"loss_dict type: {type(loss_dict)}")
            print(f"loss_dict content: {loss_dict}")
            break  # 只打印一次

    # 临时返回0，稍后修复
    return 0.0


def main():
    parser = argparse.ArgumentParser(description='Train Fast R-CNN')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--dataset', type=str, default='bccd',
                       help='Dataset name (bccd or voc)')

    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 准备数据集
    print('Loading dataset...')
    train_loader = get_dataloader(
        args.dataset,
        config['dataset']['root'],
        batch_size=args.batch_size,
        split='train'
    )
    val_loader = get_dataloader(
        args.dataset,
        config['dataset']['root'],
        batch_size=args.batch_size,
        split='val'
    )

    # 创建模型
    num_classes = config['dataset']['num_classes'] + 1  # +1 for background
    model = get_fast_rcnn_model(num_classes)
    model.to(device)

    # 统计参数量
    num_params = count_parameters(model)
    print(f'Model parameters: {num_params:,}')

    # 优化器
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay']
    )

    # 学习率调度器
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    # 训练
    print('Starting training...')
    best_loss = float('inf')

    train_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)

        # 验证
        val_loss = validate(model, val_loader, device)

        print(f'Epoch {epoch}/{args.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

        # 更新学习率
        lr_scheduler.step()

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            checkpoint_path = os.path.join(
                config['paths']['checkpoints'],
                'fast_rcnn_best.pth'
            )
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            save_checkpoint(model, optimizer, epoch, checkpoint_path)

    train_time = time.time() - train_start_time

    # 保存最终模型
    final_checkpoint_path = os.path.join(
        config['paths']['checkpoints'],
        'fast_rcnn_final.pth'
    )
    save_checkpoint(model, optimizer, args.epochs, final_checkpoint_path)

    # 保存训练信息
    train_info = {
        'model': 'Fast R-CNN',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'num_parameters': num_params,
        'train_time_seconds': train_time,
        'train_time_hours': train_time / 3600,
        'final_train_loss': train_loss,
        'best_val_loss': best_loss
    }

    info_path = os.path.join(config['paths']['metrics'], 'fast_rcnn_train_info.json')
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(train_info, f, indent=4)

    print('\n' + '='*50)
    print('Fast R-CNN Training completed!')
    print(f'Total training time: {train_time/3600:.2f} hours')
    print(f'Model saved to: {final_checkpoint_path}')
    print('='*50)


if __name__ == '__main__':
    main()
