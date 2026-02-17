"""
Faster R-CNN训练脚本
使用PyTorch的torchvision实现
"""
import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import yaml
import argparse
from tqdm import tqdm
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset import get_dataloader
from utils.common import Timer, count_parameters, save_checkpoint


def get_model(num_classes):
    """
    创建Faster R-CNN模型
    
    Args:
        num_classes: 类别数(包括背景)
    """
    # 加载预训练模型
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

        # Torchvision Faster R-CNN要求正类标签从1开始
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


def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Evaluating'):
            images = [img.to(device) for img in images]
            predictions = model(images)
            
            all_predictions.extend(predictions)
            all_targets.extend(targets)
    
    return all_predictions, all_targets


def main():
    parser = argparse.ArgumentParser(description='Train Faster R-CNN')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.005,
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
    model = get_model(num_classes)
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
        print(f'Epoch {epoch}/{args.epochs} - Train Loss: {train_loss:.4f}')
        
        # 更新学习率
        lr_scheduler.step()
        
        # 保存最佳模型
        if train_loss < best_loss:
            best_loss = train_loss
            checkpoint_path = os.path.join(
                config['paths']['checkpoints'], 
                'faster_rcnn_best.pth'
            )
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            save_checkpoint(model, optimizer, epoch, checkpoint_path)
    
    train_time = time.time() - train_start_time
    
    # 保存最终模型
    final_checkpoint_path = os.path.join(
        config['paths']['checkpoints'],
        'faster_rcnn_final.pth'
    )
    save_checkpoint(model, optimizer, args.epochs, final_checkpoint_path)
    
    # 保存训练信息
    train_info = {
        'model': 'Faster R-CNN',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'num_parameters': num_params,
        'train_time_seconds': train_time,
        'train_time_hours': train_time / 3600,
        'final_train_loss': train_loss
    }
    
    import json
    info_path = os.path.join(config['paths']['metrics'], 'faster_rcnn_train_info.json')
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(train_info, f, indent=4)
    
    print('\n' + '='*50)
    print('Training completed!')
    print(f'Total training time: {train_time/3600:.2f} hours')
    print(f'Model saved to: {final_checkpoint_path}')
    print('='*50)


if __name__ == '__main__':
    main()
