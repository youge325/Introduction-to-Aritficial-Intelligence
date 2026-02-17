"""
YOLOv5训练脚本
使用ultralytics库
"""
import os
import sys
import yaml
import argparse
import json
import time
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from ultralytics import YOLO
except ImportError:
    print("Please install ultralytics: pip install ultralytics")
    sys.exit(1)


def prepare_yolo_dataset(config, dataset_name):
    """
    准备YOLO格式的数据集配置文件
    
    Args:
        config: 配置字典
        dataset_name: 数据集名称
    """
    # YOLO数据集配置
    if dataset_name == 'bccd':
        dataset_config = {
            'path': os.path.join(config['dataset']['root'], 'BCCD'),
            'train': 'JPEGImages',  # 训练图像目录
            'val': 'JPEGImages',    # 验证图像目录
            'names': {
                0: 'RBC',
                1: 'WBC',
                2: 'Platelets'
            }
        }
    elif dataset_name == 'voc':
        dataset_config = {
            'path': os.path.join(config['dataset']['root'], 'VOC2007'),
            'train': 'JPEGImages',
            'val': 'JPEGImages',
            'names': {i: name for i, name in enumerate([
                'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                'bus', 'car', 'cat', 'chair', 'cow',
                'diningtable', 'dog', 'horse', 'motorbike', 'person',
                'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
            ])}
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # 保存配置文件
    yaml_path = 'yolo_dataset.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(dataset_config, f)
    
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv5')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--img_size', type=int, default=640,
                       help='Image size')
    parser.add_argument('--model', type=str, default='yolov5s',
                       choices=['yolov5n', 'yolov5s', 'yolov5m', 'yolov5l', 'yolov5x'],
                       help='YOLOv5 model variant')
    parser.add_argument('--dataset', type=str, default='bccd',
                       help='Dataset name (bccd or voc)')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f'Training YOLOv5 ({args.model})...')
    
    # 准备数据集配置
    print('Preparing dataset configuration...')
    dataset_yaml = prepare_yolo_dataset(config, args.dataset)
    
    # 创建模型
    print(f'Loading {args.model} model...')
    model = YOLO(f'{args.model}.pt')  # 加载预训练权重
    
    # 训练
    print('Starting training...')
    train_start_time = time.time()
    
    results = model.train(
        data=dataset_yaml,
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        project=config['paths']['checkpoints'],
        name='yolov5',
        exist_ok=True,
        pretrained=True,
        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        verbose=True,
        device=0 if config['training']['device'] == 'cuda' else 'cpu'
    )
    
    train_time = time.time() - train_start_time
    
    # 统计参数量
    num_params = sum(p.numel() for p in model.model.parameters())
    
    # 保存训练信息
    train_info = {
        'model': f'YOLOv5 ({args.model})',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'image_size': args.img_size,
        'num_parameters': num_params,
        'train_time_seconds': train_time,
        'train_time_hours': train_time / 3600,
    }
    
    # 添加训练结果
    if hasattr(results, 'results_dict'):
        train_info.update(results.results_dict)
    
    info_path = os.path.join(config['paths']['metrics'], 'yolov5_train_info.json')
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(train_info, f, indent=4)
    
    print('\n' + '='*50)
    print('Training completed!')
    print(f'Total training time: {train_time/3600:.2f} hours')
    print(f'Model parameters: {num_params:,}')
    print(f'Results saved to: {config["paths"]["checkpoints"]}/yolov5')
    print('='*50)


if __name__ == '__main__':
    main()
