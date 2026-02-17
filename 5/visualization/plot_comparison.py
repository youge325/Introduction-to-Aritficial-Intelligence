"""
绘制模型性能对比图
包括: mAP vs FPS散点图, 参数量对比等
"""
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import yaml

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_map_vs_fps(results, output_dir):
    """
    绘制mAP vs FPS散点图
    
    Args:
        results: 结果字典
        output_dir: 输出目录
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    models = []
    maps = []
    fps = []
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, (model_name, result) in enumerate(results.items()):
        models.append(result['model'])
        maps.append(result['mAP'])
        fps.append(result['FPS'])
        
        # 绘制点
        ax.scatter(fps[-1], maps[-1], s=500, c=colors[i % len(colors)], 
                  alpha=0.6, edgecolors='black', linewidth=2, label=model_name)
        
        # 添加标签
        ax.annotate(result['model'], 
                   (fps[-1], maps[-1]),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[i % len(colors)], 
                           alpha=0.3))
    
    ax.set_xlabel('推理速度 (FPS)', fontsize=14, fontweight='bold')
    ax.set_ylabel('平均检测精度 (mAP)', fontsize=14, fontweight='bold')
    ax.set_title('目标检测模型: 速度 vs 精度对比', fontsize=16, fontweight='bold', pad=20)
    
    # 设置对数刻度（FPS差异较大）
    ax.set_xscale('log')
    
    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 图例
    ax.legend(loc='best', fontsize=11, framealpha=0.9)
    
    # 添加区域标注
    ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.3, label='高精度线 (mAP=0.7)')
    ax.axvline(x=10, color='orange', linestyle='--', alpha=0.3, label='实时检测线 (10 FPS)')
    
    plt.tight_layout()
    
    # 保存
    output_path = os.path.join(output_dir, 'map_vs_fps.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_path}')
    
    plt.close()


def plot_parameters_comparison(results, output_dir):
    """
    绘制模型参数量对比图
    
    Args:
        results: 结果字典
        output_dir: 输出目录
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = [result['model'] for result in results.values()]
    params = [result['num_parameters_M'] for result in results.values()]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    bars = ax.bar(models, params, color=colors[:len(models)], alpha=0.7, edgecolor='black')
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}M',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('参数量 (百万)', fontsize=12, fontweight='bold')
    ax.set_title('模型参数量对比', fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'parameters_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_path}')
    
    plt.close()


def plot_metrics_radar(results, output_dir):
    """
    绘制雷达图对比多个指标
    
    Args:
        results: 结果字典
        output_dir: 输出目录
    """
    # 准备数据
    categories = ['mAP', '速度\n(FPS)', '模型大小\n(反向)']
    N = len(categories)
    
    # 归一化数据到0-1
    all_maps = [r['mAP'] for r in results.values()]
    all_fps = [r['FPS'] for r in results.values()]
    all_params = [r['num_parameters_M'] for r in results.values()]
    
    max_map = max(all_maps)
    max_fps = max(all_fps)
    max_params = max(all_params)
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, (model_name, result) in enumerate(results.items()):
        # 归一化数据
        values = [
            result['mAP'] / max_map,
            result['FPS'] / max_fps,
            1 - (result['num_parameters_M'] / max_params)  # 反向: 参数越少越好
        ]
        
        # 闭合多边形
        values += values[:1]
        
        # 角度
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        # 绘制
        ax.plot(angles, values, 'o-', linewidth=2, label=result['model'], 
               color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])
    
    # 设置标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylim(0, 1)
    
    # 标题和图例
    ax.set_title('模型综合性能雷达图', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'metrics_radar.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_path}')
    
    plt.close()


def plot_inference_time(results, output_dir):
    """
    绘制推理时间对比图
    
    Args:
        results: 结果字典
        output_dir: 输出目录
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = [result['model'] for result in results.values()]
    times = [result['inference_time_ms'] for result in results.values()]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    bars = ax.barh(models, times, color=colors[:len(models)], alpha=0.7, edgecolor='black')
    
    # 添加数值标签
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
               f'{width:.1f} ms',
               ha='left', va='center', fontsize=11, fontweight='bold', 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('推理时间 (毫秒)', fontsize=12, fontweight='bold')
    ax.set_title('单张图像推理时间对比', fontsize=14, fontweight='bold', pad=15)
    ax.set_xscale('log')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'inference_time.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_path}')
    
    plt.close()


def main():
    # 加载配置
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载结果
    results_path = os.path.join(config['paths']['metrics'], 'all_results.json')
    
    if not os.path.exists(results_path):
        print(f'Results file not found: {results_path}')
        print('Please run evaluate_all.py first!')
        return
    
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 创建输出目录
    output_dir = config['paths']['visualizations']
    os.makedirs(output_dir, exist_ok=True)
    
    print('Generating comparison plots...')
    print('='*50)
    
    # 生成各种图表
    plot_map_vs_fps(results, output_dir)
    plot_parameters_comparison(results, output_dir)
    plot_metrics_radar(results, output_dir)
    plot_inference_time(results, output_dir)
    
    print('='*50)
    print(f'All plots saved to: {output_dir}')
    print('\nGenerated plots:')
    print('  1. map_vs_fps.png - mAP vs FPS散点图')
    print('  2. parameters_comparison.png - 参数量对比')
    print('  3. metrics_radar.png - 综合性能雷达图')
    print('  4. inference_time.png - 推理时间对比')


if __name__ == '__main__':
    main()
