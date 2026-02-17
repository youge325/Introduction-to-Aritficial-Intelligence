"""
MNIST生成模型大比拼 - 主运行脚本
训练三种生成模型(DCGAN, VAE, DDPM),生成图像并计算FID分数
"""

import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')

# 导入模型
from dcgan import train_dcgan, generate_images_dcgan
from vae import train_vae, generate_images_vae
from ddpm import train_ddpm, generate_images_ddpm
from fid_calculator import calculate_fid, get_mnist_test_images

def visualize_samples(images, title, save_path, num_samples=25):
    """可视化生成样本"""
    fig, axes = plt.subplots(5, 5, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)
    
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            img = images[i].squeeze().numpy()
            ax.imshow(img, cmap='gray')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"样本可视化已保存到: {save_path}")

def main():
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"{'='*60}")
    print(f"使用设备: {device}")
    print(f"{'='*60}\n")
    
    # 创建保存目录
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 获取MNIST测试集
    print("加载MNIST测试集...")
    real_images = get_mnist_test_images()
    print(f"测试集图像数量: {len(real_images)}\n")
    
    results = {}
    
    # ========== 1. DCGAN ==========
    print(f"\n{'='*60}")
    print("1. 训练 DCGAN")
    print(f"{'='*60}")
    
    if not os.path.exists('models/dcgan_generator.pth'):
        train_dcgan(epochs=50, batch_size=128, lr=0.0002, device=device)
    else:
        print("检测到已有DCGAN模型，跳过训练\n")
    
    print("生成DCGAN图像...")
    dcgan_images = generate_images_dcgan(num_images=5000, device=device)
    visualize_samples(dcgan_images, 'DCGAN Generated Samples', 'results/dcgan_samples.png')
    
    print("计算DCGAN的FID...")
    dcgan_fid = calculate_fid(real_images, dcgan_images, device=device)
    results['DCGAN'] = dcgan_fid
    print(f"DCGAN FID: {dcgan_fid:.2f}\n")
    
    # ========== 2. VAE ==========
    print(f"\n{'='*60}")
    print("2. 训练 VAE")
    print(f"{'='*60}")
    
    if not os.path.exists('models/vae_model.pth'):
        train_vae(epochs=50, batch_size=128, lr=0.001, latent_dim=20, beta=1.0, device=device)
    else:
        print("检测到已有VAE模型,跳过训练\n")
    
    print("生成VAE图像...")
    vae_images = generate_images_vae(num_images=5000, latent_dim=20, device=device)
    visualize_samples(vae_images, 'VAE Generated Samples', 'results/vae_samples.png')
    
    print("计算VAE的FID...")
    vae_fid = calculate_fid(real_images, vae_images, device=device)
    results['VAE'] = vae_fid
    print(f"VAE FID: {vae_fid:.2f}\n")
    
    # ========== 3. DDPM ==========
    print(f"\n{'='*60}")
    print("3. 训练 DDPM")
    print(f"{'='*60}")
    
    if not os.path.exists('models/ddpm_model.pth'):
        train_ddpm(epochs=30, batch_size=128, lr=0.0001, T=1000, device=device)
    else:
        print("检测到已有DDPM模型,跳过训练\n")
    
    print("生成DDPM图像...")
    ddpm_images = generate_images_ddpm(num_images=5000, T=1000, device=device)
    visualize_samples(ddpm_images, 'DDPM Generated Samples', 'results/ddpm_samples.png')
    
    print("计算DDPM的FID...")
    ddpm_fid = calculate_fid(real_images, ddpm_images, device=device)
    results['DDPM'] = ddpm_fid
    print(f"DDPM FID: {ddpm_fid:.2f}\n")
    
    # ========== 结果汇总 ==========
    print(f"\n{'='*60}")
    print("实验结果汇总")
    print(f"{'='*60}")
    print(f"{'模型':<15} {'FID分数':<15}")
    print(f"{'-'*30}")
    for model_name, fid_score in sorted(results.items(), key=lambda x: x[1]):
        print(f"{model_name:<15} {fid_score:<15.2f}")
    
    best_model = min(results.items(), key=lambda x: x[1])
    print(f"\n最佳模型: {best_model[0]} (FID: {best_model[1]:.2f})")
    
    # 绘制FID对比图
    plt.figure(figsize=(10, 6))
    models = list(results.keys())
    fids = list(results.values())
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    bars = plt.bar(models, fids, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    plt.ylabel('FID Score (Lower is Better)', fontsize=12)
    plt.title('FID Comparison of Different Generative Models on MNIST', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱状图上标注数值
    for bar, fid in zip(bars, fids):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{fid:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/fid_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFID对比图已保存到: results/fid_comparison.png")
    
    # 保存结果到文件
    with open('results/results.txt', 'w', encoding='utf-8') as f:
        f.write("MNIST生成模型大比拼 - 实验结果\n")
        f.write("="*60 + "\n\n")
        f.write("FID分数 (越低越好):\n")
        f.write("-"*30 + "\n")
        for model_name, fid_score in sorted(results.items(), key=lambda x: x[1]):
            f.write(f"{model_name}: {fid_score:.2f}\n")
        f.write("\n" + "="*60 + "\n")
        f.write(f"最佳模型: {best_model[0]} (FID: {best_model[1]:.2f})\n\n")
        
        # 分析
        f.write("="*60 + "\n")
        f.write("简短分析:\n")
        f.write("="*60 + "\n\n")
        
        analysis = generate_analysis(results)
        f.write(analysis)
    
    print(f"完整结果已保存到: results/results.txt")
    print(f"\n{'='*60}")
    print("所有实验完成!")
    print(f"{'='*60}")

def generate_analysis(results):
    """生成分析报告"""
    sorted_results = sorted(results.items(), key=lambda x: x[1])
    best_model = sorted_results[0][0]
    
    analysis = f"""根据FID分数评估,{best_model}表现最佳。

DCGAN: 通过对抗训练学习数据分布,能生成较清晰的图像,但训练不稳定,易出现模式崩溃。

VAE: 基于变分推断,训练稳定,但重构损失导致生成图像较模糊,细节不够清晰。

DDPM: 扩散模型通过逐步去噪生成图像,理论基础扎实,生成质量高,但采样速度较慢(需要T步迭代)。

总体而言,DDPM在图像质量上通常优于GAN和VAE,但计算开销更大。VAE训练最稳定但生成质量相对较低。
DCGAN在训练良好的情况下能达到不错的效果,是三者中训练速度最快的。
"""
    return analysis

if __name__ == '__main__':
    main()
