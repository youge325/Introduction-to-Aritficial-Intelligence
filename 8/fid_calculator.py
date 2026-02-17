import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from scipy import linalg
from tqdm import tqdm

class InceptionV3Feature(nn.Module):
    """使用InceptionV3提取特征用于FID计算"""
    def __init__(self):
        super(InceptionV3Feature, self).__init__()
        inception = models.inception_v3(pretrained=True)
        inception.eval()
        
        # 移除最后的全连接层，保留到pool3
        self.feature_extractor = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        )
        
        # 冻结参数
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        # x: [B, 1, 28, 28] -> [B, 3, 299, 299]
        # 调整大小并转换为3通道
        x = torch.nn.functional.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)  # 灰度图转RGB
        
        features = self.feature_extractor(x)
        return features.squeeze(-1).squeeze(-1)

def calculate_activation_statistics(images, model, batch_size=50, device='cuda'):
    """计算图像的激活统计"""
    model.eval()
    
    # 创建数据加载器
    dataset = TensorDataset(images)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    activations = []
    
    with torch.no_grad():
        for (batch,) in tqdm(dataloader, desc='提取特征'):
            batch = batch.to(device)
            activation = model(batch)
            activations.append(activation.cpu().numpy())
    
    activations = np.concatenate(activations, axis=0)
    
    # 计算均值和协方差
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    
    return mu, sigma

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """计算Frechet距离"""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    
    # 计算sqrt(sigma1 * sigma2)
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    # 数值稳定性
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # 虚部很小的话置为0
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f'Imaginary component {m}')
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

def calculate_fid(real_images, fake_images, device='cuda'):
    """
    计算FID分数
    real_images: [N, 1, 28, 28] Tensor
    fake_images: [N, 1, 28, 28] Tensor
    """
    print("初始化InceptionV3模型...")
    model = InceptionV3Feature().to(device)
    
    print("计算真实图像的统计信息...")
    mu_real, sigma_real = calculate_activation_statistics(real_images, model, device=device)
    
    print("计算生成图像的统计信息...")
    mu_fake, sigma_fake = calculate_activation_statistics(fake_images, model, device=device)
    
    print("计算FID...")
    fid_value = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
    
    return fid_value

def get_mnist_test_images():
    """获取MNIST测试集图像"""
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # 获取所有测试图像
    images = []
    for img, _ in test_dataset:
        images.append(img)
    
    images = torch.stack(images)
    return images

if __name__ == '__main__':
    # 测试FID计算
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 获取真实图像
    real_images = get_mnist_test_images()
    print(f"真实图像数量: {len(real_images)}")
    
    # 生成随机图像作为测试
    fake_images = torch.rand(1000, 1, 28, 28)
    
    # 计算FID
    fid = calculate_fid(real_images, fake_images, device=device)
    print(f"FID分数: {fid:.2f}")
