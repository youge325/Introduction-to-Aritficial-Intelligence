import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os

# 简单的UNet模型用于DDPM
class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, time_dim=256):
        super(UNet, self).__init__()
        
        # 时间嵌入
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)
        )
        
        # 下采样
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1),  # 14x14
            nn.GroupNorm(8, 128),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1),  # 7x7
            nn.GroupNorm(8, 256),
            nn.ReLU()
        )
        
        # 时间条件融合
        self.time_proj1 = nn.Linear(time_dim, 64)
        self.time_proj2 = nn.Linear(time_dim, 128)
        self.time_proj3 = nn.Linear(time_dim, 256)
        
        # 上采样
        self.upconv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 14x14
            nn.GroupNorm(8, 128),
            nn.ReLU()
        )
        self.upconv2 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 4, 2, 1),  # 28x28
            nn.GroupNorm(8, 64),
            nn.ReLU()
        )
        self.out = nn.Conv2d(128, out_channels, 3, 1, 1)
    
    def forward(self, x, t):
        # 时间嵌入
        t_emb = self.time_mlp(t.view(-1, 1))
        
        # 编码器
        x1 = self.conv1(x)
        x1 = x1 + self.time_proj1(t_emb)[:, :, None, None]
        
        x2 = self.conv2(x1)
        x2 = x2 + self.time_proj2(t_emb)[:, :, None, None]
        
        x3 = self.conv3(x2)
        x3 = x3 + self.time_proj3(t_emb)[:, :, None, None]
        
        # 解码器
        x = self.upconv1(x3)
        x = torch.cat([x, x2], dim=1)
        
        x = self.upconv2(x)
        x = torch.cat([x, x1], dim=1)
        
        x = self.out(x)
        return x

class DDPM:
    def __init__(self, model, T=1000, beta_start=0.0001, beta_end=0.02, device='cuda'):
        self.model = model
        self.T = T
        self.device = device
        
        # 定义beta schedule (线性)
        self.betas = torch.linspace(beta_start, beta_end, T).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        
        # 计算用于采样的系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_0, t, noise=None):
        """前向扩散过程"""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, x_t, t):
        """反向采样一步"""
        betas_t = self.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t][:, None, None, None]
        
        # 预测噪声
        predicted_noise = self.model(x_t, t.float())
        
        # 计算均值
        model_mean = sqrt_recip_alphas_t * (x_t - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
        
        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t][:, None, None, None]
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    def sample(self, batch_size):
        """从噪声生成图像"""
        self.model.eval()
        with torch.no_grad():
            x = torch.randn(batch_size, 1, 28, 28).to(self.device)
            
            for t in reversed(range(self.T)):
                t_batch = torch.full((batch_size,), t, dtype=torch.long).to(self.device)
                x = self.p_sample(x, t_batch)
            
            return x

def train_ddpm(epochs=50, batch_size=128, lr=0.0001, T=1000, device='cuda'):
    # 数据加载
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # 模型初始化
    model = UNet().to(device)
    ddpm = DDPM(model, T=T, device=device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # 训练
    print(f"开始训练DDPM (T={T})...")
    for epoch in range(epochs):
        model.train()
        loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch_idx, (data, _) in enumerate(loop):
            data = data.to(device)
            batch_size_curr = data.size(0)
            
            # 随机采样时间步
            t = torch.randint(0, T, (batch_size_curr,)).to(device)
            
            # 添加噪声
            noise = torch.randn_like(data)
            x_t = ddpm.q_sample(data, t, noise)
            
            # 预测噪声
            optimizer.zero_grad()
            predicted_noise = model(x_t, t.float())
            loss = criterion(predicted_noise, noise)
            loss.backward()
            optimizer.step()
            
            loop.set_postfix(loss=loss.item())
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/ddpm_model.pth')
    print("DDPM训练完成!")
    
    return ddpm

def generate_images_ddpm(num_images=5000, T=1000, device='cuda'):
    model = UNet().to(device)
    model.load_state_dict(torch.load('models/ddpm_model.pth'))
    ddpm = DDPM(model, T=T, device=device)
    
    images = []
    print("生成图像中...")
    for i in tqdm(range(0, num_images, 50)):
        batch_size = min(50, num_images - i)
        fake_imgs = ddpm.sample(batch_size)
        # 转换到[0, 1]范围
        fake_imgs = (fake_imgs + 1) / 2
        images.append(fake_imgs.cpu())
    
    images = torch.cat(images, dim=0)
    return images

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 训练
    train_ddpm(epochs=30, T=1000, device=device)
    
    # 生成图像
    images = generate_images_ddpm(num_images=5000, T=1000, device=device)
    print(f"生成了 {images.size(0)} 张图像")
