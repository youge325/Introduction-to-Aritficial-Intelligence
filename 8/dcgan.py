import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os

# 生成器
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        
        self.main = nn.Sequential(
            # 输入是 latent_dim x 1 x 1
            nn.ConvTranspose2d(latent_dim, 256, 7, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # 7x7
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 14x14
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 28x28
            nn.Conv2d(64, 1, 3, 1, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, z):
        return self.main(z)

# 判别器
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        
        self.main = nn.Sequential(
            # 输入 1 x 28 x 28
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 14x14
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 7x7
            nn.Conv2d(128, 256, 3, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # 4x4
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.main(x).view(-1, 1)

def train_dcgan(epochs=50, batch_size=128, lr=0.0002, device='cuda'):
    # 数据加载
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # 模型初始化
    G = Generator().to(device)
    D = Discriminator().to(device)
    
    # 权重初始化
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    G.apply(weights_init)
    D.apply(weights_init)
    
    # 优化器
    optimizer_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # 损失函数
    criterion = nn.BCELoss()
    
    # 训练
    print("开始训练DCGAN...")
    for epoch in range(epochs):
        loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for i, (real_imgs, _) in enumerate(loop):
            batch_size_curr = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            
            # 标签
            real_labels = torch.ones(batch_size_curr, 1).to(device)
            fake_labels = torch.zeros(batch_size_curr, 1).to(device)
            
            # 训练判别器
            optimizer_D.zero_grad()
            
            # 真实图像
            real_output = D(real_imgs)
            d_loss_real = criterion(real_output, real_labels)
            
            # 生成图像
            z = torch.randn(batch_size_curr, 100, 1, 1).to(device)
            fake_imgs = G(z)
            fake_output = D(fake_imgs.detach())
            d_loss_fake = criterion(fake_output, fake_labels)
            
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # 训练生成器
            optimizer_G.zero_grad()
            
            fake_output = D(fake_imgs)
            g_loss = criterion(fake_output, real_labels)
            g_loss.backward()
            optimizer_G.step()
            
            # 更新进度条
            loop.set_postfix(D_loss=d_loss.item(), G_loss=g_loss.item())
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    torch.save(G.state_dict(), 'models/dcgan_generator.pth')
    torch.save(D.state_dict(), 'models/dcgan_discriminator.pth')
    print("DCGAN训练完成!")
    
    return G

def generate_images_dcgan(num_images=5000, device='cuda'):
    G = Generator().to(device)
    G.load_state_dict(torch.load('models/dcgan_generator.pth'))
    G.eval()
    
    images = []
    with torch.no_grad():
        for i in range(0, num_images, 100):
            batch_size = min(100, num_images - i)
            z = torch.randn(batch_size, 100, 1, 1).to(device)
            fake_imgs = G(z)
            # 转换到[0, 1]范围
            fake_imgs = (fake_imgs + 1) / 2
            images.append(fake_imgs.cpu())
    
    images = torch.cat(images, dim=0)
    return images

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 训练
    train_dcgan(epochs=50, device=device)
    
    # 生成图像
    images = generate_images_dcgan(num_images=5000, device=device)
    print(f"生成了 {images.size(0)} 张图像")
