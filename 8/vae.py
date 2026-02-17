import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os

# VAE编码器
class Encoder(nn.Module):
    def __init__(self, latent_dim=20):
        super(Encoder, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1),  # 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),  # 7x7
            nn.ReLU(),
        )
        
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)
    
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

# VAE解码器
class Decoder(nn.Module):
    def __init__(self, latent_dim=20):
        super(Decoder, self).__init__()
        
        self.fc = nn.Linear(latent_dim, 64 * 7 * 7)
        
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),  # 28x28
            nn.Sigmoid()
        )
    
    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 64, 7, 7)
        x = self.deconv(x)
        return x

# VAE模型
class VAE(nn.Module):
    def __init__(self, latent_dim=20, beta=1.0):
        super(VAE, self).__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.beta = beta
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    def loss_function(self, recon, x, mu, logvar):
        # 重构损失
        recon_loss = nn.functional.binary_cross_entropy(recon, x, reduction='sum')
        
        # KL散度
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return recon_loss + self.beta * kld

def train_vae(epochs=50, batch_size=128, lr=0.001, latent_dim=20, beta=1.0, device='cuda'):
    # 数据加载
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # 模型初始化
    model = VAE(latent_dim=latent_dim, beta=beta).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练
    print(f"开始训练VAE (beta={beta})...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch_idx, (data, _) in enumerate(loop):
            data = data.to(device)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(data)
            loss = model.loss_function(recon, data, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
            
            loop.set_postfix(loss=loss.item() / len(data))
        
        avg_loss = train_loss / len(train_loader.dataset)
        print(f'Epoch {epoch+1}, Average Loss: {avg_loss:.4f}')
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/vae_model.pth')
    print("VAE训练完成!")
    
    return model

def generate_images_vae(num_images=5000, latent_dim=20, device='cuda'):
    model = VAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load('models/vae_model.pth'))
    model.eval()
    
    images = []
    with torch.no_grad():
        for i in range(0, num_images, 100):
            batch_size = min(100, num_images - i)
            z = torch.randn(batch_size, latent_dim).to(device)
            fake_imgs = model.decoder(z)
            images.append(fake_imgs.cpu())
    
    images = torch.cat(images, dim=0)
    return images

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 训练
    train_vae(epochs=50, latent_dim=20, beta=1.0, device=device)
    
    # 生成图像
    images = generate_images_vae(num_images=5000, latent_dim=20, device=device)
    print(f"生成了 {images.size(0)} 张图像")
