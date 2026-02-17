# MNIST生成模型大比拼

本项目实现了三种生成模型在MNIST数据集上的训练和评估:
- **DCGAN** (Deep Convolutional GAN)
- **VAE** (Variational Autoencoder)  
- **DDPM** (Denoising Diffusion Probabilistic Model)

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 依赖包说明

- `torch>=2.0.0`: PyTorch深度学习框架
- `torchvision>=0.15.0`: 计算机视觉工具包
- `numpy>=1.24.0`: 数值计算
- `matplotlib>=3.7.0`: 可视化
- `scipy>=1.10.0`: 科学计算(用于FID计算)
- `pillow>=9.5.0`: 图像处理
- `tqdm>=4.65.0`: 进度条

## 项目结构

```
第八次实验/
├── main.py              # 主运行脚本
├── dcgan.py             # DCGAN实现
├── vae.py               # VAE实现
├── ddpm.py              # DDPM实现
├── fid_calculator.py    # FID计算工具
├── requirements.txt     # 依赖包列表
├── models/             # 保存训练好的模型
├── results/            # 保存生成图像和评估结果
└── data/               # MNIST数据集(自动下载)
```

## 使用方法

### 方式1: 运行完整实验(推荐)

```bash
python main.py
```

这将依次:
1. 训练三种模型(如果模型文件不存在)
2. 每种模型生成5000张图像
3. 计算FID分数
4. 生成可视化结果和对比图

### 方式2: 单独运行各模型

**训练和测试DCGAN:**
```bash
python dcgan.py
```

**训练和测试VAE:**
```bash
python vae.py
```

**训练和测试DDPM:**
```bash
python ddpm.py
```

## 模型说明

### DCGAN
- **生成器**: 使用转置卷积进行上采样
- **判别器**: 卷积网络进行图像真伪判别
- **训练epochs**: 50
- **学习率**: 0.0002
- **潜在维度**: 100

### VAE
- **编码器**: 将图像编码为潜在分布(均值和方差)
- **解码器**: 从潜在空间采样并重构图像
- **训练epochs**: 50
- **学习率**: 0.001
- **潜在维度**: 20
- **β参数**: 1.0

### DDPM
- **扩散步数**: T=1000
- **噪声schedule**: 线性(0.0001 → 0.02)
- **训练epochs**: 30
- **学习率**: 0.0001
- **网络**: UNet with时间嵌入

## FID评估

FID (Fréchet Inception Distance) 是衡量生成图像质量的重要指标:
- 使用预训练的InceptionV3提取特征
- 比较真实图像和生成图像的特征分布
- **分数越低越好**

## 输出结果

运行完成后,`results/`目录将包含:

1. **生成样本可视化**:
   - `dcgan_samples.png` - DCGAN生成的25张样本
   - `vae_samples.png` - VAE生成的25张样本
   - `ddpm_samples.png` - DDPM生成的25张样本

2. **FID对比图**:
   - `fid_comparison.png` - 三种模型FID分数柱状图

3. **文本结果**:
   - `results.txt` - 包含FID分数和详细分析

## 预期训练时间

使用GPU (如RTX 3060):
- DCGAN: ~15-20分钟
- VAE: ~10-15分钟  
- DDPM: ~30-40分钟

使用CPU:
- 时间会显著增加(约10倍以上)

## 注意事项

1. **GPU推荐**: 建议使用GPU训练,CPU会非常慢
2. **内存需求**: 至少需要4GB显存
3. **断点续训**: 如果已有模型文件,会自动跳过训练
4. **重新训练**: 删除`models/`目录下的模型文件即可

## 常见问题

**Q: CUDA out of memory错误?**
A: 减小batch_size,如改为64或32

**Q: FID计算很慢?**
A: 这是正常的,InceptionV3特征提取需要时间

**Q: 想重新训练某个模型?**
A: 删除对应的模型文件,如`models/dcgan_generator.pth`

## 参考文献

- DCGAN: Radford et al. "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks" (2015)
- VAE: Kingma & Welling. "Auto-Encoding Variational Bayes" (2013)
- DDPM: Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
- FID: Heusel et al. "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (2017)
