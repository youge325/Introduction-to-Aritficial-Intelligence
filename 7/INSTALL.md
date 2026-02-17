# 深度强化学习算法对比实验 - 完整安装指南

## 系统要求

### 最低配置
- **操作系统**: Windows 10/11, Linux, macOS
- **Python**: 3.8+
- **内存**: 4GB RAM
- **存储**: 2GB 可用空间
- **处理器**: 双核CPU

### 推荐配置
- **内存**: 8GB+ RAM
- **GPU**: NVIDIA GPU (支持CUDA)
- **存储**: 5GB+ SSD

## 安装步骤

### 1. 安装Python

确保已安装Python 3.8或更高版本：

```bash
python --version
```

如果未安装，请从 [python.org](https://www.python.org/downloads/) 下载安装。

### 2. 创建虚拟环境（推荐）

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. 安装依赖包

```bash
pip install -r requirements.txt
```

如果遇到网络问题，可使用国内镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 4. 验证安装

```bash
python test_setup.py
```

应该看到所有测试通过的提示。

## 常见安装问题

### 问题1: gymnasium安装失败

**解决方案:**
```bash
# 安装完整版本
pip install gymnasium[all]

# 如果还是失败，分别安装
pip install gymnasium
pip install box2d-py
```

### 问题2: PyTorch安装

**CPU版本:**
```bash
pip install torch torchvision torchaudio
```

**GPU版本 (CUDA 11.8):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

访问 [PyTorch官网](https://pytorch.org/get-started/locally/) 获取适合你系统的安装命令。

### 问题3: Box2D安装失败 (Windows)

**解决方案:**
1. 从 [这里](https://www.lfd.uci.edu/~gohlke/pythonlibs/#box2d) 下载预编译的wheel文件
2. 安装下载的文件:
```bash
pip install box2d_py‑2.3.10‑cp39‑cp39‑win_amd64.whl
```

### 问题4: CUDA相关错误

如果没有NVIDIA GPU，使用CPU模式：
```bash
python train.py --device cpu
```

## 开始使用

### 快速验证

运行5分钟演示：
```bash
python demo.py
```

### 完整实验

运行自动化脚本：
```bash
python quick_start.py
```

或手动训练：
```bash
python train.py --algo dqn --env CartPole-v1
```

## 更新项目

```bash
git pull origin main
pip install -r requirements.txt --upgrade
```

## 卸载

```bash
# 退出虚拟环境
deactivate

# 删除虚拟环境
rm -rf venv  # Linux/macOS
rmdir /s venv  # Windows
```

## 获取帮助

1. 查看文档: `USAGE.md`, `QUICK_REFERENCE.md`
2. 运行测试: `python test_setup.py`
3. 查看示例: `python demo.py`

---

**安装完成后，请参考 README.md 开始实验！**
