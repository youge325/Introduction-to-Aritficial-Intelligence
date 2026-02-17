"""
环境检查脚本
检查Python版本、依赖包、目录结构等
"""
import sys
import os
import subprocess


def check_python_version():
    """检查Python版本"""
    print("="*50)
    print("检查Python版本...")
    print("="*50)
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    print(f"✓ Python版本: {version_str}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("✗ 错误: 需要Python 3.7或更高版本")
        return False
    
    print("✓ Python版本满足要求 (>= 3.7)")
    return True


def check_packages():
    """检查必需的包"""
    print("\n" + "="*50)
    print("检查依赖包...")
    print("="*50)
    
    required_packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'PIL': 'Pillow',
        'yaml': 'PyYAML',
        'tqdm': 'tqdm'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name:15} - 已安装")
        except ImportError:
            print(f"✗ {name:15} - 未安装")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n缺少的包: {', '.join(missing_packages)}")
        print("\n安装命令:")
        print("pip install -r requirements.txt")
        return False
    
    print("\n✓ 所有必需的包都已安装")
    return True


def check_directories():
    """检查目录结构"""
    print("\n" + "="*50)
    print("检查目录结构...")
    print("="*50)
    
    required_dirs = [
        'data',
        'utils',
        'train',
        'evaluate',
        'visualization',
        'results',
        'results/checkpoints',
        'results/logs',
        'results/metrics',
        'results/visualizations'
    ]
    
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path:30} - 存在")
        else:
            print(f"✗ {dir_path:30} - 不存在")
            all_exist = False
            # 创建目录
            os.makedirs(dir_path, exist_ok=True)
            print(f"  → 已自动创建")
    
    if all_exist:
        print("\n✓ 目录结构完整")
    else:
        print("\n→ 已自动创建缺失的目录")
    
    return True


def check_files():
    """检查必需的文件"""
    print("\n" + "="*50)
    print("检查关键文件...")
    print("="*50)
    
    required_files = [
        'config.yaml',
        'requirements.txt',
        'quick_demo.py',
        'utils/common.py',
        'utils/metrics.py',
        'utils/dataset.py',
        'evaluate/evaluate_all.py',
        'visualization/plot_comparison.py',
        'visualization/generate_report.py'
    ]
    
    all_exist = True
    
    for file_path in required_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"✓ {file_path:40} - 存在 ({size:,} bytes)")
        else:
            print(f"✗ {file_path:40} - 不存在")
            all_exist = False
    
    if all_exist:
        print("\n✓ 所有关键文件都存在")
    else:
        print("\n✗ 部分文件缺失，请检查项目完整性")
    
    return all_exist


def check_gpu():
    """检查GPU可用性"""
    print("\n" + "="*50)
    print("检查GPU...")
    print("="*50)
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ GPU可用")
            print(f"  设备数量: {gpu_count}")
            print(f"  设备名称: {gpu_name}")
            print(f"  CUDA版本: {torch.version.cuda}")
            return True
        else:
            print("✗ 未检测到GPU")
            print("  → 可以使用CPU运行（速度较慢）")
            print("  → 或使用快速演示模式: python quick_demo.py")
            return False
    except ImportError:
        print("✗ PyTorch未安装，无法检查GPU")
        return False


def print_summary():
    """打印总结"""
    print("\n" + "="*50)
    print("环境检查完成")
    print("="*50)
    
    print("\n接下来可以:")
    print("\n  选项1: 快速演示（推荐，无需GPU）")
    print("    → python quick_demo.py")
    print("\n  选项2: 下载数据集并训练")
    print("    → python data/download_data.py --dataset bccd")
    print("    → python train/train_faster_rcnn.py")
    print("\n  选项3: 查看详细指南")
    print("    → 阅读 QUICKSTART.md")


def main():
    """主函数"""
    print("\n" + "="*60)
    print(" "*15 + "环境检查工具")
    print("="*60)
    
    checks = []
    
    # 检查Python版本
    checks.append(("Python版本", check_python_version()))
    
    # 检查依赖包
    checks.append(("依赖包", check_packages()))
    
    # 检查目录
    checks.append(("目录结构", check_directories()))
    
    # 检查文件
    checks.append(("关键文件", check_files()))
    
    # 检查GPU
    gpu_available = check_gpu()
    
    # 打印总结
    print_summary()
    
    # 显示检查结果
    print("\n" + "="*50)
    print("检查结果汇总")
    print("="*50)
    
    for name, result in checks:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name:15} : {status}")
    
    print(f"{'GPU':15} : {'✓ 可用' if gpu_available else '✗ 不可用（可选）'}")
    
    # 判断是否可以运行
    all_passed = all(result for _, result in checks)
    
    if all_passed:
        print("\n" + "="*50)
        print("✓ 环境检查通过！可以开始实验了")
        print("="*50)
        
    else:
        print("\n" + "="*50)
        print("✗ 部分检查未通过，请先解决上述问题")
        print("="*50)
        print("\n建议:")
        print("1. 安装依赖: pip install -r requirements.txt")
        print("2. 检查项目文件是否完整")
        print("3. 重新运行此脚本")


if __name__ == '__main__':
    main()
