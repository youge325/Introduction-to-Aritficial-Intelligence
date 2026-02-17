"""
修复包版本兼容性问题
"""

import subprocess
import sys
import os


def run_command(command, description):
    """运行命令并显示结果"""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, encoding='utf-8')
        if result.returncode == 0:
            print("✓ 成功")
            if result.stdout:
                print(result.stdout)
        else:
            print("✗ 失败")
            print("错误信息:")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"✗ 异常: {e}")
        return False
    return True


def fix_package_versions():
    """修复包版本兼容性"""
    print("=" * 60)
    print("修复 sentence-transformers 和 transformers 版本兼容性")
    print("=" * 60)

    # 步骤 1: 卸载可能有问题的包
    print("\n步骤 1: 卸载可能有问题的包")
    run_command("pip uninstall -y sentence-transformers", "卸载 sentence-transformers")
    run_command("pip uninstall -y transformers", "卸载 transformers")

    # 步骤 2: 安装兼容版本
    print("\n步骤 2: 安装兼容版本的包")
    success = run_command(
        "pip install 'transformers>=4.21.0,<4.30.0' sentence-transformers",
        "安装兼容版本的 transformers 和 sentence-transformers"
    )

    if success:
        print("\n" + "=" * 60)
        print("✓ 修复完成！")
        print("现在可以运行实验了。")
        print("=" * 60)

        # 测试导入
        print("\n测试导入...")
        try:
            from sentence_transformers import SentenceTransformer
            print("✓ sentence-transformers 导入成功")
        except ImportError as e:
            print(f"✗ sentence-transformers 导入失败: {e}")
            return False

        try:
            from transformers import Trainer
            print("✓ transformers.Trainer 导入成功")
        except ImportError as e:
            print(f"✗ transformers.Trainer 导入失败: {e}")
            return False

        return True
    else:
        print("\n" + "=" * 60)
        print("✗ 修复失败")
        print("请手动执行以下命令:")
        print("pip uninstall sentence-transformers transformers")
        print("pip install 'transformers>=4.21.0,<4.30.0' sentence-transformers")
        print("=" * 60)
        return False


def main():
    """主函数"""
    print("此脚本将修复 sentence-transformers 和 transformers 的版本兼容性问题")
    print("这通常是因为安装的包版本不匹配导致的 ImportError")

    choice = input("\n是否继续？(y/N): ").strip().lower()
    if choice == 'y':
        success = fix_package_versions()
        if success:
            print("\n现在可以运行 python main.py 来测试实验")
        else:
            print("\n请检查上面的错误信息并手动修复")
    else:
        print("取消操作")


if __name__ == '__main__':
    main()
