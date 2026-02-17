"""
快速测试和运行指南
"""

import sys
import subprocess

def run_command(cmd, description):
    """运行命令并显示结果"""
    print(f"\n{'='*60}")
    print(f"步骤: {description}")
    print(f"命令: {cmd}")
    print('='*60)
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding='utf-8')
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("错误信息:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"执行失败: {e}")
        return False

def main():
    print("""
╔═══════════════════════════════════════════════════════════╗
║            RAG系统 - 快速测试和运行指南                     ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    steps = [
        ("python test_loader.py", "测试1: 检查文档加载器"),
        ("python -c \"from langchain_community.embeddings import HuggingFaceBgeEmbeddings; print('✅ Embedding模块正常')\"", "测试2: 检查Embedding模块"),
        ("python rag_10_lines.py", "测试3: 运行10行RAG代码"),
    ]
    
    for cmd, desc in steps:
        success = run_command(cmd, desc)
        if not success:
            print(f"\n⚠️  {desc} 失败，请检查错误信息")
            choice = input("\n是否继续下一步？(y/n): ")
            if choice.lower() != 'y':
                break
        else:
            print(f"✅ {desc} 成功")
    
    print("\n" + "="*60)
    print("测试完成！")
    print("="*60)

if __name__ == "__main__":
    main()
