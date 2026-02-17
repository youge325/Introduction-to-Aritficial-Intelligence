"""
主运行脚本：自动执行完整的实验流程
"""

import os
import sys
from datetime import datetime


def print_header(title: str):
    """打印标题"""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70 + "\n")


def run_experiment():
    """运行完整实验"""
    
    print_header("预训练词向量比较实验")
    print(f"实验开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 步骤 1: 下载词向量
    print_header("步骤 1/4: 下载预训练词向量")
    print("提示: 如果下载失败，请参考 download_embeddings.py 中的说明手动下载")
    try:
        import download_embeddings
        download_embeddings.main()
    except Exception as e:
        print(f"警告: {e}")
        print("继续执行后续步骤...\n")
    
    input("\n按 Enter 继续到下一步...")
    
    # 步骤 2: 词向量可视化
    print_header("步骤 2/4: 词向量可视化 (t-SNE)")
    try:
        import visualize_embeddings
        visualize_embeddings.main()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        print("可视化失败，继续执行后续步骤...\n")
    
    input("\n按 Enter 继续到下一步...")
    
    # 步骤 3: 情感分类实验
    print_header("步骤 3/4: 情感分类实验")
    print("这可能需要几分钟时间...")
    try:
        import sentiment_classification
        sentiment_classification.main()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        print("分类实验失败，继续执行后续步骤...\n")
    
    input("\n按 Enter 继续到下一步...")
    
    # 步骤 4: 结果对比
    print_header("步骤 4/4: 结果对比和可视化")
    try:
        import compare_results
        compare_results.main()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    
    # 完成
    print_header("实验完成！")
    print(f"实验结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print("生成的文件:")
    print("  - results/tsne_*.png              (词向量可视化)")
    print("  - results/tsne_comparison.png     (词向量对比可视化)")
    print("  - results/sentiment_classification_results.csv  (分类结果)")
    print("  - results/performance_comparison.png  (性能对比图)")
    print("  - results/metrics_heatmap.png     (指标热力图)")
    print("  - results/performance_radar.png   (雷达图)")
    print("  - results/summary_report.txt      (汇总报告)")
    
    print("\n接下来可以:")
    print("  1. 查看 results/ 目录中的所有结果")
    print("  2. 根据结果编写实验报告")
    print("  3. 调整参数重新运行实验")


def run_quick_test():
    """快速测试（使用小数据集）"""
    print_header("快速测试模式")
    print("使用小数据集进行快速测试...\n")
    
    # 测试词向量加载
    print("测试 1: 词向量加载")
    try:
        import embeddings_loader
        embeddings_loader.test_embeddings()
        print("✓ 词向量加载测试通过\n")
    except Exception as e:
        print(f"✗ 词向量加载测试失败: {e}\n")
    
    # 测试可视化
    print("测试 2: 可视化功能")
    try:
        from visualize_embeddings import visualize_word_embeddings
        test_words = ['good', 'bad', 'happy', 'sad', 'movie']
        visualize_word_embeddings('glove-100', test_words)
        print("✓ 可视化测试通过\n")
    except Exception as e:
        print(f"✗ 可视化测试失败: {e}\n")
    
    print("快速测试完成！")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" 预训练词向量比较实验")
    print("=" * 70)
    print("\n选择运行模式:")
    print("  1. 完整实验 (推荐)")
    print("  2. 快速测试")
    print("  3. 仅下载词向量")
    print("  4. 仅运行可视化")
    print("  5. 仅运行分类实验")
    print("  6. 仅生成结果对比")
    print("  0. 退出")
    
    choice = input("\n请输入选项 (0-6): ").strip()
    
    if choice == '1':
        run_experiment()
    elif choice == '2':
        run_quick_test()
    elif choice == '3':
        import download_embeddings
        download_embeddings.main()
    elif choice == '4':
        import visualize_embeddings
        visualize_embeddings.main()
    elif choice == '5':
        import sentiment_classification
        sentiment_classification.main()
    elif choice == '6':
        import compare_results
        compare_results.main()
    elif choice == '0':
        print("退出程序")
        return
    else:
        print("无效选项")
        return
    
    print("\n程序结束")


if __name__ == '__main__':
    main()
