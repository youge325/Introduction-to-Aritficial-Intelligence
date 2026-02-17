"""
主实验脚本 - 运行完整的词向量对比实验
"""
import os
import sys
from embedding_loader import EmbeddingLoader
from visualizer import EmbeddingVisualizer
from text_classifier import TextClassifier
from config import INTEREST_WORDS, RESULTS_DIR, PLOTS_DIR
import time


def print_header(text):
    """打印美化的标题"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def main():
    """主函数"""
    print_header("预训练词向量对比实验")
    
    start_time = time.time()
    
    # ============ 第一步: 加载所有词向量模型 ============
    print_header("步骤 1: 加载预训练词向量模型")
    
    loader = EmbeddingLoader()
    
    try:
        # 尝试加载Word2Vec (较大，可能需要时间)
        print("注意: Word2Vec模型较大（约1.5GB），首次下载需要时间...")
        loader.load_word2vec()
        print()
    except Exception as e:
        print(f"Word2Vec加载失败（跳过）: {e}\n")
    
    try:
        # 加载GloVe (相对较小)
        loader.load_glove()
        print()
    except Exception as e:
        print(f"GloVe加载失败（跳过）: {e}\n")
    
    try:
        # 加载BERT
        loader.load_transformer('bert-base-uncased', 'bert')
        print()
    except Exception as e:
        print(f"BERT加载失败（跳过）: {e}\n")
    
    try:
        # 加载RoBERTa (可选)
        loader.load_transformer('roberta-base', 'roberta')
        print()
    except Exception as e:
        print(f"RoBERTa加载失败（跳过）: {e}\n")
    
    # 检查是否至少加载了一个模型
    if not loader.embeddings:
        print("错误: 没有成功加载任何模型！")
        print("建议: 请检查网络连接或手动下载模型")
        return
    
    print(f"✓ 成功加载 {len(loader.embeddings)} 个模型: {list(loader.embeddings.keys())}")
    
    # ============ 第二步: 词向量可视化 ============
    print_header("步骤 2: 词向量空间可视化 (t-SNE)")
    
    visualizer = EmbeddingVisualizer(loader)
    
    print(f"将要可视化的词: {INTEREST_WORDS}")
    print()
    
    try:
        # 生成t-SNE可视化
        visualizer.visualize_all_interest_words(INTEREST_WORDS)
        print("✓ 可视化完成")
    except Exception as e:
        print(f"可视化失败: {e}")
    
    # ============ 第三步: 下游任务评估 ============
    print_header("步骤 3: 文本分类任务评估")
    
    classifier = TextClassifier(loader)
    
    print("正在加载情感分类数据集...")
    try:
        # 使用较小的样本数以加快实验
        df = classifier.load_dataset('imdb', max_samples=1000)
    except Exception as e:
        print(f"加载数据集失败，使用示例数据: {e}")
        df = classifier.load_dataset('imdb', max_samples=None)
    
    print("\n开始训练和评估...")
    try:
        results = classifier.run_experiments(df)
        
        # 保存结果
        results_df = classifier.save_results_to_csv()
        
        print("\n" + "="*70)
        print("  实验结果汇总")
        print("="*70)
        print(results_df.to_string(index=False))
        print()
        
    except Exception as e:
        print(f"分类任务失败: {e}")
        import traceback
        traceback.print_exc()
    
    # ============ 实验完成 ============
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print_header("实验完成!")
    print(f"总耗时: {elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)")
    print(f"\n结果文件保存在:")
    print(f"  - 图表: {PLOTS_DIR}")
    print(f"  - 数据: {RESULTS_DIR}")
    print("\n请查看生成的图表和CSV文件了解详细结果。")
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n实验被用户中断")
    except Exception as e:
        print(f"\n\n发生错误: {e}")
        import traceback
        traceback.print_exc()
