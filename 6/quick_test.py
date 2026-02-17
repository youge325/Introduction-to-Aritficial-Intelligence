"""
快速测试脚本 - 使用较小的模型和数据集快速验证代码
适合在资源受限的环境中测试
"""
from embedding_loader import EmbeddingLoader
from visualizer import EmbeddingVisualizer
from text_classifier import TextClassifier
import warnings
warnings.filterwarnings('ignore')


def quick_test():
    """快速测试所有功能"""
    print("="*70)
    print("  快速测试模式 - 使用小型模型和少量数据")
    print("="*70)
    
    # 1. 加载较小的模型
    print("\n[1/3] 加载词向量模型...")
    loader = EmbeddingLoader()
    
    # 只加载GloVe（相对较小且快速）
    print("  → 加载 GloVe (100维)...")
    loader.load_glove('glove-wiki-gigaword-100')
    
    # 可选：如果你想测试BERT，取消下面的注释
    # print("  → 加载 BERT...")
    # loader.load_transformer('bert-base-uncased', 'bert')
    
    if not loader.embeddings:
        print("❌ 没有加载任何模型！")
        return
    
    print(f"✓ 成功加载 {len(loader.embeddings)} 个模型")
    
    # 2. 快速可视化测试
    print("\n[2/3] 测试可视化功能...")
    visualizer = EmbeddingVisualizer(loader)
    
    # 使用较少的词进行测试
    test_words = ['good', 'bad', 'love', 'hate', 'happy', 'sad']
    print(f"  → 可视化词汇: {test_words}")
    
    try:
        model_types = list(loader.embeddings.keys())
        visualizer.visualize_words(test_words, model_types)
        print("✓ 可视化完成")
    except Exception as e:
        print(f"❌ 可视化失败: {e}")
    
    # 3. 快速分类测试
    print("\n[3/3] 测试文本分类...")
    classifier = TextClassifier(loader)
    
    # 使用非常少的样本进行快速测试
    print("  → 使用示例数据集（200个样本）")
    df = classifier.load_dataset('imdb', max_samples=200)
    
    try:
        print("  → 开始训练...")
        results = classifier.run_experiments(df)
        print("\n✓ 分类测试完成")
        
        # 显示结果
        print("\n" + "="*70)
        print("  快速测试结果")
        print("="*70)
        for model_name, result in results.items():
            print(f"{model_name.upper():12s} - Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}")
        print("="*70)
        
    except Exception as e:
        print(f"❌ 分类测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("  快速测试完成！")
    print("  如果一切正常，可以运行 'python main.py' 进行完整实验")
    print("="*70)


if __name__ == "__main__":
    try:
        quick_test()
    except KeyboardInterrupt:
        print("\n\n测试被中断")
    except Exception as e:
        print(f"\n\n发生错误: {e}")
        import traceback
        traceback.print_exc()
