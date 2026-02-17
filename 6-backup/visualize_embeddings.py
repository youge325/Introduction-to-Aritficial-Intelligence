"""
词向量可视化：使用 t-SNE 降维并可视化词向量
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from embeddings_loader import get_embedding_loader
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def visualize_word_embeddings(embedding_type: str, words: list, output_dir: str = 'results'):
    """
    可视化词向量
    
    Args:
        embedding_type: 词向量类型
        words: 要可视化的词列表
        output_dir: 输出目录
    """
    print(f"\n正在为 {embedding_type} 生成可视化...")
    
    # 加载词向量
    loader = get_embedding_loader(embedding_type)
    
    # 获取词向量
    vectors = []
    valid_words = []
    
    for word in words:
        vec = loader.get_word_vector(word)
        # 检查是否为零向量
        if np.any(vec != 0):
            vectors.append(vec)
            valid_words.append(word)
    
    if len(vectors) < 2:
        print(f"  警告: {embedding_type} 中有效词汇太少，跳过可视化")
        return None
    
    vectors = np.array(vectors)
    print(f"  有效词汇数: {len(valid_words)}/{len(words)}")
    
    # 使用 t-SNE 降维
    print(f"  正在进行 t-SNE 降维...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(vectors)-1))
    vectors_2d = tsne.fit_transform(vectors)
    
    # 绘图
    plt.figure(figsize=(12, 10))
    
    # 根据词性分组（简单分类）
    positive_words = ['good', 'great', 'excellent', 'wonderful', 'amazing', 
                     'fantastic', 'love', 'happy', 'joy', 'beautiful']
    negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 
                     'sad', 'angry', 'ugly', 'worst', 'disgusting']
    
    colors = []
    for word in valid_words:
        if word in positive_words:
            colors.append('green')
        elif word in negative_words:
            colors.append('red')
        else:
            colors.append('blue')
    
    # 绘制散点图
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], c=colors, s=200, alpha=0.6, edgecolors='black')
    
    # 标注词汇
    for i, word in enumerate(valid_words):
        plt.annotate(word, 
                    xy=(vectors_2d[i, 0], vectors_2d[i, 1]),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=12,
                    weight='bold')
    
    plt.title(f'{embedding_type} 词向量 t-SNE 可视化', fontsize=16, weight='bold')
    plt.xlabel('t-SNE 维度 1', fontsize=12)
    plt.ylabel('t-SNE 维度 2', fontsize=12)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.6, label='积极情感词'),
        Patch(facecolor='red', alpha=0.6, label='消极情感词'),
        Patch(facecolor='blue', alpha=0.6, label='其他词汇')
    ]
    plt.legend(handles=legend_elements, loc='best', fontsize=10)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'tsne_{embedding_type.replace("-", "_")}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存: {output_path}")
    plt.close()
    
    return vectors_2d, valid_words


def compare_embeddings_visualization(embedding_types: list, words: list, output_dir: str = 'results'):
    """
    比较多种词向量的可视化
    
    Args:
        embedding_types: 词向量类型列表
        words: 要可视化的词列表
        output_dir: 输出目录
    """
    print("\n" + "=" * 60)
    print("生成词向量 t-SNE 可视化对比")
    print("=" * 60)
    
    n_embeddings = len(embedding_types)
    fig, axes = plt.subplots(2, (n_embeddings + 1) // 2, figsize=(18, 12))
    axes = axes.flatten() if n_embeddings > 1 else [axes]
    
    for idx, embedding_type in enumerate(embedding_types):
        print(f"\n处理 {embedding_type}...")
        ax = axes[idx]
        
        try:
            # 加载词向量
            loader = get_embedding_loader(embedding_type)
            
            # 获取词向量
            vectors = []
            valid_words = []
            
            for word in words:
                vec = loader.get_word_vector(word)
                if np.any(vec != 0):
                    vectors.append(vec)
                    valid_words.append(word)
            
            if len(vectors) < 2:
                ax.text(0.5, 0.5, f'{embedding_type}\n数据不足', 
                       ha='center', va='center', fontsize=12)
                ax.axis('off')
                continue
            
            vectors = np.array(vectors)
            print(f"  有效词汇: {len(valid_words)}/{len(words)}")
            
            # t-SNE 降维
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(vectors)-1))
            vectors_2d = tsne.fit_transform(vectors)
            
            # 分类颜色
            positive_words = ['good', 'great', 'excellent', 'wonderful', 'amazing', 
                            'fantastic', 'love', 'happy', 'joy', 'beautiful']
            negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 
                            'sad', 'angry', 'ugly', 'worst', 'disgusting']
            
            colors = []
            for word in valid_words:
                if word in positive_words:
                    colors.append('green')
                elif word in negative_words:
                    colors.append('red')
                else:
                    colors.append('blue')
            
            # 绘制
            ax.scatter(vectors_2d[:, 0], vectors_2d[:, 1], 
                      c=colors, s=100, alpha=0.6, edgecolors='black')
            
            for i, word in enumerate(valid_words):
                ax.annotate(word, 
                           xy=(vectors_2d[i, 0], vectors_2d[i, 1]),
                           xytext=(3, 3),
                           textcoords='offset points',
                           fontsize=9)
            
            ax.set_title(f'{embedding_type}', fontsize=14, weight='bold')
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"  错误: {e}")
            ax.text(0.5, 0.5, f'{embedding_type}\n加载失败', 
                   ha='center', va='center', fontsize=12)
            ax.axis('off')
    
    # 隐藏多余的子图
    for idx in range(len(embedding_types), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('不同词向量的 t-SNE 可视化对比', fontsize=16, weight='bold', y=0.995)
    plt.tight_layout()
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'tsne_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n对比图已保存: {output_path}")
    plt.close()


def main():
    """主函数"""
    print("=" * 60)
    print("词向量可视化工具")
    print("=" * 60)
    
    # 选择感兴趣的词汇（情感相关）
    words = [
        # 积极情感
        'good', 'great', 'excellent', 'wonderful', 'amazing',
        'fantastic', 'love', 'happy', 'joy', 'beautiful',
        # 消极情感
        'bad', 'terrible', 'awful', 'horrible', 'hate',
        'sad', 'angry', 'ugly', 'worst', 'disgusting',
        # 中性词
        'movie', 'film', 'actor', 'story', 'plot',
    ]
    
    print(f"\n可视化词汇列表 ({len(words)} 个):")
    print(words)
    
    # 要比较的词向量类型
    embedding_types = [
        'glove-100',
        'word2vec',
    ]
    
    # 单独可视化每种词向量
    print("\n" + "=" * 60)
    print("单独可视化")
    print("=" * 60)
    
    for emb_type in embedding_types:
        try:
            visualize_word_embeddings(emb_type, words)
        except Exception as e:
            print(f"  {emb_type} 可视化失败: {e}")
    
    # 对比可视化
    try:
        compare_embeddings_visualization(embedding_types, words)
    except Exception as e:
        print(f"对比可视化失败: {e}")
    
    print("\n" + "=" * 60)
    print("可视化完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
