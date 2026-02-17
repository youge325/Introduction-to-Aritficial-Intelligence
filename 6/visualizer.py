"""
词向量可视化 - 使用t-SNE对词向量进行降维和可视化
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from typing import List, Dict
import os
from config import INTEREST_WORDS, TSNE_PERPLEXITY, TSNE_N_ITER, PLOTS_DIR

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


class EmbeddingVisualizer:
    """词向量可视化工具"""
    
    def __init__(self, embedding_loader):
        self.loader = embedding_loader
        
    def visualize_words(self, words: List[str], model_types: List[str], 
                       save_path: str = None):
        """
        可视化多个模型中指定词的空间分布
        
        Args:
            words: 要可视化的词列表
            model_types: 要使用的模型类型列表
            save_path: 保存图片的路径
        """
        n_models = len(model_types)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, model_type in enumerate(model_types):
            ax = axes[idx]
            
            # 收集词向量
            embeddings = []
            valid_words = []
            
            for word in words:
                emb = self.loader.get_word_embedding(word, model_type)
                if emb is not None:
                    embeddings.append(emb)
                    valid_words.append(word)
            
            if len(embeddings) < 2:
                ax.text(0.5, 0.5, f'数据不足\n({model_type})', 
                       ha='center', va='center', fontsize=14)
                ax.set_title(f'{model_type.upper()}')
                continue
            
            # 使用t-SNE降维到2D
            embeddings_array = np.array(embeddings)
            
            # 根据数据量调整perplexity
            perplexity = min(TSNE_PERPLEXITY, len(embeddings) - 1)
            
            tsne = TSNE(n_components=2, random_state=42, 
                       perplexity=perplexity, n_iter=TSNE_N_ITER)
            embeddings_2d = tsne.fit_transform(embeddings_array)
            
            # 绘制散点图
            scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                               c=range(len(valid_words)), cmap='tab20', 
                               s=100, alpha=0.7)
            
            # 添加词标签
            for i, word in enumerate(valid_words):
                ax.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                          fontsize=9, alpha=0.8)
            
            ax.set_title(f'{model_type.upper()} - t-SNE可视化', fontsize=14, fontweight='bold')
            ax.set_xlabel('t-SNE维度1', fontsize=11)
            ax.set_ylabel('t-SNE维度2', fontsize=11)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存至: {save_path}")
        
        plt.show()
        
    def compare_word_similarities(self, word_pairs: List[tuple[str, str]], 
                                 model_types: List[str], save_path: str = None):
        """
        比较不同模型中词对的相似度
        
        Args:
            word_pairs: 词对列表 [(word1, word2), ...]
            model_types: 模型类型列表
            save_path: 保存路径
        """
        results = {model_type: [] for model_type in model_types}
        pair_labels = []
        
        for word1, word2 in word_pairs:
            pair_labels.append(f"{word1}-{word2}")
            
            for model_type in model_types:
                emb1 = self.loader.get_word_embedding(word1, model_type)
                emb2 = self.loader.get_word_embedding(word2, model_type)
                
                if emb1 is not None and emb2 is not None:
                    # 计算余弦相似度
                    similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                    results[model_type].append(similarity)
                else:
                    results[model_type].append(0)
        
        # 绘制热图
        data = np.array([results[mt] for mt in model_types])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(data, annot=True, fmt='.3f', cmap='RdYlGn', 
                   xticklabels=pair_labels, yticklabels=model_types,
                   cbar_kws={'label': '余弦相似度'}, ax=ax, vmin=0, vmax=1)
        
        ax.set_title('不同词向量模型的词对相似度比较', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('词对', fontsize=12)
        ax.set_ylabel('模型', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"相似度图已保存至: {save_path}")
        
        plt.show()
        
        return results
    
    def visualize_all_interest_words(self, words: List[str] = None):
        """可视化所有感兴趣的词"""
        if words is None:
            words = INTEREST_WORDS
        
        model_types = []
        for model_type in ['word2vec', 'glove', 'bert', 'roberta']:
            if model_type in self.loader.embeddings:
                model_types.append(model_type)
        
        if not model_types:
            print("错误: 没有加载任何模型!")
            return
        
        save_path = os.path.join(PLOTS_DIR, 'tsne_visualization.png')
        self.visualize_words(words, model_types, save_path)
        
        # 词对相似度比较
        word_pairs = [
            ('good', 'bad'),
            ('love', 'hate'),
            ('happy', 'sad'),
            ('excellent', 'terrible'),
            ('beautiful', 'ugly'),
            ('wonderful', 'awful'),
        ]
        
        save_path = os.path.join(PLOTS_DIR, 'similarity_comparison.png')
        similarities = self.compare_word_similarities(word_pairs, model_types, save_path)
        
        return similarities


if __name__ == "__main__":
    from embedding_loader import EmbeddingLoader
    
    # 加载模型
    loader = EmbeddingLoader()
    loader.load_all_models()
    
    # 创建可视化器
    visualizer = EmbeddingVisualizer(loader)
    
    # 可视化
    visualizer.visualize_all_interest_words()
