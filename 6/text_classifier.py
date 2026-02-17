"""
文本分类任务 - 使用不同词向量进行情感分类
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from datasets import load_dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import RANDOM_SEED, TEST_SIZE, RESULTS_DIR, PLOTS_DIR
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


class TextClassifier:
    """文本分类器 - 使用不同词向量"""
    
    def __init__(self, embedding_loader):
        self.loader = embedding_loader
        self.results = {}
        
    def load_dataset(self, dataset_name='imdb', max_samples=2000):
        """
        加载数据集
        
        Args:
            dataset_name: 数据集名称
            max_samples: 最大样本数（为了加快实验速度）
        """
        print(f"正在加载数据集: {dataset_name}...")
        
        try:
            # 加载IMDB情感分类数据集
            dataset = load_dataset(dataset_name, split='train')
            
            # 采样以加快实验
            if max_samples and len(dataset) > max_samples:
                indices = np.random.RandomState(RANDOM_SEED).choice(
                    len(dataset), max_samples, replace=False
                )
                dataset = dataset.select(indices)
            
            # 转换为DataFrame
            texts = [item['text'] for item in dataset]
            labels = [item['label'] for item in dataset]
            
            df = pd.DataFrame({'text': texts, 'label': labels})
            
            print(f"数据集加载完成! 样本数: {len(df)}")
            print(f"标签分布:\n{df['label'].value_counts()}")
            
            return df
        
        except Exception as e:
            print(f"加载数据集失败: {e}")
            print("使用备用示例数据...")
            
            # 创建简单的示例数据
            texts = [
                "This movie is excellent and wonderful!",
                "I love this film, it's amazing!",
                "Great movie, highly recommended!",
                "This is the best movie I've ever seen.",
                "Absolutely fantastic and beautiful!",
                "Terrible movie, waste of time.",
                "I hate this film, it's awful.",
                "Poor quality, very disappointing.",
                "This is the worst movie ever.",
                "Horrible and boring, don't watch it.",
            ] * 20  # 重复以获得更多样本
            
            labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0] * 20
            
            df = pd.DataFrame({'text': texts, 'label': labels})
            return df
    
    def prepare_features(self, texts, model_type):
        """
        使用指定模型准备特征
        
        Args:
            texts: 文本列表
            model_type: 模型类型
        """
        print(f"正在使用 {model_type} 提取特征...")
        
        embeddings = []
        for text in tqdm(texts, desc=f"处理文本 ({model_type})"):
            # 截断过长的文本
            text = ' '.join(text.split()[:100])
            emb = self.loader.get_sentence_embedding(text, model_type)
            embeddings.append(emb)
        
        return np.array(embeddings)
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test, model_type):
        """
        训练和评估分类器
        
        Args:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试标签
            model_type: 模型类型
        """
        print(f"\n{'='*60}")
        print(f"训练分类器: {model_type}")
        print(f"{'='*60}")
        
        # 使用逻辑回归分类器
        classifier = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        classifier.fit(X_train, y_train)
        
        # 预测
        y_pred = classifier.predict(X_test)
        
        # 评估
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n结果:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        
        print(f"\n分类报告:")
        print(classification_report(y_test, y_pred))
        
        # 保存结果
        self.results[model_type] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'classifier': classifier,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return accuracy, f1
    
    def run_experiments(self, df, model_types=None):
        """
        运行完整实验
        
        Args:
            df: 数据DataFrame
            model_types: 要测试的模型类型列表
        """
        if model_types is None:
            model_types = []
            for model_type in ['word2vec', 'glove', 'bert', 'roberta']:
                if model_type in self.loader.embeddings:
                    model_types.append(model_type)
        
        # 分割数据
        X_text = df['text'].values
        y = df['label'].values
        
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            X_text, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
        
        print(f"\n训练集大小: {len(X_train_text)}")
        print(f"测试集大小: {len(X_test_text)}")
        
        # 对每个模型进行实验
        for model_type in model_types:
            # 准备特征
            X_train = self.prepare_features(X_train_text, model_type)
            X_test = self.prepare_features(X_test_text, model_type)
            
            # 训练和评估
            self.train_and_evaluate(X_train, X_test, y_train, y_test, model_type)
        
        # 可视化结果
        self.visualize_results()
        
        return self.results
    
    def visualize_results(self):
        """可视化实验结果"""
        if not self.results:
            print("没有结果可以可视化!")
            return
        
        # 1. 性能对比柱状图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        model_names = list(self.results.keys())
        accuracies = [self.results[m]['accuracy'] for m in model_names]
        f1_scores = [self.results[m]['f1_score'] for m in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax1.bar(x + width/2, f1_scores, width, label='F1 Score', alpha=0.8)
        
        ax1.set_xlabel('词向量模型', fontsize=12)
        ax1.set_ylabel('分数', fontsize=12)
        ax1.set_title('不同词向量模型的分类性能对比', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([m.upper() for m in model_names])
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim([0, 1.1])
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom', fontsize=9)
        
        # 2. 性能差异
        if len(model_names) > 1:
            best_acc = max(accuracies)
            best_f1 = max(f1_scores)
            
            acc_diffs = [(best_acc - acc) * 100 for acc in accuracies]
            f1_diffs = [(best_f1 - f1) * 100 for f1 in f1_scores]
            
            x2 = np.arange(len(model_names))
            bars3 = ax2.bar(x2 - width/2, acc_diffs, width, label='Accuracy差异', alpha=0.8)
            bars4 = ax2.bar(x2 + width/2, f1_diffs, width, label='F1差异', alpha=0.8)
            
            ax2.set_xlabel('词向量模型', fontsize=12)
            ax2.set_ylabel('与最佳模型的差异 (%)', fontsize=12)
            ax2.set_title('性能差异分析', fontsize=14, fontweight='bold')
            ax2.set_xticks(x2)
            ax2.set_xticklabels([m.upper() for m in model_names])
            ax2.legend()
            ax2.grid(axis='y', alpha=0.3)
            ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        save_path = os.path.join(PLOTS_DIR, 'classification_results.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n结果图已保存至: {save_path}")
        plt.show()
        
        # 3. 混淆矩阵
        n_models = len(model_names)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, model_name in enumerate(model_names):
            cm = self.results[model_name]['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       cbar_kws={'label': '样本数'})
            axes[idx].set_title(f'{model_name.upper()}\n混淆矩阵', 
                              fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('预测标签', fontsize=10)
            axes[idx].set_ylabel('真实标签', fontsize=10)
        
        plt.tight_layout()
        save_path = os.path.join(PLOTS_DIR, 'confusion_matrices.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存至: {save_path}")
        plt.show()
    
    def save_results_to_csv(self, save_path=None):
        """保存结果到CSV"""
        if save_path is None:
            save_path = os.path.join(RESULTS_DIR, 'classification_results.csv')
        
        data = []
        for model_name, result in self.results.items():
            data.append({
                'Model': model_name.upper(),
                'Accuracy': result['accuracy'],
                'F1_Score': result['f1_score']
            })
        
        df = pd.DataFrame(data)
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"\n结果已保存至: {save_path}")
        
        return df


if __name__ == "__main__":
    from embedding_loader import EmbeddingLoader
    
    # 加载模型
    loader = EmbeddingLoader()
    loader.load_all_models()
    
    # 创建分类器
    classifier = TextClassifier(loader)
    
    # 加载数据集
    df = classifier.load_dataset(max_samples=1000)
    
    # 运行实验
    results = classifier.run_experiments(df)
    
    # 保存结果
    classifier.save_results_to_csv()
