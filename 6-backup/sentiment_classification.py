"""
情感分类任务：比较不同词向量在 IMDB 数据集上的表现
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from embeddings_loader import get_embedding_loader
from datasets import load_dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class SentimentClassifier:
    """情感分类器"""
    def __init__(self, embedding_type: str, classifier_type: str = 'logistic'):
        self.embedding_type = embedding_type
        self.classifier_type = classifier_type
        self.loader = None
        self.classifier = None
        self.results = {}
        
    def load_embeddings(self):
        """加载词向量"""
        print(f"正在加载 {self.embedding_type} 词向量...")
        self.loader = get_embedding_loader(self.embedding_type)
        return self
    
    def prepare_data(self, texts: list, labels: list, max_samples: int = None):
        """
        准备数据：将文本转换为向量
        
        Args:
            texts: 文本列表
            labels: 标签列表
            max_samples: 最大样本数（用于快速测试）
        """
        print(f"正在使用 {self.embedding_type} 转换文本为向量...")
        
        if max_samples:
            texts = texts[:max_samples]
            labels = labels[:max_samples]
        
        X = []
        y = []
        
        for text, label in tqdm(zip(texts, labels), total=len(texts)):
            vec = self.loader.get_sentence_vector(text)
            X.append(vec)
            y.append(label)
        
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train):
        """训练分类器"""
        print(f"正在训练 {self.classifier_type} 分类器...")
        
        if self.classifier_type == 'logistic':
            self.classifier = LogisticRegression(max_iter=1000, random_state=42)
        elif self.classifier_type == 'svm':
            self.classifier = LinearSVC(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"不支持的分类器类型: {self.classifier_type}")
        
        self.classifier.fit(X_train, y_train)
        print("训练完成！")
        return self
    
    def evaluate(self, X_test, y_test):
        """评估模型"""
        print("正在评估模型...")
        
        y_pred = self.classifier.predict(X_test)
        
        self.results = {
            'embedding': self.embedding_type,
            'classifier': self.classifier_type,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1': f1_score(y_test, y_pred, average='binary')
        }
        
        print("\n评估结果:")
        print(f"  Accuracy:  {self.results['accuracy']:.4f}")
        print(f"  Precision: {self.results['precision']:.4f}")
        print(f"  Recall:    {self.results['recall']:.4f}")
        print(f"  F1 Score:  {self.results['f1']:.4f}")
        
        return self.results


def load_imdb_data(max_samples: int = 2000):
    """
    加载 IMDB 数据集
    
    Args:
        max_samples: 每个类别的最大样本数
    """
    print("正在加载 IMDB 数据集...")
    
    try:
        # 使用 HuggingFace datasets 加载
        dataset = load_dataset('imdb', split='train')
        
        texts = []
        labels = []
        
        # 平衡采样
        pos_count = 0
        neg_count = 0
        
        for item in dataset:
            text = item['text']
            label = item['label']
            
            if label == 1 and pos_count < max_samples:
                texts.append(text)
                labels.append(label)
                pos_count += 1
            elif label == 0 and neg_count < max_samples:
                texts.append(text)
                labels.append(label)
                neg_count += 1
            
            if pos_count >= max_samples and neg_count >= max_samples:
                break
        
        print(f"加载完成: {len(texts)} 个样本")
        print(f"  正面样本: {sum(labels)}")
        print(f"  负面样本: {len(labels) - sum(labels)}")
        
        return texts, labels
        
    except Exception as e:
        print(f"加载 IMDB 数据集失败: {e}")
        print("使用简单测试数据...")
        
        # 简单测试数据
        texts = [
            "This movie is great! I love it.",
            "Terrible film, waste of time.",
            "Amazing performance by the actors.",
            "Boring and predictable plot.",
            "Excellent cinematography and story.",
            "Worst movie I have ever seen.",
            "Fantastic experience, highly recommend!",
            "Awful acting and terrible script.",
            "Beautiful and touching story.",
            "Disgusting and horrible movie.",
        ] * 100  # 重复以增加样本数
        
        labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 100
        
        return texts, labels


def compare_embeddings_on_sentiment(embedding_types: list, max_samples: int = 2000):
    """
    比较不同词向量在情感分类任务上的表现
    
    Args:
        embedding_types: 词向量类型列表
        max_samples: 每个类别的最大样本数
    """
    print("\n" + "=" * 60)
    print("情感分类任务：比较不同词向量")
    print("=" * 60)
    
    # 加载数据
    texts, labels = load_imdb_data(max_samples)
    
    # 划分训练集和测试集
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\n训练集大小: {len(X_train_text)}")
    print(f"测试集大小: {len(X_test_text)}")
    
    # 存储所有结果
    all_results = []
    
    # 对每种词向量进行实验
    for emb_type in embedding_types:
        print("\n" + "=" * 60)
        print(f"实验: {emb_type}")
        print("=" * 60)
        
        try:
            # 创建分类器
            classifier = SentimentClassifier(emb_type, classifier_type='logistic')
            
            # 加载词向量
            classifier.load_embeddings()
            
            # 准备数据
            X_train, _ = classifier.prepare_data(X_train_text, y_train)
            X_test, _ = classifier.prepare_data(X_test_text, y_test)
            
            # 训练
            classifier.train(X_train, y_train)
            
            # 评估
            results = classifier.evaluate(X_test, y_test)
            all_results.append(results)
            
        except Exception as e:
            print(f"实验失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 保存结果
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        print("\n" + "=" * 60)
        print("所有结果汇总")
        print("=" * 60)
        print(results_df.to_string(index=False))
        
        # 保存到文件
        os.makedirs('results', exist_ok=True)
        results_df.to_csv('results/sentiment_classification_results.csv', index=False)
        print("\n结果已保存到: results/sentiment_classification_results.csv")
        
        return results_df
    
    return None


def main():
    """主函数"""
    print("=" * 60)
    print("情感分类实验")
    print("=" * 60)
    
    # 要比较的词向量
    embedding_types = [
        'glove-100',
        'word2vec',
    ]
    
    # 运行实验（使用较小的样本数以加快速度）
    results = compare_embeddings_on_sentiment(
        embedding_types,
        max_samples=1000  # 每个类别 1000 个样本
    )
    
    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
