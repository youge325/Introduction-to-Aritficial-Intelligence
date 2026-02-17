"""
词向量加载器
支持加载多种预训练词向量：Word2Vec, GloVe, BERT, Sentence-BERT
"""

import os
import numpy as np
import gensim.downloader as api
from gensim.models import KeyedVectors
import torch
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# 尝试导入 transformers，如果失败则设为 None
try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
    print("✓ transformers 已加载")
except ImportError as e:
    AutoTokenizer = None
    AutoModel = None
    TRANSFORMERS_AVAILABLE = False
    print(f"⚠ transformers 不可用: {e}")
    print("  BERT 功能将被禁用，继续使用 GloVe 和 Word2Vec")

# 尝试导入 sentence_transformers，如果失败则设为 None
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
    print("✓ sentence-transformers 已加载")
except ImportError as e:
    SentenceTransformer = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print(f"⚠ sentence-transformers 不可用: {e}")
    print("  Sentence-BERT 功能将被禁用，继续使用其他词向量")


class EmbeddingLoader:
    """词向量加载器基类"""
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.embedding_dim = 0
        
    def load(self):
        """加载词向量"""
        raise NotImplementedError
    
    def get_word_vector(self, word: str) -> np.ndarray:
        """获取单词的词向量"""
        raise NotImplementedError
    
    def get_sentence_vector(self, sentence: str) -> np.ndarray:
        """获取句子的向量表示"""
        raise NotImplementedError


class Word2VecLoader(EmbeddingLoader):
    """Word2Vec 词向量加载器"""
    def __init__(self):
        super().__init__("Word2Vec")
        self.embedding_dim = 300
        
    def load(self):
        """加载 Word2Vec 模型"""
        print(f"正在加载 {self.name}...")
        try:
            # 尝试从本地加载
            local_path = 'embeddings/word2vec-google-news-300.model'
            if os.path.exists(local_path):
                self.model = KeyedVectors.load(local_path)
            else:
                # 通过 gensim 下载
                self.model = api.load('word2vec-google-news-300')
        except Exception as e:
            print(f"加载失败: {e}")
            print("尝试下载...")
            self.model = api.load('word2vec-google-news-300')
        print(f"{self.name} 加载完成！")
        return self
    
    def get_word_vector(self, word: str) -> np.ndarray:
        """获取单词向量"""
        try:
            return self.model[word]
        except KeyError:
            return np.zeros(self.embedding_dim)
    
    def get_sentence_vector(self, sentence: str) -> np.ndarray:
        """获取句子向量（词向量平均）"""
        words = sentence.lower().split()
        vectors = []
        for word in words:
            try:
                vectors.append(self.model[word])
            except KeyError:
                continue
        
        if len(vectors) == 0:
            return np.zeros(self.embedding_dim)
        return np.mean(vectors, axis=0)


class GloVeLoader(EmbeddingLoader):
    """GloVe 词向量加载器"""
    def __init__(self, dim: int = 100):
        super().__init__(f"GloVe-{dim}d")
        self.dim = dim
        self.embedding_dim = dim
        self.word_vectors = {}
        
    def load(self):
        """加载 GloVe 词向量"""
        print(f"正在加载 {self.name}...")
        glove_path = f'embeddings/glove.6B.{self.dim}d.txt'
        
        if not os.path.exists(glove_path):
            raise FileNotFoundError(f"GloVe 文件不存在: {glove_path}\n请先运行 download_embeddings.py")
        
        with open(glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.asarray(values[1:], dtype='float32')
                self.word_vectors[word] = vector
        
        print(f"{self.name} 加载完成！加载了 {len(self.word_vectors)} 个词向量")
        return self
    
    def get_word_vector(self, word: str) -> np.ndarray:
        """获取单词向量"""
        return self.word_vectors.get(word.lower(), np.zeros(self.embedding_dim))
    
    def get_sentence_vector(self, sentence: str) -> np.ndarray:
        """获取句子向量（词向量平均）"""
        words = sentence.lower().split()
        vectors = [self.word_vectors[w] for w in words if w in self.word_vectors]
        
        if len(vectors) == 0:
            return np.zeros(self.embedding_dim)
        return np.mean(vectors, axis=0)


class BERTLoader(EmbeddingLoader):
    """BERT 词向量加载器"""
    def __init__(self, model_name: str = 'bert-base-uncased'):
        super().__init__("BERT")
        self.model_name = model_name
        self.embedding_dim = 768
        self.tokenizer = None
        
    def load(self):
        """加载 BERT 模型"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers 未安装或版本不兼容，请安装兼容版本: pip install 'transformers>=4.21.0,<4.30.0'")
        
        print(f"正在加载 {self.name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval()
        print(f"{self.name} 加载完成！")
        return self
    
    def get_word_vector(self, word: str) -> np.ndarray:
        """获取单词向量"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers 不可用")
        return self.get_sentence_vector(word)
    
    def get_sentence_vector(self, sentence: str) -> np.ndarray:
        """获取句子向量（使用 [CLS] token）"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers 不可用")
        
        inputs = self.tokenizer(sentence, return_tensors='pt', 
                               padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # 使用 [CLS] token 的表示
            embeddings = outputs.last_hidden_state[:, 0, :].numpy()
        
        return embeddings.squeeze()


class SentenceBERTLoader(EmbeddingLoader):
    """Sentence-BERT 加载器"""
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        super().__init__("Sentence-BERT")
        self.model_name = model_name
        self.embedding_dim = 384  # MiniLM 的维度
        
    def load(self):
        """加载 Sentence-BERT 模型"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers 未安装或版本不兼容，请安装兼容版本: pip install 'transformers>=4.21.0,<4.30.0' sentence-transformers")
        
        print(f"正在加载 {self.name}...")
        self.model = SentenceTransformer(self.model_name)
        print(f"{self.name} 加载完成！")
        return self
    
    def get_word_vector(self, word: str) -> np.ndarray:
        """获取单词向量"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers 不可用")
        return self.model.encode(word)
    
    def get_sentence_vector(self, sentence: str) -> np.ndarray:
        """获取句子向量"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers 不可用")
        return self.model.encode(sentence)


def get_embedding_loader(embedding_type: str, **kwargs) -> EmbeddingLoader:
    """工厂函数：根据类型获取词向量加载器"""
    loaders = {
        'word2vec': Word2VecLoader,
        'glove-50': lambda: GloVeLoader(dim=50),
        'glove-100': lambda: GloVeLoader(dim=100),
        'glove-200': lambda: GloVeLoader(dim=200),
        'glove-300': lambda: GloVeLoader(dim=300),
        'bert': BERTLoader,
        'sentence-bert': SentenceBERTLoader,
    }
    
    if embedding_type not in loaders:
        available_types = [t for t in loaders.keys() if t not in ['bert', 'sentence-bert'] or 
                          (t == 'bert' and TRANSFORMERS_AVAILABLE) or 
                          (t == 'sentence-bert' and SENTENCE_TRANSFORMERS_AVAILABLE)]
        raise ValueError(f"不支持的词向量类型: {embedding_type}. 可用的类型: {available_types}")
    
    try:
        loader = loaders[embedding_type]()
        return loader.load()
    except ImportError as e:
        error_msg = str(e)
        if 'transformers' in error_msg:
            print(f"错误: {embedding_type} 需要 transformers，但该包不可用。")
            print("解决方案:")
            print("1. 运行: python fix_packages.py")
            print("2. 或手动安装: pip install 'transformers>=4.21.0,<4.30.0'")
            print("3. 使用其他词向量类型: glove-100, word2vec")
        elif 'sentence-transformers' in error_msg:
            print(f"错误: {embedding_type} 需要 sentence-transformers，但该包不可用。")
            print("解决方案:")
            print("1. 运行: python fix_packages.py")
            print("2. 或手动安装: pip install sentence-transformers")
            print("3. 使用其他词向量类型: glove-100, word2vec")
        raise


def test_embeddings():
    """测试词向量加载"""
    print("=" * 60)
    print("测试词向量加载器")
    print("=" * 60)
    
    test_words = ["good", "bad", "happy", "sad"]
    test_sentence = "This is a good movie"
    
    # 测试 GloVe
    try:
        print("\n测试 GloVe...")
        glove = get_embedding_loader('glove-100')
        for word in test_words:
            vec = glove.get_word_vector(word)
            print(f"  {word}: {vec[:5]}... (dim={len(vec)})")
        
        sent_vec = glove.get_sentence_vector(test_sentence)
        print(f"  句子向量: {sent_vec[:5]}... (dim={len(sent_vec)})")
    except Exception as e:
        print(f"  GloVe 测试失败: {e}")
    
    # 测试 Word2Vec
    try:
        print("\n测试 Word2Vec...")
        w2v = get_embedding_loader('word2vec')
        for word in test_words:
            vec = w2v.get_word_vector(word)
            print(f"  {word}: {vec[:5]}... (dim={len(vec)})")
        
        sent_vec = w2v.get_sentence_vector(test_sentence)
        print(f"  句子向量: {sent_vec[:5]}... (dim={len(sent_vec)})")
    except Exception as e:
        print(f"  Word2Vec 测试失败: {e}")
    
    # 测试 BERT（如果可用）
    if TRANSFORMERS_AVAILABLE:
        try:
            print("\n测试 BERT...")
            bert = get_embedding_loader('bert')
            for word in test_words[:2]:  # 只测试前两个词
                vec = bert.get_word_vector(word)
                print(f"  {word}: {vec[:5]}... (dim={len(vec)})")
            
            sent_vec = bert.get_sentence_vector(test_sentence)
            print(f"  句子向量: {sent_vec[:5]}... (dim={len(sent_vec)})")
        except Exception as e:
            print(f"  BERT 测试失败: {e}")
    else:
        print("\n跳过 BERT 测试 (transformers 不可用)")
    
    # 测试 Sentence-BERT（如果可用）
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            print("\n测试 Sentence-BERT...")
            sbert = get_embedding_loader('sentence-bert')
            for word in test_words:
                vec = sbert.get_word_vector(word)
                print(f"  {word}: {vec[:5]}... (dim={len(vec)})")
            
            sent_vec = sbert.get_sentence_vector(test_sentence)
            print(f"  句子向量: {sent_vec[:5]}... (dim={len(sent_vec)})")
        except Exception as e:
            print(f"  Sentence-BERT 测试失败: {e}")
    else:
        print("\n跳过 Sentence-BERT 测试 (sentence-transformers 不可用)")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == '__main__':
    test_embeddings()
