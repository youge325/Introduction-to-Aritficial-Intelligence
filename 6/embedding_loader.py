"""
词向量加载器 - 负责下载和加载各种预训练词向量
"""
import numpy as np
import gensim.downloader as api
from transformers import AutoTokenizer, AutoModel
import torch
from typing import Dict, List, Tuple
from config import PRETRAINED_MODELS
import os


class EmbeddingLoader:
    """加载和管理不同类型的词向量"""
    
    def __init__(self):
        self.embeddings = {}
        self.tokenizers = {}
        self.models = {}
        
    def load_word2vec(self, model_name='word2vec-google-news-300'):
        """加载Word2Vec预训练模型"""
        print(f"正在加载 Word2Vec 模型: {model_name}...")
        try:
            model = api.load(model_name)
            self.embeddings['word2vec'] = model
            print(f"Word2Vec 加载完成! 词汇量: {len(model)}")
            return model
        except Exception as e:
            print(f"加载Word2Vec失败: {e}")
            print("提示: 首次下载可能需要较长时间（约1.5GB）")
            return None
    
    def load_glove(self, model_name='glove-wiki-gigaword-100'):
        """加载GloVe预训练模型"""
        print(f"正在加载 GloVe 模型: {model_name}...")
        try:
            model = api.load(model_name)
            self.embeddings['glove'] = model
            print(f"GloVe 加载完成! 词汇量: {len(model)}")
            return model
        except Exception as e:
            print(f"加载GloVe失败: {e}")
            return None
    
    def load_transformer(self, model_name='bert-base-uncased', key='bert'):
        """加载Transformer模型（BERT/RoBERTa等）"""
        print(f"正在加载 Transformer 模型: {model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.eval()  # 设置为评估模式
            
            self.tokenizers[key] = tokenizer
            self.models[key] = model
            self.embeddings[key] = (tokenizer, model)
            print(f"{key.upper()} 加载完成!")
            return tokenizer, model
        except Exception as e:
            print(f"加载{key}失败: {e}")
            return None, None
    
    def get_word_embedding(self, word: str, model_type: str) -> np.ndarray:
        """获取单个词的词向量"""
        try:
            if model_type in ['word2vec', 'glove']:
                if model_type in self.embeddings:
                    return self.embeddings[model_type][word]
                else:
                    return None
            elif model_type in ['bert', 'roberta']:
                if model_type not in self.embeddings:
                    return None
                tokenizer, model = self.embeddings[model_type]
                
                # 使用Transformer获取词向量
                inputs = tokenizer(word, return_tensors='pt', padding=True, truncation=True)
                with torch.no_grad():
                    outputs = model(**inputs)
                    # 使用[CLS] token的表示
                    embedding = outputs.last_hidden_state[:, 0, :].numpy()[0]
                return embedding
        except KeyError:
            return None
        except Exception as e:
            print(f"获取词向量失败 ({word}, {model_type}): {e}")
            return None
    
    def get_sentence_embedding(self, sentence: str, model_type: str) -> np.ndarray:
        """获取句子的向量表示"""
        if model_type in ['word2vec', 'glove']:
            # 对于Word2Vec和GloVe，使用词向量的平均值
            words = sentence.lower().split()
            embeddings = []
            for word in words:
                emb = self.get_word_embedding(word, model_type)
                if emb is not None:
                    embeddings.append(emb)
            
            if len(embeddings) == 0:
                # 如果没有找到任何词，返回零向量
                dim = PRETRAINED_MODELS[model_type]['dim']
                return np.zeros(dim)
            
            return np.mean(embeddings, axis=0)
        
        elif model_type in ['bert', 'roberta']:
            if model_type not in self.embeddings:
                return None
            
            tokenizer, model = self.embeddings[model_type]
            inputs = tokenizer(sentence, return_tensors='pt', padding=True, 
                             truncation=True, max_length=128)
            
            with torch.no_grad():
                outputs = model(**inputs)
                # 使用[CLS] token的表示作为句子向量
                embedding = outputs.last_hidden_state[:, 0, :].numpy()[0]
            
            return embedding
    
    def load_all_models(self):
        """加载所有配置的模型"""
        print("=" * 60)
        print("开始加载所有预训练模型...")
        print("=" * 60)
        
        # 加载Word2Vec
        self.load_word2vec(PRETRAINED_MODELS['word2vec']['name'])
        print()
        
        # 加载GloVe
        self.load_glove(PRETRAINED_MODELS['glove']['name'])
        print()
        
        # 加载BERT
        self.load_transformer(PRETRAINED_MODELS['bert']['name'], 'bert')
        print()
        
        # 加载RoBERTa
        self.load_transformer(PRETRAINED_MODELS['roberta']['name'], 'roberta')
        print()
        
        print("=" * 60)
        print("所有模型加载完成!")
        print("=" * 60)
        
        return self.embeddings


if __name__ == "__main__":
    # 测试加载器
    loader = EmbeddingLoader()
    loader.load_all_models()
    
    # 测试获取词向量
    test_word = "good"
    print(f"\n测试词: '{test_word}'")
    
    for model_type in ['word2vec', 'glove', 'bert']:
        if model_type in loader.embeddings:
            emb = loader.get_word_embedding(test_word, model_type)
            if emb is not None:
                print(f"{model_type}: 维度={emb.shape}, 前5维={emb[:5]}")
