"""
配置文件 - 定义实验参数和路径
"""
import os

# 项目路径
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

# 创建必要的目录
for dir_path in [DATA_DIR, MODELS_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 预训练模型配置
PRETRAINED_MODELS = {
    'word2vec': {
        'name': 'word2vec-google-news-300',
        'dim': 300,
        'type': 'gensim'
    },
    'glove': {
        'name': 'glove-wiki-gigaword-100',  # 使用100维版本，下载更快
        'dim': 100,
        'type': 'gensim'
    },
    'bert': {
        'name': 'bert-base-uncased',
        'dim': 768,
        'type': 'transformer'
    },
    'roberta': {
        'name': 'roberta-base',
        'dim': 768,
        'type': 'transformer'
    }
}

# 实验参数
RANDOM_SEED = 42
TEST_SIZE = 0.2
MAX_SEQ_LENGTH = 128

# 可视化参数
TSNE_PERPLEXITY = 30
TSNE_N_ITER = 1000

# 感兴趣的词（用于可视化）
INTEREST_WORDS = [
    'good', 'bad', 'excellent', 'terrible', 'love', 'hate',
    'happy', 'sad', 'beautiful', 'ugly', 'wonderful', 'awful',
    'great', 'poor', 'amazing', 'horrible', 'like', 'dislike'
]
