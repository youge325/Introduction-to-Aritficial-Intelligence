"""
实验配置文件
在这里修改实验参数
"""

# ==================== 词向量配置 ====================

# 要比较的词向量类型
EMBEDDING_TYPES = [
    'glove-100',    # GloVe 100维
    'word2vec',     # Word2Vec 300维
    # 'glove-50',   # 取消注释以添加更多词向量
    # 'glove-200',
    # 'glove-300',
    # 'bert',       # 需要更多计算资源
    # 'sentence-bert',  # 需要 sentence-transformers (可能版本不兼容)
]

# ==================== 可视化配置 ====================

# 要可视化的词汇（情感相关）
VISUALIZATION_WORDS = [
    # 积极情感词
    'good', 'great', 'excellent', 'wonderful', 'amazing',
    'fantastic', 'love', 'happy', 'joy', 'beautiful',
    # 消极情感词
    'bad', 'terrible', 'awful', 'horrible', 'hate',
    'sad', 'angry', 'ugly', 'worst', 'disgusting',
    # 中性词
    'movie', 'film', 'actor', 'story', 'plot',
]

# t-SNE 参数
TSNE_PARAMS = {
    'n_components': 2,
    'random_state': 42,
    'perplexity': 30,
    'n_iter': 1000,
}

# ==================== 分类任务配置 ====================

# 数据集配置
DATASET_CONFIG = {
    'name': 'imdb',                    # 数据集名称
    'max_samples_per_class': 1000,    # 每个类别的最大样本数
    'test_size': 0.2,                  # 测试集比例
    'random_state': 42,                # 随机种子
}

# 分类器配置
CLASSIFIER_CONFIG = {
    'type': 'logistic',    # 'logistic' 或 'svm'
    'max_iter': 1000,      # 最大迭代次数
    'random_state': 42,
}

# ==================== 输出配置 ====================

# 目录配置
DIR_CONFIG = {
    'embeddings': 'embeddings',  # 词向量存储目录
    'data': 'data',              # 数据目录
    'results': 'results',        # 结果输出目录
    'report': 'report',          # 报告目录
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'dpi': 300,                          # 图片分辨率
    'figure_size': (12, 10),            # 图片大小
    'save_format': 'png',               # 保存格式
    'font_size': 12,                    # 字体大小
    'title_font_size': 16,              # 标题字体大小
}

# ==================== 实验模式配置 ====================

# 快速测试模式（使用更小的数据集和参数）
QUICK_TEST_MODE = {
    'enabled': False,              # 是否启用快速测试模式
    'max_samples': 100,            # 快速测试时每类的样本数
    'embedding_types': ['glove-100'],  # 快速测试时只用一种词向量
    'visualization_words': ['good', 'bad', 'happy', 'sad', 'movie'],
}

# ==================== 高级配置 ====================

# 多进程配置
MULTIPROCESSING_CONFIG = {
    'enabled': False,    # 是否启用多进程
    'n_jobs': 4,        # 进程数
}

# 缓存配置
CACHE_CONFIG = {
    'enabled': True,                    # 是否启用缓存
    'cache_embeddings': True,           # 是否缓存词向量
    'cache_features': True,             # 是否缓存特征
}

# 日志配置
LOG_CONFIG = {
    'enabled': True,                    # 是否启用日志
    'level': 'INFO',                    # 日志级别: DEBUG, INFO, WARNING, ERROR
    'file': 'experiment.log',           # 日志文件
}

# ==================== 辅助函数 ====================

def get_config(mode='normal'):
    """
    获取配置
    
    Args:
        mode: 'normal' 或 'quick' (快速测试模式)
    
    Returns:
        dict: 配置字典
    """
    if mode == 'quick' and QUICK_TEST_MODE['enabled']:
        return {
            'embedding_types': QUICK_TEST_MODE['embedding_types'],
            'visualization_words': QUICK_TEST_MODE['visualization_words'],
            'max_samples': QUICK_TEST_MODE['max_samples'],
            'dataset_config': {**DATASET_CONFIG, 'max_samples_per_class': QUICK_TEST_MODE['max_samples']},
            'classifier_config': CLASSIFIER_CONFIG,
            'dir_config': DIR_CONFIG,
            'visualization_config': VISUALIZATION_CONFIG,
        }
    else:
        return {
            'embedding_types': EMBEDDING_TYPES,
            'visualization_words': VISUALIZATION_WORDS,
            'dataset_config': DATASET_CONFIG,
            'classifier_config': CLASSIFIER_CONFIG,
            'dir_config': DIR_CONFIG,
            'visualization_config': VISUALIZATION_CONFIG,
        }


def print_config():
    """打印当前配置"""
    print("=" * 60)
    print("当前实验配置")
    print("=" * 60)
    print(f"\n词向量类型: {', '.join(EMBEDDING_TYPES)}")
    print(f"可视化词汇数量: {len(VISUALIZATION_WORDS)}")
    print(f"每类样本数: {DATASET_CONFIG['max_samples_per_class']}")
    print(f"测试集比例: {DATASET_CONFIG['test_size']}")
    print(f"分类器类型: {CLASSIFIER_CONFIG['type']}")
    print(f"输出目录: {DIR_CONFIG['results']}")
    
    if QUICK_TEST_MODE['enabled']:
        print("\n⚠️  快速测试模式已启用")
    
    print("=" * 60)


if __name__ == '__main__':
    print_config()
    
    print("\n配置说明:")
    print("1. 修改 EMBEDDING_TYPES 以选择要比较的词向量")
    print("2. 修改 VISUALIZATION_WORDS 以自定义可视化的词汇")
    print("3. 修改 DATASET_CONFIG['max_samples_per_class'] 调整样本数量")
    print("4. 将 QUICK_TEST_MODE['enabled'] 设为 True 启用快速测试")
