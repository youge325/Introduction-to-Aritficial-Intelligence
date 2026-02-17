# 预训练词向量对比实验

这是一个完整的预训练词向量对比实验项目，用于比较Word2Vec、GloVe、BERT和RoBERTa在文本分类任务中的表现。

## 📋 项目概述

本项目实现了以下功能：
1. ✅ 加载多种预训练词向量模型
2. ✅ 使用t-SNE可视化词向量空间分布
3. ✅ 在IMDB情感分类任务上评估不同词向量的性能
4. ✅ 生成详细的实验报告和可视化图表

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**注意**: 首次运行需要下载预训练模型，可能需要较长时间和较大磁盘空间：
- Word2Vec (Google News): ~1.5GB
- GloVe: ~400MB
- BERT: ~440MB
- RoBERTa: ~500MB

### 2. 运行实验

#### 方式一：运行完整实验（推荐）
```bash
python main.py
```

这将依次执行：
- 加载所有词向量模型
- 生成t-SNE可视化
- 运行文本分类实验
- 保存所有结果

#### 方式二：分步运行

**仅测试词向量加载**:
```bash
python embedding_loader.py
```

**仅运行可视化**:
```bash
python visualizer.py
```

**仅运行分类任务**:
```bash
python text_classifier.py
```

### 3. 查看结果

实验结果将保存在以下位置：
- 📊 **可视化图表**: `results/plots/`
  - `tsne_visualization.png` - t-SNE降维可视化
  - `similarity_comparison.png` - 词对相似度对比
  - `classification_results.png` - 分类性能对比
  - `confusion_matrices.png` - 混淆矩阵
  
- 📈 **数据结果**: `results/`
  - `classification_results.csv` - 分类性能数据

## 📁 项目结构

```
第六次实验/
├── README.md                   # 项目说明
├── requirements.txt            # Python依赖
├── config.py                   # 配置文件
├── embedding_loader.py         # 词向量加载器
├── visualizer.py               # 可视化工具
├── text_classifier.py          # 文本分类器
├── main.py                     # 主实验脚本
├── 实验报告模板.md             # 实验报告模板
├── data/                       # 数据目录（自动创建）
├── models/                     # 模型缓存（自动创建）
└── results/                    # 结果输出（自动创建）
    ├── plots/                  # 图表
    └── classification_results.csv
```

## 🔧 配置说明

在 `config.py` 中可以自定义以下参数：

```python
# 实验参数
RANDOM_SEED = 42              # 随机种子
TEST_SIZE = 0.2               # 测试集比例
MAX_SEQ_LENGTH = 128          # 最大序列长度

# 可视化参数
TSNE_PERPLEXITY = 30          # t-SNE困惑度
TSNE_N_ITER = 1000            # t-SNE迭代次数

# 感兴趣的词（用于可视化）
INTEREST_WORDS = [
    'good', 'bad', 'excellent', 'terrible', 
    'love', 'hate', 'happy', 'sad', ...
]
```

## 📊 实验内容

### 1. 词向量可视化
- 使用t-SNE将高维词向量降维到2D
- 可视化情感相关词汇在不同词向量空间中的分布
- 比较不同模型对词汇语义的捕捉能力

### 2. 词对相似度分析
- 计算对立词对的余弦相似度
- 评估不同模型区分语义的能力

### 3. 文本分类任务
- 数据集: IMDB电影评论情感分类
- 特征提取: 使用不同词向量表示文本
- 分类器: Logistic Regression
- 评估指标: Accuracy, F1 Score

## 🎯 预期结果

根据一般经验，预期的性能排序：
1. **RoBERTa** (最佳) - 最新的优化模型
2. **BERT** - 强大的上下文理解能力
3. **Word2Vec** - 经典的词向量模型
4. **GloVe** - 基于全局统计信息

但具体结果可能因数据集和任务而异。

## ⚠️ 常见问题

### 问题1: 下载模型速度慢或失败
**解决方案**:
- 使用国内镜像源
- 手动下载模型文件
- 使用VPN

### 问题2: 内存不足
**解决方案**:
- 减小样本数（在`text_classifier.py`中修改`max_samples`）
- 只加载部分模型（注释掉`main.py`中不需要的模型）
- 使用更小的模型版本

### 问题3: 中文显示乱码
**解决方案**:
已在代码中设置字体支持：
```python
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
```
如仍有问题，请安装相应字体。

## 🔬 扩展实验

你可以尝试：
1. 添加更多词向量模型（如FastText、ELMo）
2. 测试其他下游任务（如问答、命名实体识别）
3. 调整分类器（如使用SVM、随机森林）
4. 使用更大的数据集
5. 实现更复杂的句子编码方法

## 📝 实验报告

完成实验后，请参考 `实验报告模板.md` 撰写实验报告，包括：
1. 实验目的和环境
2. 实验过程和方法
3. 实验结果和可视化
4. 分析与讨论
5. 结论

## 📚 参考资料

- [Word2Vec Paper](https://arxiv.org/abs/1301.3781)
- [GloVe Project](https://nlp.stanford.edu/projects/glove/)
- [BERT Paper](https://arxiv.org/abs/1810.04805)
- [RoBERTa Paper](https://arxiv.org/abs/1907.11692)
- [Gensim Documentation](https://radimrehurek.com/gensim/)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)

## 👨‍💻 技术栈

- Python 3.8+
- NumPy, Pandas - 数据处理
- Scikit-learn - 机器学习
- Gensim - Word2Vec/GloVe
- Transformers - BERT/RoBERTa
- Matplotlib, Seaborn - 可视化
- Datasets - 数据集加载

## 📄 许可

本项目仅供学习和研究使用。

---

**祝实验顺利！如有问题，请查看代码注释或搜索相关文档。** 🎓
