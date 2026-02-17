# 项目创建完成！🎉

## 已创建的文件

### 核心脚本
- ✅ `download_embeddings.py` - 下载预训练词向量
- ✅ `embeddings_loader.py` - 词向量加载器（支持 Word2Vec, GloVe, BERT）
- ✅ `visualize_embeddings.py` - t-SNE 可视化
- ✅ `sentiment_classification.py` - 情感分类实验
- ✅ `compare_results.py` - 结果对比和可视化
- ✅ `main.py` - 主程序入口

### 配置和文档
- ✅ `requirements.txt` - Python 依赖包
- ✅ `config.py` - 实验配置文件
- ✅ `README.md` - 项目说明
- ✅ `使用指南.md` - 详细使用指南
- ✅ `report/实验报告模板.md` - 实验报告模板

## 快速开始（3步）

### 第1步：安装依赖
```bash
cd "c:\Users\Lenovo\Downloads\IAI\第六次实验"
pip install -r requirements.txt
```

### 第2步：下载词向量（可选）
```bash
python download_embeddings.py
```
注意：Word2Vec 会自动下载，GloVe 如下载失败可手动下载

### 第3步：运行实验
```bash
python main.py
```
按照菜单选择运行模式

## 实验内容

### 任务1: 词向量可视化
- 使用 t-SNE 降维
- 可视化情感相关词汇在不同词向量空间中的分布
- 生成对比图

**运行命令**:
```bash
python visualize_embeddings.py
```

**输出**:
- `results/tsne_glove_100.png`
- `results/tsne_word2vec.png`
- `results/tsne_comparison.png`

### 任务2: 情感分类
- 使用 IMDB 电影评论数据集
- 比较不同词向量的分类性能
- 评估指标：Accuracy, Precision, Recall, F1-Score

**运行命令**:
```bash
python sentiment_classification.py
```

**输出**:
- `results/sentiment_classification_results.csv`

### 任务3: 结果分析
- 生成性能对比图表
- 创建评估指标热力图和雷达图
- 输出汇总报告

**运行命令**:
```bash
python compare_results.py
```

**输出**:
- `results/performance_comparison.png`
- `results/metrics_heatmap.png`
- `results/performance_radar.png`
- `results/summary_report.txt`

## 实验参数配置

所有参数都可以在 `config.py` 中修改：

```python
# 选择要比较的词向量
EMBEDDING_TYPES = [
    'glove-100',
    'word2vec',
    # 添加更多...
]

# 每个类别的样本数
DATASET_CONFIG = {
    'max_samples_per_class': 1000,  # 可以调整
}

# 可视化的词汇
VISUALIZATION_WORDS = [
    'good', 'bad', 'happy', 'sad', ...
]
```

## 预期输出

运行完整实验后，你将获得：

1. **可视化图片** (results/)
   - 各种词向量的 t-SNE 图
   - 词向量对比图
   - 性能对比图
   - 热力图和雷达图

2. **数据结果** (results/)
   - CSV 格式的分类结果
   - 文本格式的汇总报告

3. **实验报告** (report/)
   - 实验报告模板（需要填充实际结果）

## 完成作业的步骤

### 1. 运行实验
```bash
python main.py
# 选择 "1. 完整实验"
```

### 2. 查看结果
- 打开 `results/` 文件夹查看所有生成的图表
- 查看 `results/summary_report.txt` 了解性能对比
- 查看 `results/sentiment_classification_results.csv` 获取具体数值

### 3. 编写报告
- 打开 `report/实验报告模板.md`
- 将实验结果填入模板
- 插入生成的图表
- 添加分析和讨论

### 4. 提交内容
- ✅ 实验报告（2-3页）
- ✅ 所有代码文件
- ✅ 实验结果（图表和数据）

## 常见问题解决

### 问题1: 下载失败
**GloVe 下载失败**:
- 手动下载: https://nlp.stanford.edu/projects/glove/
- 下载 `glove.6B.zip` 解压到 `embeddings/` 目录

**IMDB 数据集下载失败**:
- 程序会自动使用测试数据
- 或设置代理: `set HF_ENDPOINT=https://hf-mirror.com`

### 问题2: 内存不足
修改 `config.py`:
```python
DATASET_CONFIG = {
    'max_samples_per_class': 500,  # 减少样本数
}
```

### 问题3: 运行太慢
启用快速测试模式，在 `config.py` 中:
```python
QUICK_TEST_MODE = {
    'enabled': True,
}
```

## 扩展建议

### 1. 添加更多词向量
在 `config.py` 中取消注释:
```python
EMBEDDING_TYPES = [
    'glove-100',
    'word2vec',
    'glove-300',  # 添加这个
]
```

### 2. 尝试不同的词汇
修改 `VISUALIZATION_WORDS` 列表，添加你感兴趣的词汇

### 3. 使用其他分类器
在 `sentiment_classification.py` 中修改分类器类型

### 4. 增加样本数量
在 `config.py` 中增加 `max_samples_per_class`

## 项目结构总览

```
第六次实验/
├── 📄 README.md                    # 项目说明
├── 📄 使用指南.md                  # 详细指南
├── 📄 GETTING_STARTED.md          # 本文件
├── 📄 requirements.txt             # 依赖包
├── 📄 config.py                    # 配置文件
│
├── 🐍 download_embeddings.py       # 下载脚本
├── 🐍 embeddings_loader.py         # 加载器
├── 🐍 visualize_embeddings.py      # 可视化
├── 🐍 sentiment_classification.py  # 分类实验
├── 🐍 compare_results.py           # 结果对比
├── 🐍 main.py                      # 主程序
│
├── 📁 embeddings/                  # 词向量文件（自动创建）
├── 📁 data/                        # 数据集（自动创建）
├── 📁 results/                     # 结果输出（自动创建）
└── 📁 report/                      # 报告
    └── 📄 实验报告模板.md
```

## 支持的词向量

| 类型 | 维度 | 大小 | 说明 |
|------|------|------|------|
| GloVe-50 | 50 | ~100MB | 快速，适合测试 |
| GloVe-100 | 100 | ~200MB | 推荐 |
| GloVe-200 | 200 | ~400MB | 更多语义信息 |
| GloVe-300 | 300 | ~600MB | 最完整 |
| Word2Vec | 300 | ~1.5GB | Google News |

## 评估指标说明

- **Accuracy**: 整体准确率
- **Precision**: 精确率（预测为正的样本中真正为正的比例）
- **Recall**: 召回率（真正为正的样本中被正确预测的比例）
- **F1-Score**: Precision 和 Recall 的调和平均

## 实验时间估计

- **快速测试**: 5-10 分钟
- **标准实验**: 30-60 分钟（取决于网络和硬件）
- **完整实验**: 1-2 小时（包括大数据集和多种词向量）

## 下一步

1. ✅ **先运行快速测试**验证环境:
   ```bash
   python main.py
   # 选择 "2. 快速测试"
   ```

2. ✅ **运行完整实验**:
   ```bash
   python main.py
   # 选择 "1. 完整实验"
   ```

3. ✅ **查看并分析结果**:
   - 打开 `results/` 文件夹
   - 查看所有生成的图表和报告

4. ✅ **完成实验报告**:
   - 使用 `report/实验报告模板.md`
   - 填入实际结果和分析

5. ✅ **提交作业**:
   - 报告（2-3页）
   - 代码文件
   - 结果文件

---

## 需要帮助？

查看以下文档：
- 📖 `README.md` - 项目概述
- 📖 `使用指南.md` - 详细使用说明
- 📖 `config.py` - 配置参数说明

祝实验顺利！如有问题，请查看代码中的注释和文档字符串。🚀
