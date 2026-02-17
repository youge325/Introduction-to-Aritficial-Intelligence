# 预训练词向量比较实验

## 项目简介
本项目比较不同预训练词向量在情感分类任务中的表现，包括：
- Word2Vec
- GloVe
- 现代 Transformer 模型嵌入（如 BERT）

## 项目结构
```
.
├── requirements.txt          # 依赖包列表
├── fix_packages.py           # 包版本修复脚本
├── config.py                 # 实验配置文件
├── download_embeddings.py    # 下载预训练词向量
├── embeddings_loader.py      # 词向量加载器
├── visualize_embeddings.py   # 词向量可视化（t-SNE）
├── sentiment_classification.py # 情感分类任务
├── compare_results.py        # 结果对比和可视化
├── main.py                   # 主运行脚本
├── README.md                 # 项目说明
├── 使用指南.md               # 详细使用指南
├── GETTING_STARTED.md        # 快速开始指南
├── data/                     # 数据目录
├── embeddings/               # 预训练词向量存储
├── results/                  # 实验结果
└── report/                   # 实验报告
    └── 实验报告模板.md       # 报告模板
```

## 安装依赖

### 自动安装
```bash
pip install -r requirements.txt
```

### 修复版本冲突（推荐）
如果遇到包版本冲突或 ImportError，请运行修复脚本：
```bash
python fix_packages.py
```

这个脚本会自动卸载冲突的包并安装兼容版本。

## 使用方法

### 1. 下载预训练词向量
```bash
python download_embeddings.py
```

### 2. 运行完整实验
```bash
python main.py
```

### 3. 单独运行可视化
```bash
python visualize_embeddings.py
```

### 4. 单独运行分类任务
```bash
python sentiment_classification.py
```

## 实验任务
1. **词向量可视化**：使用 t-SNE 可视化情感相关词汇在不同词向量空间中的分布
2. **情感分类任务**：在 IMDB 情感分类数据集上比较不同词向量的性能

## 评估指标
- Accuracy（准确率）
- F1 Score（F1 分数）
- Precision（精确率）
- Recall（召回率）
