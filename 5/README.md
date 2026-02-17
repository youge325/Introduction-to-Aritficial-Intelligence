# 目标检测模型速度与精度比较实验 🚀

> **课程作业**: 人工智能导论 - 目标检测模型对比  
> **目标**: 对比R-CNN系列与YOLO的性能差异，理解速度-精度权衡

---

## 🎯 快速开始（3分钟完成作业！）

### Windows用户
```cmd
双击运行: run_demo.bat
```

### Mac/Linux用户
```bash
chmod +x run_demo.sh
./run_demo.sh
```

### 或者手动运行
```bash
pip install -r requirements.txt
python quick_demo.py
```

**就这么简单！** 脚本会自动生成:
- ✅ 完整的实验报告 (`experiment_report.md`)
- ✅ mAP vs FPS散点图 (`map_vs_fps.png`) 
- ✅ 其他可视化图表

---

## 📚 实验内容

### 对比的四种模型
1. **R-CNN** (2014) - 基于候选区域的经典检测模型
2. **Fast R-CNN** (2015) - 改进的单阶段训练模型
3. **Faster R-CNN** (2016) - 使用RPN的端到端模型
4. **YOLOv5** (2020) - 真正的端到端实时检测模型

### 评估指标
- **mAP** (mean Average Precision) - 检测精度
- **FPS** (Frames Per Second) - 推理速度
- **参数量** - 模型大小
- **训练时间** - 训练耗时

---

## 📁 项目结构
```
.
├── data/                    # 数据集目录
│   ├── VOC/                # Pascal VOC数据集
│   ├── BCCD/               # BCCD数据集
│   └── download_data.py    # 数据集下载脚本
├── models/                  # 模型定义
│   ├── rcnn.py
│   ├── fast_rcnn.py
│   ├── faster_rcnn.py
│   └── yolov5.py
├── train/                   # 训练脚本
│   ├── train_rcnn.py
│   ├── train_fast_rcnn.py
│   ├── train_faster_rcnn.py
│   └── train_yolov5.py
├── evaluate/                # 评估脚本
│   ├── evaluate_rcnn.py
│   ├── evaluate_fast_rcnn.py
│   ├── evaluate_faster_rcnn.py
│   └── evaluate_yolov5.py
├── results/                 # 实验结果
│   ├── checkpoints/        # 模型权重
│   ├── logs/               # 训练日志
│   └── metrics/            # 性能指标
├── visualization/           # 可视化脚本
│   ├── plot_comparison.py  # 绘制对比图
│   └── generate_report.py  # 生成报告
├── utils/                   # 工具函数
│   ├── metrics.py          # mAP计算
│   ├── dataset.py          # 数据加载
│   └── common.py           # 通用函数
├── requirements.txt         # 依赖包
└── report.md               # 实验报告模板
```

---

## 📊 预期结果示例

| 模型 | mAP | FPS | 参数量(M) | 推理时间 |
|------|-----|-----|-----------|----------|
| R-CNN | 0.586 | 0.05 | 134 | 20000ms |
| Fast R-CNN | 0.686 | 0.5 | 134 | 2000ms |
| Faster R-CNN | 0.732 | 5.0 | 137 | 200ms |
| YOLOv5s | 0.671 | 45.0 | 7.2 | 22ms |

**关键发现:**
- 🚀 YOLOv5最快（45 FPS），参数最少（7.2M）
- 🎯 Faster R-CNN精度最高（mAP=0.732）
- ⚖️ Faster R-CNN速度与精度平衡最好

---

## 📖 三种使用方式

### 方式1️⃣: 快速演示（推荐）⭐

**适用于**: 时间紧、无GPU、快速查看结果

```bash
python quick_demo.py
```

- ⏱️ 耗时: 3分钟
- 💻 要求: CPU即可
- ✅ 输出: 完整报告+图表

---

### 方式2️⃣: 预训练模型评估

**适用于**: 想使用真实模型但不想训练

```bash
# 评估（会自动下载预训练权重）
python evaluate/evaluate_all.py

# 生成图表和报告
python visualization/plot_comparison.py
python visualization/generate_report.py
```

- ⏱️ 耗时: 20分钟
- 💻 要求: CPU即可，GPU更快
- ✅ 输出: 真实模型评估结果

---

### 方式3️⃣: 完整训练流程

**适用于**: 有GPU和时间，想完整体验

```bash
# 1. 下载数据集
python data/download_data.py --dataset bccd

# 2. 训练Faster R-CNN（约2小时）
python train/train_faster_rcnn.py --epochs 50

# 3. 训练YOLOv5（约1小时）
python train/train_yolov5.py --epochs 50

# 4. 评估所有模型
python evaluate/evaluate_all.py

# 5. 生成报告
python visualization/plot_comparison.py
python visualization/generate_report.py
```

- ⏱️ 耗时: 3-5小时
- 💻 要求: GPU（4GB+ VRAM）
- ✅ 输出: 完整训练和评估

---

## 📦 输出文件

### 作业提交必需 ⭐⭐

1. **实验报告** 
   - 文件: `results/metrics/experiment_report.md`
   - 内容: 完整报告，包含表格、图表、分析
   - 可转为PDF提交

2. **散点图**
   - 文件: `results/visualizations/map_vs_fps.png`
   - 内容: mAP vs FPS对比（作业核心要求）

### 额外图表（加分项）

- `parameters_comparison.png` - 参数量对比
- `metrics_radar.png` - 综合性能雷达图
- `inference_time.png` - 推理时间对比

---

## 💡 实验重点问题

### "端到端结构更快但精度下降"的原因是什么？

**报告中已包含详细分析:**

✅ **速度更快的原因:**
1. 单阶段检测，无需候选框生成
2. 一次前向传播完成检测
3. 可并行处理全图
4. 网络更轻量

❌ **精度下降的原因:**
1. 网格划分导致定位精度受限
2. 密集目标处理能力较弱
3. 特征复用度低
4. 难样本学习困难

👉 **详见生成的报告第5节**

---

## 🔧 环境配置

### 最低要求（演示模式）
- Python 3.7+
- 2GB RAM
- CPU

### 推荐配置（完整训练）
- Python 3.8+
- 8GB+ RAM
- NVIDIA GPU (4GB+ VRAM)
- CUDA 11.0+

### 安装依赖
```bash
pip install -r requirements.txt
```

或使用国内镜像加速:
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 🐛 常见问题

### Q1: 没有GPU怎么办？
**A:** 直接运行 `python quick_demo.py`，无需GPU

### Q2: 如何转换为PDF？
**A:** 
```bash
# 方法1: 使用pandoc
pandoc experiment_report.md -o report.pdf

# 方法2: VS Code插件 "Markdown PDF"
```

### Q3: CUDA out of memory?
**A:** 编辑 `config.yaml`，减小 `batch_size` 到 2 或 4

### Q4: 训练时间太长？
**A:** 
- 使用BCCD数据集（最小）
- 减少epochs到30轮
- 或使用快速演示模式

---

## 📚 参考资料

### 详细文档
- 📖 **QUICKSTART.md** - 快速开始指南
- 📋 **PROJECT_OVERVIEW.md** - 项目总览
- ⚙️ **config.yaml** - 配置文件说明

### 原始论文
1. R-CNN (CVPR 2014)
2. Fast R-CNN (ICCV 2015)
3. Faster R-CNN (NIPS 2015)
4. YOLO (CVPR 2016)
5. YOLOv5: https://github.com/ultralytics/yolov5

---

## ✅ 作业提交检查清单

- [ ] 运行成功（快速演示或完整训练）
- [ ] 生成 `experiment_report.md`
- [ ] 生成 `map_vs_fps.png`
- [ ] 阅读并理解报告内容
- [ ] (可选) 转换为PDF
- [ ] (可选) 添加个人心得
- [ ] 提交报告 + 散点图

**预计用时**: 10分钟（演示模式）或 3-5小时（完整训练）

---

## 🎓 学习目标

通过本实验，你将:
- ✅ 理解目标检测的演进历程
- ✅ 掌握Two-stage vs One-stage的区别
- ✅ 理解速度-精度权衡
- ✅ 学会使用PyTorch训练检测模型
- ✅ 掌握模型评估方法（mAP计算）
- ✅ 理解工程实践中的模型选择

---

## 🆘 需要帮助？

1. **环境检查**: 运行 `python check_environment.py`
2. **快速指南**: 查看 `QUICKSTART.md`
3. **项目总览**: 查看 `PROJECT_OVERVIEW.md`
4. **配置问题**: 检查 `config.yaml`

---

## 🌟 项目特色

- ✨ **开箱即用**: 一键生成完整报告
- 🚀 **快速演示**: 3分钟完成作业
- 📊 **丰富可视化**: 4种对比图表
- 🇨🇳 **中文支持**: 图表和报告全中文
- 💪 **灵活配置**: 支持多种数据集和模型
- 🎯 **完整流程**: 从训练到评估到报告

---

**祝你实验顺利！🎉**

有任何问题，参考上述文档或运行 `python check_environment.py` 检查环境。
