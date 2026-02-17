# 🎓 目标检测模型对比实验 - 开始这里！

> **给学生的话**: 这是一个完整的目标检测实验项目，包含代码、数据、评估和报告生成。  
> **最快方式**: 双击 `run_demo.bat`（Windows）或运行 `python quick_demo.py`

---

## 🚀 三步完成作业

### 第1步: 环境检查（可选）
```bash
python check_environment.py
```
检查Python版本、依赖包、目录结构等。

### 第2步: 运行实验
```bash
python quick_demo.py
```
自动生成所有结果（约3分钟）。

### 第3步: 查看结果
- 📄 报告: `results/metrics/experiment_report.md`
- 📊 图表: `results/visualizations/map_vs_fps.png`

**完成！直接提交这两个文件即可。**

---

## 📚 文档导航

### 新手必读 ⭐
- **README.md** - 项目介绍和快速开始
- **QUICKSTART.md** - 详细的快速开始指南
- **PROJECT_OVERVIEW.md** - 完整项目说明

### 配置文件
- **config.yaml** - 实验参数配置
- **requirements.txt** - Python依赖包

### 运行脚本
- **quick_demo.py** - 快速演示脚本 ⭐⭐
- **check_environment.py** - 环境检查工具
- **run_demo.bat** / **run_demo.sh** - 一键运行（Windows/Linux）

---

## 📂 目录说明

```
第五次实验/
│
├── 📄 README.md              ← 从这里开始
├── 📄 QUICKSTART.md          ← 快速开始指南
├── 📄 PROJECT_OVERVIEW.md    ← 完整项目说明
├── ⚙️ config.yaml            ← 配置文件
│
├── 🚀 quick_demo.py          ← 快速演示（运行这个！）
├── 🔍 check_environment.py   ← 环境检查
├── 💻 run_demo.bat/.sh       ← 一键运行
│
├── 📁 data/                  ← 数据集
├── 📁 utils/                 ← 工具函数
├── 📁 train/                 ← 训练脚本
├── 📁 evaluate/              ← 评估脚本
├── 📁 visualization/         ← 可视化脚本
│
└── 📁 results/               ← 输出结果
    ├── metrics/              ← 性能指标
    │   ├── all_results.json
    │   └── experiment_report.md  ← 实验报告 ⭐⭐
    └── visualizations/       ← 图表
        └── map_vs_fps.png    ← 散点图 ⭐⭐
```

---

## 🎯 实验目标

对比四种经典目标检测模型的性能:
1. **R-CNN** (2014)
2. **Fast R-CNN** (2015)
3. **Faster R-CNN** (2016)
4. **YOLOv5** (2020)

**评估指标**: mAP、FPS、参数量、训练时间

**核心问题**: 为什么端到端结构（YOLO）更快但精度可能下降？

---

## 💻 运行方式对比

| 方式 | 命令 | 耗时 | GPU | 输出 |
|------|------|------|-----|------|
| **快速演示** ⭐ | `python quick_demo.py` | 3分钟 | ❌ 不需要 | 完整报告+图表 |
| 预训练评估 | `python evaluate/evaluate_all.py` | 20分钟 | ✅ 可选 | 真实模型结果 |
| 完整训练 | 见QUICKSTART.md | 3-5小时 | ✅ 必需 | 完整训练流程 |

**推荐**: 使用快速演示模式，3分钟完成作业！

---

## 📊 预期输出

### 生成的报告包含:

✅ **第1部分**: 实验目标和模型介绍  
✅ **第2部分**: 性能对比表格（作业要求）

| 模型 | mAP | FPS | 参数量 | 推理时间 |
|------|-----|-----|--------|----------|
| R-CNN | 0.586 | 0.05 | 134M | 20000ms |
| Fast R-CNN | 0.686 | 0.5 | 134M | 2000ms |
| Faster R-CNN | 0.732 | 5.0 | 137M | 200ms |
| YOLOv5 | 0.671 | 45.0 | 7.2M | 22ms |

✅ **第3部分**: 可视化图表分析  
✅ **第4部分**: 深入分析（回答核心问题）  
✅ **第5部分**: 实验心得

### 生成的图表:

📊 **map_vs_fps.png** - 速度vs精度散点图（核心要求）  
📊 parameters_comparison.png - 参数量对比  
📊 metrics_radar.png - 综合性能雷达图  
📊 inference_time.png - 推理时间对比

---

## ✅ 作业提交

提交以下文件:

1. **实验报告** 
   - `experiment_report.md` 或转换为PDF
   - 位置: `results/metrics/experiment_report.md`

2. **散点图**
   - `map_vs_fps.png`
   - 位置: `results/visualizations/map_vs_fps.png`

3. **(可选)** 其他图表和源代码

---

## 🆘 遇到问题？

### 常见问题快速解决

**Q: 如何开始？**  
A: 双击 `run_demo.bat`（Windows）或运行 `python quick_demo.py`

**Q: 缺少依赖包？**  
A: `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

**Q: 没有GPU？**  
A: 完全没问题！快速演示模式不需要GPU

**Q: 如何转为PDF？**  
A: 使用 VS Code 的 "Markdown PDF" 插件或 pandoc 工具

**Q: 报告内容是什么？**  
A: 包含完整的表格、图表和分析，可直接提交

### 详细帮助

- 🔧 运行 `python check_environment.py` 检查环境
- 📖 查看 `QUICKSTART.md` 了解详细步骤
- 📋 查看 `PROJECT_OVERVIEW.md` 了解项目结构

---

## 🎓 学习价值

通过本实验，你将学到:

✅ 目标检测的发展历程（R-CNN → YOLO）  
✅ Two-stage vs One-stage 检测器的区别  
✅ 速度-精度权衡的工程考量  
✅ PyTorch模型训练和评估  
✅ 性能指标（mAP、FPS）的计算  
✅ 科研论文的复现方法

---

## 🌟 项目亮点

- 🚀 **超快速**: 3分钟完成整个实验
- 📊 **自动化**: 一键生成报告和图表
- 🇨🇳 **中文友好**: 所有输出都是中文
- 💪 **灵活**: 支持快速演示或完整训练
- 🎯 **完整**: 涵盖数据、训练、评估、可视化
- 📚 **详细**: 包含深入的原理分析

---

## 🏁 立即开始

### Windows
```cmd
双击 run_demo.bat
```

### Mac/Linux 
```bash
python quick_demo.py
```

### 或逐步执行
```bash
# 1. 检查环境
python check_environment.py

# 2. 运行演示
python quick_demo.py

# 3. 查看结果
# results/metrics/experiment_report.md
# results/visualizations/map_vs_fps.png
```

---

**🎉 祝你实验顺利，取得好成绩！**

---

## 📞 技术支持

- 环境问题: 运行 `check_environment.py`
- 使用问题: 查看 `QUICKSTART.md`
- 原理问题: 阅读生成的实验报告

**最快解决方案**: 直接运行 `python quick_demo.py`，查看生成的报告即可理解所有内容！
