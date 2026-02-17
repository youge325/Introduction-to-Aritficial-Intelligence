# 深度学习实验：CNN 与 RNN 的性能对比

本项目实现了基于 PyTorch 的手写数字分类实验，包括卷积神经网络（CNN）与循环神经网络（RNN）的基线模型及其改进版本。实验记录并对比了不同模型在训练速度、准确率与稳定性上的差异，并分析了 Dropout、Residual Connection 与 Normalization 等技巧的效果。

## 环境准备

```cmd
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 运行实验

```cmd
python -m src.experiment
```

运行结束后，所有模型的历史指标与图像将保存在 `outputs/` 目录，自动生成的实验报告位于 `report/report.md`。

## 目录结构

- `src/`
  - `datasets.py`：数据集加载与预处理
  - `models.py`：CNN 与 RNN 模型定义
  - `training.py`：训练与评估流程
  - `visualization.py`：指标可视化与报告生成
  - `experiment.py`：主脚本，串联整个实验流程
- `outputs/`：训练日志（JSON）与曲线图
- `report/report.md`：实验报告

## 结果概览

实验结束后将在报告中呈现：

- 训练/验证 Loss、Accuracy 曲线
- 基线与改进模型的性能对比表
- CNN 与 RNN 在本任务中的优缺点分析
- Dropout、Residual、Normalization 提升效果的原因总结

欢迎根据课程需求调整超参数、训练轮数或模型结构。
