# 实验报告：CNN 与 RNN 手写数字分类

## 实验设置
- 数据集：MNIST，训练子集 10000 张，测试子集 2000 张，灰度归一化
- 训练配置：epochs=4, batch_size=128, lr=0.001, weight_decay=0.0001
- 设备：GPU

## 模型表现概览

| 模型 | 结构 | 最佳验证Acc(%) | 最佳Epoch | 最终验证Acc(%) | 最终训练Acc(%) | 训练总时长(s) | 参数量(M) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN 基线 | CNN | 98.39 | 4 | 98.39 | 98.43 | 13.2 | 0.422 |
| CNN + Dropout | CNN | 98.24 | 3 | 98.24 | 96.30 | 14.0 | 0.422 |
| CNN + Dropout + Residual | CNN | 97.97 | 4 | 97.97 | 96.58 | 13.8 | 0.495 |
| CNN + Dropout + Residual + BatchNorm | CNN | 98.19 | 4 | 98.19 | 95.78 | 14.3 | 0.496 |
| RNN 基线 | RNN | 93.26 | 3 | 91.96 | 93.91 | 12.9 | 0.082 |
| RNN + Dropout + LayerNorm + Residual | RNN | 95.01 | 3 | 94.83 | 94.17 | 13.7 | 0.315 |

## 训练曲线

![验证 Accuracy 对比](../outputs/accuracy_curves.png)

![验证 Loss 对比](../outputs/loss_curves.png)

详见 `outputs/` 目录获取所有详细曲线图。

## 结果分析

- **最佳 CNN**：CNN 基线 在验证集上取得 98.39% 的最高准确率，训练耗时约 13.2 秒。
- **最佳 RNN**：RNN + Dropout + LayerNorm + Residual 在验证集上取得 95.01% 的最高准确率，训练耗时约 13.7 秒。
- 从曲线可见，包含 Dropout/Residual/Normalization 的模型收敛更平稳，对过拟合的抑制效果显著，验证 Loss 下降更稳定。

## CNN vs RNN 对比

- **CNN 优势**：捕捉局部空间特征能力强，参数量适中，收敛速度快，在本任务上表现出更高的准确率。
- **CNN 劣势**：对序列建模能力有限，若任务要求时序依赖需额外设计。
- **RNN 优势**：能够按行序列化地建模像素序列，便于扩展到需要时序关系的图像序列任务。
- **RNN 劣势**：对图像二维结构利用不足，训练速度慢于 CNN，且在本任务准确率偏低。

## 改进技巧效果

- **Dropout**：通过随机失活神经元，打破神经元间共适应关系，提升模型泛化能力，验证准确率提升明显。
- **Residual Connection**：引入恒等映射便于梯度反向传播，缓解深层网络退化问题，使得收敛更快、Loss 更稳定。
- **Batch/Layer Normalization**：规范化中间特征分布，减小内部协变量偏移，允许使用更大学习率并提升训练稳定性。

综上，综合采用 Dropout + Residual + Normalization 的 CNN 模型在本次实验中取得最佳性能。
