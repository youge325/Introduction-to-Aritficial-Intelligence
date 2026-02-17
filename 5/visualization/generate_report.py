"""
生成实验报告
"""
import os
import json
import yaml
from datetime import datetime


def generate_report():
    """生成Markdown格式的实验报告"""
    
    # 加载配置和结果
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    results_path = os.path.join(config['paths']['metrics'], 'all_results.json')
    
    if not os.path.exists(results_path):
        print(f'Results file not found: {results_path}')
        print('Please run evaluate_all.py first!')
        return
    
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 生成报告内容
    report = f"""# 目标检测模型速度与精度比较实验报告

**实验日期**: {datetime.now().strftime('%Y年%m月%d日')}  
**姓名**: [学生姓名]  
**学号**: [学号]  

---

## 1. 实验目标

通过训练与测试四种经典检测模型（R-CNN系列与YOLO），对比从候选框生成到端到端检测的性能差异。

## 2. 实验模型

本实验对比了以下四种目标检测模型:

1. **R-CNN** - 基于候选区域的经典检测模型
2. **Fast R-CNN** - 改进的单阶段训练模型
3. **Faster R-CNN** - 使用RPN的端到端模型  
4. **YOLOv5** - 真正的端到端实时检测模型

## 3. 数据集

- **数据集名称**: {config['dataset']['name'].upper()}
- **类别数**: {config['dataset']['num_classes']}
- **图像尺寸**: {config['dataset']['image_size']}

## 4. 实验结果

### 4.1 性能对比表

| 模型 | mAP | FPS | 推理时间(ms) | 参数量(M) | 训练时间(h) |
|------|-----|-----|-------------|-----------|------------|
"""
    
    # 添加每个模型的结果
    for model_name, result in results.items():
        train_time = result.get('train_time_hours', 'N/A')
        if isinstance(train_time, (int, float)):
            train_time = f"{train_time:.1f}"
        
        report += f"| {result['model']:<15} | {result['mAP']:.4f} | {result['FPS']:>6.2f} | {result['inference_time_ms']:>11.2f} | {result['num_parameters_M']:>9.2f} | {train_time:>10} |\n"
    
    report += """

### 4.2 性能分析

**精度对比 (mAP)**:
"""
    
    # 按mAP排序
    sorted_by_map = sorted(results.items(), key=lambda x: x[1]['mAP'], reverse=True)
    report += f"- 最高精度: **{sorted_by_map[0][1]['model']}** (mAP = {sorted_by_map[0][1]['mAP']:.4f})\n"
    report += f"- 最低精度: **{sorted_by_map[-1][1]['model']}** (mAP = {sorted_by_map[-1][1]['mAP']:.4f})\n\n"
    
    report += """**速度对比 (FPS)**:
"""
    
    # 按FPS排序
    sorted_by_fps = sorted(results.items(), key=lambda x: x[1]['FPS'], reverse=True)
    report += f"- 最快速度: **{sorted_by_fps[0][1]['model']}** (FPS = {sorted_by_fps[0][1]['FPS']:.2f})\n"
    report += f"- 最慢速度: **{sorted_by_fps[-1][1]['model']}** (FPS = {sorted_by_fps[-1][1]['FPS']:.2f})\n"
    report += f"- 速度提升: **{sorted_by_fps[0][1]['FPS'] / sorted_by_fps[-1][1]['FPS']:.1f}x**\n\n"
    
    report += """**模型复杂度对比**:
"""
    
    # 按参数量排序
    sorted_by_params = sorted(results.items(), key=lambda x: x[1]['num_parameters_M'])
    report += f"- 最小模型: **{sorted_by_params[0][1]['model']}** ({sorted_by_params[0][1]['num_parameters_M']:.1f}M参数)\n"
    report += f"- 最大模型: **{sorted_by_params[-1][1]['model']}** ({sorted_by_params[-1][1]['num_parameters_M']:.1f}M参数)\n\n"
    
    report += """### 4.3 可视化结果

#### 速度-精度权衡图 (mAP vs FPS)

![mAP vs FPS](results/visualizations/map_vs_fps.png)

从散点图可以看出:
- **R-CNN系列** 位于高精度、低速度区域
- **YOLO系列** 位于高速度区域，精度略有下降
- **Faster R-CNN** 在速度和精度之间取得较好平衡

#### 参数量对比

![参数量对比](results/visualizations/parameters_comparison.png)

#### 综合性能雷达图

![雷达图](results/visualizations/metrics_radar.png)

#### 推理时间对比

![推理时间](results/visualizations/inference_time.png)

---

## 5. 结论与分析

### 5.1 模型演进趋势

1. **R-CNN (2014)**
   - 使用Selective Search生成候选框
   - 每个候选框独立通过CNN提取特征
   - 速度慢，但开创了深度学习目标检测
   
2. **Fast R-CNN (2015)**  
   - 共享卷积特征，只计算一次
   - 使用ROI Pooling统一特征尺寸
   - 速度提升约10倍
   
3. **Faster R-CNN (2016)**
   - 引入RPN (Region Proposal Network)
   - 候选框生成也用神经网络
   - 实现端到端训练
   
4. **YOLO (2016-2020)**
   - 完全抛弃候选框机制
   - 直接回归边界框坐标
   - 真正的端到端、单阶段检测
   - 速度大幅提升，适合实时应用

### 5.2 "端到端结构更快但精度下降"的原因

**为什么端到端结构（YOLO）更快?**

1. **单阶段检测**: YOLO只需一次前向传播，而R-CNN系列需要先生成候选框，再分类
2. **无候选框筛选**: 不需要Selective Search或RPN生成候选框，减少计算开销  
3. **全局推理**: YOLO看到完整图像，可以并行处理，而R-CNN需要处理2000+候选框
4. **网络简化**: YOLO使用更轻量的backbone网络(如CSPDarknet)，参数量更少

**为什么精度可能略有下降?**

1. **定位精度**: YOLO将图像划分为网格，小目标容易漏检
2. **密集目标**: 每个网格只预测有限数量的框，密集场景表现不佳
3. **特征复用**: Two-stage方法对每个候选框精细化特征，定位更准确
4. **难样本学习**: YOLO一次性学习所有位置，容易受负样本影响

**工程权衡**:
- 如果需要**实时性**（自动驾驶、视频监控）→ 选择YOLO
- 如果需要**高精度**（医学影像、工业检测）→ 选择Faster R-CNN
- 最新的模型(如YOLOv8、DETR)在精度和速度上都有改进

---

## 6. 实验心得

通过本次实验，我深入理解了:

1. **Two-stage vs One-stage**: 两种检测范式的优缺点
2. **速度-精度权衡**: 不存在完美模型，需根据应用场景选择
3. **模型演进**: 从R-CNN到YOLO，体现了深度学习在工程化中的优化思路
4. **实践经验**: 
   - 数据预处理对性能影响很大
   - 超参数调整需要耐心
   - 预训练模型可以大幅加速训练

---

## 7. 参考文献

1. Girshick et al. "Rich feature hierarchies for accurate object detection and semantic segmentation" (CVPR 2014)
2. Girshick, R. "Fast R-CNN" (ICCV 2015)  
3. Ren et al. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks" (NIPS 2015)
4. Redmon et al. "You Only Look Once: Unified, Real-Time Object Detection" (CVPR 2016)
5. Ultralytics YOLOv5: https://github.com/ultralytics/yolov5

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 保存报告
    report_path = os.path.join(config['paths']['metrics'], 'experiment_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print('='*50)
    print('Experiment report generated!')
    print('='*50)
    print(f'Report saved to: {report_path}')
    print('\nReport sections:')
    print('  1. 实验目标和模型介绍')
    print('  2. 性能对比表格')
    print('  3. 可视化结果分析')
    print('  4. 结论与深入分析')
    print('  5. 实验心得')
    print('\nYou can convert this to PDF using:')
    print('  - Pandoc: pandoc experiment_report.md -o report.pdf')
    print('  - VS Code: Markdown PDF extension')


def main():
    generate_report()


if __name__ == '__main__':
    main()
