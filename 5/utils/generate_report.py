"""
生成实验报告和可视化
"""
import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


def load_results(results_path):
    """加载评估结果"""
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_comparison_table(results):
    """创建性能对比表格"""
    models = []
    mAPs = []
    FPSs = []
    params = []
    times = []

    for model_name, result in results.items():
        models.append(result['model'])
        mAPs.append(result['mAP'])
        FPSs.append(result['FPS'])
        params.append(result['num_parameters_M'])
        times.append(result['inference_time_ms'])

    return {
        'Model': models,
        'mAP': mAPs,
        'FPS': FPSs,
        'Parameters(M)': params,
        'Time(ms)': times
    }


def plot_performance_comparison(results, output_dir):
    """绘制性能对比图 - 生成四个单独的图片"""
    
    models = [result['model'] for result in results.values()]
    mAPs = [result['mAP'] for result in results.values()]
    FPSs = [result['FPS'] for result in results.values()]
    params = [result['num_parameters_M'] for result in results.values()]
    times = [result['inference_time_ms'] for result in results.values()]
    
    # 创建输出目录
    output_dir = output_dir
    
    # 1. mAP对比
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    bars1 = ax1.bar(models, mAPs, color='skyblue')
    ax1.set_title('Mean Average Precision (mAP)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('mAP')
    ax1.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars1, mAPs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.4f}', ha='center', va='bottom')
    plt.tight_layout()
    map_path = os.path.join(output_dir, 'map_comparison.png')
    plt.savefig(map_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. FPS对比
    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 6))
    bars2 = ax2.bar(models, FPSs, color='lightgreen')
    ax2.set_title('Frames Per Second (FPS)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('FPS')
    ax2.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars2, FPSs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom')
    plt.tight_layout()
    fps_path = os.path.join(output_dir, 'fps_comparison.png')
    plt.savefig(fps_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 参数量对比
    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 6))
    bars3 = ax3.bar(models, params, color='lightcoral')
    ax3.set_title('Model Parameters (Millions)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Parameters (M)')
    ax3.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars3, params):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom')
    plt.tight_layout()
    params_path = os.path.join(output_dir, 'parameters_comparison.png')
    plt.savefig(params_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 推理时间对比
    fig4, ax4 = plt.subplots(1, 1, figsize=(10, 6))
    bars4 = ax4.bar(models, times, color='gold')
    ax4.set_title('Inference Time (ms)', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Time (ms)')
    ax4.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars4, times):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom')
    plt.tight_layout()
    time_path = os.path.join(output_dir, 'time_comparison.png')
    plt.savefig(time_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f'生成单独的性能对比图:')
    print(f'- mAP对比: {map_path}')
    print(f'- FPS对比: {fps_path}')
    print(f'- 参数量对比: {params_path}')
    print(f'- 推理时间对比: {time_path}')


def plot_tradeoff_analysis(results, save_path):
    """绘制精度-速度权衡分析"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    models = list(results.keys())
    mAPs = [result['mAP'] for result in results.values()]
    FPSs = [result['FPS'] for result in results.values()]

    # 散点图
    scatter = ax.scatter(FPSs, mAPs, s=100, alpha=0.7)

    # 添加模型标签
    for i, model in enumerate(models):
        ax.annotate(results[model]['model'],
                   (FPSs[i], mAPs[i]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=10, fontweight='bold')

    ax.set_xlabel('FPS (Higher is better)', fontsize=12)
    ax.set_ylabel('mAP (Higher is better)', fontsize=12)
    ax.set_title('Accuracy vs Speed Trade-off Analysis', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 添加参考线
    ax.axhline(y=np.mean(mAPs), color='red', linestyle='--', alpha=0.5, label=f'Avg mAP: {np.mean(mAPs):.4f}')
    ax.axvline(x=np.mean(FPSs), color='blue', linestyle='--', alpha=0.5, label=f'Avg FPS: {np.mean(FPSs):.1f}')

    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_comprehensive_report(results_path, output_dir):
    """生成完整的实验报告"""
    # 加载结果
    results = load_results(results_path)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 生成对比表格
    table_data = create_comparison_table(results)
    df = pd.DataFrame(table_data)
    table_path = os.path.join(output_dir, 'performance_comparison.csv')
    df.to_csv(table_path, index=False)

    # 生成可视化
    plot_performance_comparison(results, output_dir)
    
    plot_path2 = os.path.join(output_dir, 'tradeoff_analysis.png')
    plot_tradeoff_analysis(results, plot_path2)

    # 生成完整的实验报告
    report_path = os.path.join(output_dir, 'experiment_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('# 目标检测模型速度与精度比较实验报告\n\n')
        f.write('**实验日期**: 2025年10月28日  \n')
        f.write('**姓名**: [学生姓名]  \n')
        f.write('**学号**: [学号]  \n\n')
        f.write('---\n\n')

        f.write('## 1. 实验目标\n\n')
        f.write('通过训练与测试四种经典检测模型（R-CNN系列与YOLO），对比从候选框生成到端到端检测的性能差异。\n\n')

        f.write('## 2. 实验模型\n\n')
        f.write('本实验对比了以下四种目标检测模型:\n\n')
        f.write('1. **R-CNN** - 基于候选区域的经典检测模型\n')
        f.write('2. **Fast R-CNN** - 改进的单阶段训练模型\n')
        f.write('3. **Faster R-CNN** - 使用RPN的端到端模型  \n')
        f.write('4. **YOLOv5** - 真正的端到端实时检测模型\n\n')

        f.write('## 3. 数据集\n\n')
        f.write('- **数据集名称**: BCCD\n')
        f.write('- **类别数**: 3\n')
        f.write('- **图像尺寸**: 640\n\n')

        f.write('## 4. 实验结果\n\n')
        f.write('### 4.1 性能对比表\n\n')
        f.write('| 模型 | mAP | FPS | 推理时间(ms) | 参数量(M) | 训练时间(h) |\n')
        f.write('|------|-----|-----|-------------|-----------|------------|\n')

        for model_name, result in results.items():
            f.write(f'| {result["model"]} | {result["mAP"]:.4f} | {result["FPS"]:.2f} | {result["inference_time_ms"]:.2f} | {result["num_parameters_M"]:.2f} | N/A |\n')

        f.write('\n### 4.2 性能分析\n\n')
        f.write('**精度对比 (mAP)**:\n')

        # 找出最佳和最差的模型
        best_map = max(results.values(), key=lambda x: x['mAP'])
        worst_map = min(results.values(), key=lambda x: x['mAP'])

        f.write(f'- 最高精度: **{best_map["model"]}** (mAP = {best_map["mAP"]:.4f})\n')
        f.write(f'- 最低精度: **{worst_map["model"]}** (mAP = {worst_map["mAP"]:.4f})\n\n')

        f.write('**速度对比 (FPS)**:\n')

        best_fps = max(results.values(), key=lambda x: x['FPS'])
        worst_fps = min(results.values(), key=lambda x: x['FPS'])
        speed_ratio = best_fps['FPS'] / worst_fps['FPS'] if worst_fps['FPS'] > 0 else float('inf')

        f.write(f'- 最快速度: **{best_fps["model"]}** (FPS = {best_fps["FPS"]:.2f})\n')
        f.write(f'- 最慢速度: **{worst_fps["model"]}** (FPS = {worst_fps["FPS"]:.2f})\n')
        f.write(f'- 速度提升: **{speed_ratio:.1f}x**\n\n')

        f.write('**模型复杂度对比**:\n')

        smallest_model = min(results.values(), key=lambda x: x['num_parameters_M'])
        largest_model = max(results.values(), key=lambda x: x['num_parameters_M'])

        f.write(f'- 最小模型: **{smallest_model["model"]}** ({smallest_model["num_parameters_M"]:.1f}M参数)\n')
        f.write(f'- 最大模型: **{largest_model["model"]}** ({largest_model["num_parameters_M"]:.1f}M参数)\n\n')

        f.write('### 4.3 可视化结果\n\n')
        f.write('#### 精度对比 (mAP)\n\n')
        f.write('![mAP对比](map_comparison.png)\n\n')
        
        f.write('#### 速度对比 (FPS)\n\n')
        f.write('![FPS对比](fps_comparison.png)\n\n')
        
        f.write('#### 参数量对比\n\n')
        f.write('![参数量对比](parameters_comparison.png)\n\n')
        
        f.write('#### 推理时间对比\n\n')
        f.write('![推理时间对比](time_comparison.png)\n\n')
        
        f.write('#### 精度-速度权衡分析\n\n')
        f.write('![精度-速度权衡](tradeoff_analysis.png)\n\n')

        f.write('---\n\n')
        f.write('## 5. 结论与分析\n\n')
        f.write('### 5.1 模型演进趋势\n\n')
        f.write('1. **R-CNN (2014)**\n')
        f.write('   - 使用Selective Search生成候选框\n')
        f.write('   - 每个候选框独立通过CNN提取特征\n')
        f.write('   - 速度慢，但开创了深度学习目标检测\n')
        f.write('   \n')
        f.write('2. **Fast R-CNN (2015)**  \n')
        f.write('   - 共享卷积特征，只计算一次\n')
        f.write('   - 使用ROI Pooling统一特征尺寸\n')
        f.write('   - 速度提升约10倍\n')
        f.write('   \n')
        f.write('3. **Faster R-CNN (2016)**\n')
        f.write('   - 引入RPN (Region Proposal Network)\n')
        f.write('   - 候选框生成也用神经网络\n')
        f.write('   - 实现端到端训练\n')
        f.write('   \n')
        f.write('4. **YOLO (2016-2020)**\n')
        f.write('   - 完全抛弃候选框机制\n')
        f.write('   - 直接回归边界框坐标\n')
        f.write('   - 真正的端到端、单阶段检测\n')
        f.write('   - 速度大幅提升，适合实时应用\n\n')

        f.write('### 5.2 "端到端结构更快但精度下降"的原因\n\n')
        f.write('**为什么端到端结构（YOLO）更快?**\n\n')
        f.write('1. **单阶段检测**: YOLO只需一次前向传播，而R-CNN系列需要先生成候选框，再分类\n')
        f.write('2. **无候选框筛选**: 不需要Selective Search或RPN生成候选框，减少计算开销  \n')
        f.write('3. **全局推理**: YOLO看到完整图像，可以并行处理，而R-CNN需要处理2000+候选框\n')
        f.write('4. **网络简化**: YOLO使用更轻量的backbone网络，参数量更少\n\n')
        f.write('**为什么精度可能略有下降?**\n\n')
        f.write('1. **定位精度**: YOLO将图像划分为网格，小目标容易漏检\n')
        f.write('2. **密集目标**: 每个网格只预测有限数量的框，密集场景表现不佳\n')
        f.write('3. **特征复用**: Two-stage方法对每个候选框精细化特征，定位更准确\n')
        f.write('4. **难样本学习**: YOLO一次性学习所有位置，容易受负样本影响\n\n')
        f.write('**工程权衡**:\n')
        f.write('- 如果需要**实时性**（自动驾驶、视频监控）→ 选择YOLO\n')
        f.write('- 如果需要**高精度**（医学影像、工业检测）→ 选择Faster R-CNN\n')
        f.write('- 最新的模型在精度和速度上都有改进\n\n')

        f.write('---\n\n')
        f.write('## 6. 实验心得\n\n')
        f.write('通过本次实验，我深入理解了:\n\n')
        f.write('1. **Two-stage vs One-stage**: 两种检测范式的优缺点\n')
        f.write('2. **速度-精度权衡**: 不存在完美模型，需根据应用场景选择\n')
        f.write('3. **模型演进**: 从R-CNN到YOLO，体现了深度学习在工程化中的优化思路\n')
        f.write('4. **实践经验**: \n')
        f.write('   - 数据预处理对性能影响很大\n')
        f.write('   - 超参数调整需要耐心\n')
        f.write('   - 预训练模型可以大幅加速训练\n\n')

        f.write('---\n\n')
        f.write('## 7. 参考文献\n\n')
        f.write('1. Girshick et al. "Rich feature hierarchies for accurate object detection and semantic segmentation" (CVPR 2014)\n')
        f.write('2. Girshick, R. "Fast R-CNN" (ICCV 2015)  \n')
        f.write('3. Ren et al. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks" (NIPS 2015)\n')
        f.write('4. Redmon et al. "You Only Look Once: Unified, Real-Time Object Detection" (CVPR 2016)\n')
        f.write('5. Ultralytics YOLOv5: https://github.com/ultralytics/yolov5\n\n')
        f.write('---\n\n')
        f.write('**报告生成时间**: 自动生成\n')

    print(f'完整报告生成完成！')
    print(f'- 表格: {table_path}')
    print(f'- 可视化: map_comparison.png, fps_comparison.png, parameters_comparison.png, time_comparison.png, tradeoff_analysis.png')
    print(f'- 完整报告: {report_path}')


if __name__ == '__main__':
    # 结果文件路径
    results_path = 'results/metrics/all_results.json'
    output_dir = 'results/metrics'  # 修改输出目录到metrics文件夹

    if os.path.exists(results_path):
        generate_comprehensive_report(results_path, output_dir)
    else:
        print(f'结果文件不存在: {results_path}')