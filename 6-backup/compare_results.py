"""
结果对比和可视化
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def plot_performance_comparison(results_df: pd.DataFrame, output_dir: str = 'results'):
    """
    绘制性能对比图
    
    Args:
        results_df: 结果数据框
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 准备数据
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    embeddings = results_df['embedding'].tolist()
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    # 为每个指标绘制柱状图
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = results_df[metric].tolist()
        
        bars = ax.bar(range(len(embeddings)), values, color='skyblue', edgecolor='black', alpha=0.7)
        
        # 为每个柱子添加数值标签
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}',
                   ha='center', va='bottom', fontsize=10, weight='bold')
        
        ax.set_xlabel('词向量类型', fontsize=12)
        ax.set_ylabel(metric.capitalize(), fontsize=12)
        ax.set_title(f'{metric.upper()} 对比', fontsize=14, weight='bold')
        ax.set_xticks(range(len(embeddings)))
        ax.set_xticklabels(embeddings, rotation=45, ha='right')
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('不同词向量在情感分类任务上的性能对比', fontsize=16, weight='bold')
    plt.tight_layout()
    
    # 保存
    output_path = os.path.join(output_dir, 'performance_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"性能对比图已保存: {output_path}")
    plt.close()


def plot_metrics_heatmap(results_df: pd.DataFrame, output_dir: str = 'results'):
    """
    绘制指标热力图
    
    Args:
        results_df: 结果数据框
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 准备数据
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    data = results_df[metrics].values
    embeddings = results_df['embedding'].tolist()
    
    # 创建热力图
    plt.figure(figsize=(10, 6))
    sns.heatmap(data, annot=True, fmt='.4f', cmap='YlGnBu',
                xticklabels=[m.capitalize() for m in metrics],
                yticklabels=embeddings,
                cbar_kws={'label': '得分'},
                linewidths=0.5)
    
    plt.title('不同词向量的评估指标热力图', fontsize=16, weight='bold', pad=20)
    plt.xlabel('评估指标', fontsize=12)
    plt.ylabel('词向量类型', fontsize=12)
    plt.tight_layout()
    
    # 保存
    output_path = os.path.join(output_dir, 'metrics_heatmap.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"热力图已保存: {output_path}")
    plt.close()


def plot_radar_chart(results_df: pd.DataFrame, output_dir: str = 'results'):
    """
    绘制雷达图
    
    Args:
        results_df: 结果数据框
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    embeddings = results_df['embedding'].tolist()
    
    # 设置角度
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(embeddings)))
    
    for idx, embedding in enumerate(embeddings):
        values = results_df[results_df['embedding'] == embedding][metrics].values[0].tolist()
        values += values[:1]  # 闭合
        
        ax.plot(angles, values, 'o-', linewidth=2, label=embedding, color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.capitalize() for m in metrics], fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
    ax.grid(True)
    
    plt.title('不同词向量性能雷达图', fontsize=16, weight='bold', pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.tight_layout()
    
    # 保存
    output_path = os.path.join(output_dir, 'performance_radar.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"雷达图已保存: {output_path}")
    plt.close()


def generate_summary_report(results_df: pd.DataFrame, output_dir: str = 'results'):
    """
    生成汇总报告
    
    Args:
        results_df: 结果数据框
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    report = []
    report.append("=" * 60)
    report.append("词向量性能对比实验报告")
    report.append("=" * 60)
    report.append("")
    
    # 基本统计
    report.append("1. 实验概述")
    report.append("-" * 60)
    report.append(f"比较的词向量数量: {len(results_df)}")
    report.append(f"词向量类型: {', '.join(results_df['embedding'].tolist())}")
    report.append("")
    
    # 详细结果
    report.append("2. 详细结果")
    report.append("-" * 60)
    report.append(results_df.to_string(index=False))
    report.append("")
    
    # 排名
    report.append("3. 性能排名")
    report.append("-" * 60)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    for metric in metrics:
        sorted_df = results_df.sort_values(by=metric, ascending=False)
        report.append(f"\n{metric.upper()} 排名:")
        for idx, row in sorted_df.iterrows():
            report.append(f"  {row['embedding']}: {row[metric]:.4f}")
    
    report.append("")
    
    # 最佳词向量
    report.append("4. 最佳词向量")
    report.append("-" * 60)
    
    for metric in metrics:
        best_idx = results_df[metric].idxmax()
        best_embedding = results_df.loc[best_idx, 'embedding']
        best_score = results_df.loc[best_idx, metric]
        report.append(f"{metric.capitalize()}: {best_embedding} ({best_score:.4f})")
    
    report.append("")
    report.append("=" * 60)
    
    # 保存报告
    report_text = "\n".join(report)
    output_path = os.path.join(output_dir, 'summary_report.txt')
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("\n" + report_text)
    print(f"\n汇总报告已保存: {output_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("结果对比和可视化")
    print("=" * 60)
    
    # 读取结果
    results_path = 'results/sentiment_classification_results.csv'
    
    if not os.path.exists(results_path):
        print(f"错误: 找不到结果文件 {results_path}")
        print("请先运行 sentiment_classification.py")
        return
    
    results_df = pd.read_csv(results_path)
    print(f"\n加载了 {len(results_df)} 个实验结果")
    
    # 生成可视化
    print("\n生成可视化...")
    plot_performance_comparison(results_df)
    plot_metrics_heatmap(results_df)
    plot_radar_chart(results_df)
    
    # 生成汇总报告
    print("\n生成汇总报告...")
    generate_summary_report(results_df)
    
    print("\n" + "=" * 60)
    print("完成！所有结果已保存到 results/ 目录")
    print("=" * 60)


if __name__ == '__main__':
    main()
