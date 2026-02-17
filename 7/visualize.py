"""可视化工具 - 绘制学习曲线和算法对比"""
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")


def smooth_curve(data, weight=0.9):
    """平滑曲线"""
    smoothed = []
    last = data[0]
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def load_results(log_dir):
    """加载所有实验结果"""
    results = {}
    
    log_path = Path(log_dir)
    if not log_path.exists():
        print(f"Log directory not found: {log_dir}")
        return results
    
    for run_dir in log_path.iterdir():
        if not run_dir.is_dir():
            continue
        
        results_file = run_dir / 'results.json'
        config_file = run_dir / 'config.json'
        
        if not results_file.exists() or not config_file.exists():
            continue
        
        with open(results_file, 'r') as f:
            run_results = json.load(f)
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        algo_name = config['algo']
        env_name = config['env']
        
        key = f"{algo_name}_{env_name}"
        if key not in results:
            results[key] = []
        
        results[key].append({
            'results': run_results,
            'config': config,
            'run_dir': str(run_dir)
        })
    
    return results


def plot_learning_curves(results, save_dir='results'):
    """绘制学习曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 按环境分组
    env_groups = {}
    for key, runs in results.items():
        env_name = runs[0]['config']['env']
        if env_name not in env_groups:
            env_groups[env_name] = {}
        algo_name = runs[0]['config']['algo']
        env_groups[env_name][algo_name] = runs
    
    # 为每个环境绘制对比图
    for env_name, algos in env_groups.items():
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Learning Curves Comparison - {env_name}', fontsize=16, fontweight='bold')
        
        # 1. Episode Rewards
        ax = axes[0, 0]
        for algo_name, runs in algos.items():
            for run in runs:
                rewards = run['results']['episode_rewards']
                smoothed = smooth_curve(rewards, 0.95)
                ax.plot(smoothed, label=algo_name.upper(), alpha=0.7)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Episode Rewards (Smoothed)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Moving Average (100 episodes)
        ax = axes[0, 1]
        for algo_name, runs in algos.items():
            for run in runs:
                rewards = run['results']['episode_rewards']
                window = 100
                if len(rewards) >= window:
                    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    ax.plot(moving_avg, label=algo_name.upper(), linewidth=2)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Average Reward')
        ax.set_title(f'Moving Average Reward ({window} episodes)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Evaluation Rewards
        ax = axes[1, 0]
        for algo_name, runs in algos.items():
            for run in runs:
                eval_rewards = run['results'].get('eval_rewards', [])
                if eval_rewards:
                    episodes = [x[0] for x in eval_rewards]
                    means = [x[1] for x in eval_rewards]
                    stds = [x[2] for x in eval_rewards]
                    
                    ax.plot(episodes, means, label=algo_name.upper(), marker='o', linewidth=2)
                    ax.fill_between(episodes, 
                                   np.array(means) - np.array(stds),
                                   np.array(means) + np.array(stds),
                                   alpha=0.2)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Evaluation Reward')
        ax.set_title('Evaluation Performance')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Episode Lengths
        ax = axes[1, 1]
        for algo_name, runs in algos.items():
            for run in runs:
                lengths = run['results']['episode_lengths']
                smoothed = smooth_curve(lengths, 0.9)
                ax.plot(smoothed, label=algo_name.upper(), alpha=0.7)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Episode Length')
        ax.set_title('Episode Lengths (Smoothed)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'learning_curves_{env_name}.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: learning_curves_{env_name}.png")
        plt.close()


def plot_algorithm_comparison(results, save_dir='results'):
    """绘制算法性能对比"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 收集数据
    comparison_data = []
    
    for key, runs in results.items():
        algo_name = runs[0]['config']['algo']
        env_name = runs[0]['config']['env']
        
        for run in runs:
            rewards = run['results']['episode_rewards']
            total_time = run['results']['total_time']
            
            # 计算指标
            final_100_avg = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
            max_reward = np.max(rewards)
            convergence_episode = len(rewards)
            
            # 样本效率：达到目标性能的episode数
            target = ENV_CONFIGS.get(env_name, {}).get('target_reward', max_reward * 0.9)
            sample_efficiency = next((i for i, r in enumerate(rewards) if r >= target), len(rewards))
            
            comparison_data.append({
                'Algorithm': algo_name.upper(),
                'Environment': env_name,
                'Final Avg Reward': final_100_avg,
                'Max Reward': max_reward,
                'Training Time (s)': total_time,
                'Sample Efficiency': sample_efficiency,
                'Episodes': convergence_episode
            })
    
    df = pd.DataFrame(comparison_data)
    
    # 为每个环境创建对比图
    for env_name in df['Environment'].unique():
        env_df = df[df['Environment'] == env_name]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Algorithm Comparison - {env_name}', fontsize=16, fontweight='bold')
        
        # 1. Final Performance
        ax = axes[0, 0]
        sns.barplot(data=env_df, x='Algorithm', y='Final Avg Reward', ax=ax)
        ax.set_title('Final Average Reward (Last 100 Episodes)')
        ax.set_ylabel('Reward')
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f')
        
        # 2. Training Time
        ax = axes[0, 1]
        sns.barplot(data=env_df, x='Algorithm', y='Training Time (s)', ax=ax)
        ax.set_title('Total Training Time')
        ax.set_ylabel('Time (seconds)')
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f')
        
        # 3. Sample Efficiency
        ax = axes[1, 0]
        sns.barplot(data=env_df, x='Algorithm', y='Sample Efficiency', ax=ax)
        ax.set_title('Sample Efficiency (Episodes to Target)')
        ax.set_ylabel('Episodes')
        for container in ax.containers:
            ax.bar_label(container, fmt='%.0f')
        
        # 4. Max Reward
        ax = axes[1, 1]
        sns.barplot(data=env_df, x='Algorithm', y='Max Reward', ax=ax)
        ax.set_title('Maximum Achieved Reward')
        ax.set_ylabel('Reward')
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'comparison_{env_name}.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: comparison_{env_name}.png")
        plt.close()
    
    # 保存统计表格
    summary_file = os.path.join(save_dir, 'comparison_summary.csv')
    df.to_csv(summary_file, index=False)
    print(f"\nSaved summary table: {summary_file}")
    
    return df


def plot_loss_curves(results, save_dir='results'):
    """绘制损失曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    for key, runs in results.items():
        algo_name = runs[0]['config']['algo']
        env_name = runs[0]['config']['env']
        
        for i, run in enumerate(runs):
            metrics = run['results'].get('metrics', {})
            
            if not metrics:
                continue
            
            # 确定要绘制的损失
            loss_keys = [k for k in metrics.keys() if 'loss' in k.lower()]
            
            if not loss_keys:
                continue
            
            n_plots = len(loss_keys)
            fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 4))
            
            if n_plots == 1:
                axes = [axes]
            
            fig.suptitle(f'{algo_name.upper()} - {env_name} - Loss Curves', fontsize=14)
            
            for ax, loss_key in zip(axes, loss_keys):
                loss_values = metrics[loss_key]
                smoothed = smooth_curve(loss_values, 0.95)
                
                ax.plot(smoothed, alpha=0.8)
                ax.set_xlabel('Update Step')
                ax.set_ylabel('Loss')
                ax.set_title(loss_key.replace('_', ' ').title())
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, f'loss_{algo_name}_{env_name}_{i}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: loss_{algo_name}_{env_name}_{i}.png")
            plt.close()


def generate_report(results, save_dir='results'):
    """生成实验报告"""
    os.makedirs(save_dir, exist_ok=True)
    
    report_file = os.path.join(save_dir, 'experiment_report.md')
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 深度强化学习算法对比实验报告\n\n")
        f.write("## 实验概述\n\n")
        f.write("本实验对比了四种主流深度强化学习算法的性能:\n\n")
        
        # 算法列表
        algos = set()
        envs = set()
        for key, runs in results.items():
            algos.add(runs[0]['config']['algo'])
            envs.add(runs[0]['config']['env'])
        
        f.write("**算法:**\n")
        for algo in sorted(algos):
            f.write(f"- {algo.upper()}\n")
        
        f.write("\n**环境:**\n")
        for env in sorted(envs):
            f.write(f"- {env}\n")
        
        f.write("\n## 实验结果\n\n")
        
        # 为每个环境生成报告
        for env_name in sorted(envs):
            f.write(f"### {env_name}\n\n")
            
            env_results = {k: v for k, v in results.items() if v[0]['config']['env'] == env_name}
            
            f.write("| 算法 | 最终平均奖励 | 最大奖励 | 训练时间(s) | 样本效率 |\n")
            f.write("|------|------------|---------|------------|----------|\n")
            
            for key, runs in sorted(env_results.items()):
                algo_name = runs[0]['config']['algo']
                
                for run in runs:
                    rewards = run['results']['episode_rewards']
                    total_time = run['results']['total_time']
                    
                    final_avg = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
                    max_reward = np.max(rewards)
                    
                    # 样本效率
                    target = max_reward * 0.9
                    sample_eff = next((i for i, r in enumerate(rewards) if r >= target), len(rewards))
                    
                    f.write(f"| {algo_name.upper()} | {final_avg:.2f} | {max_reward:.2f} | {total_time:.1f} | {sample_eff} |\n")
            
            f.write("\n")
        
        f.write("## 算法分析\n\n")
        
        # 算法优缺点
        analyses = {
            'dqn': {
                '优点': ['样本效率较高（经验回放）', '训练相对稳定', '实现简单'],
                '缺点': ['仅适用于离散动作', '可能高估Q值', '需要较大replay buffer']
            },
            'ddpg': {
                '优点': ['适合连续动作空间', '样本效率高', '确定性策略'],
                '缺点': ['对超参数敏感', '训练不稳定', '容易陷入局部最优']
            },
            'ppo': {
                '优点': ['训练稳定', '实现简单', '适用广泛'],
                '缺点': ['样本效率相对较低', '需要多次epoch', '计算开销大']
            },
            'sac': {
                '优点': ['样本效率高', '训练稳定', '自动调节探索'],
                '缺点': ['实现复杂', '计算开销大', '超参数多']
            }
        }
        
        for algo in sorted(algos):
            if algo in analyses:
                f.write(f"### {algo.upper()}\n\n")
                f.write("**优点:**\n")
                for pro in analyses[algo]['优点']:
                    f.write(f"- {pro}\n")
                f.write("\n**缺点:**\n")
                for con in analyses[algo]['缺点']:
                    f.write(f"- {con}\n")
                f.write("\n")
        
        f.write("## 结论\n\n")
        f.write("根据实验结果，不同算法在不同环境中表现各异。选择算法时应考虑:\n\n")
        f.write("1. **动作空间类型**: 离散选DQN/PPO，连续选DDPG/SAC\n")
        f.write("2. **样本效率要求**: 高样本效率选SAC/DQN\n")
        f.write("3. **稳定性要求**: 稳定训练选PPO/SAC\n")
        f.write("4. **计算资源**: 资源有限选DQN/PPO\n")
    
    print(f"\nGenerated report: {report_file}")


# 导入目标配置（用于计算样本效率）
from config import ENV_CONFIGS


def main():
    parser = argparse.ArgumentParser(description='Visualize RL Training Results')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory containing training logs')
    parser.add_argument('--save_dir', type=str, default='results',
                        help='Directory to save visualizations')
    
    args = parser.parse_args()
    
    print("Loading results...")
    results = load_results(args.log_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"Found {len(results)} experiment runs")
    
    print("\nGenerating visualizations...")
    plot_learning_curves(results, args.save_dir)
    plot_algorithm_comparison(results, args.save_dir)
    plot_loss_curves(results, args.save_dir)
    generate_report(results, args.save_dir)
    
    print(f"\nAll visualizations saved to: {args.save_dir}")


if __name__ == '__main__':
    main()
