"""超参数调优实验"""
import argparse
import os
import json
import itertools
import numpy as np
import gymnasium as gym
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from algorithms import DQN, DDPG, PPO, SAC
from config import (
    COMMON_CONFIG, ENV_CONFIGS, HYPERPARAMETER_SEARCH_SPACE,
    DQN_CONFIG, DDPG_CONFIG, PPO_CONFIG, SAC_CONFIG
)


def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def create_agent(algo_name, env, config, device):
    """创建智能体"""
    state_dim = env.observation_space.shape[0]
    
    if algo_name == 'dqn':
        action_dim = env.action_space.n
        return DQN(state_dim, action_dim, config, device)
    elif algo_name == 'ddpg':
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])
        return DDPG(state_dim, action_dim, config, device, max_action)
    elif algo_name == 'ppo':
        action_dim = env.action_space.n
        return PPO(state_dim, action_dim, config, device)
    elif algo_name == 'sac':
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])
        return SAC(state_dim, action_dim, config, device, max_action)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")


def quick_train(agent, env, max_episodes, algo_name):
    """快速训练（用于超参数搜索）"""
    episode_rewards = []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 选择动作
            if algo_name == 'ppo':
                action, extra = agent.select_action(state)
                value, log_prob = extra if extra else (None, None)
            else:
                action = agent.select_action(state)
            
            # 执行
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储
            if algo_name == 'ppo':
                agent.store_transition(state, action, reward, value, log_prob, done)
            else:
                agent.store_transition(state, action, reward, next_state, done)
            
            # 更新
            if algo_name != 'ppo':
                agent.update()
            
            episode_reward += reward
            state = next_state
        
        # PPO在episode结束后更新
        if algo_name == 'ppo':
            agent.update(next_state)
        
        episode_rewards.append(episode_reward)
    
    return episode_rewards


def grid_search(algo_name, env_name, device='cpu', n_trials=3, quick_episodes=100):
    """网格搜索超参数"""
    print(f"\n{'='*60}")
    print(f"Hyperparameter Tuning for {algo_name.upper()} on {env_name}")
    print(f"{'='*60}\n")
    
    # 获取搜索空间
    search_space = HYPERPARAMETER_SEARCH_SPACE.get(algo_name, {})
    
    if not search_space:
        print(f"No search space defined for {algo_name}")
        return
    
    # 生成所有超参数组合
    param_names = list(search_space.keys())
    param_values = list(search_space.values())
    combinations = list(itertools.product(*param_values))
    
    print(f"Testing {len(combinations)} hyperparameter combinations")
    print(f"Each combination will be tested {n_trials} times\n")
    
    # 存储结果
    results = []
    
    # 获取基础配置
    if algo_name == 'dqn':
        base_config = DQN_CONFIG.copy()
    elif algo_name == 'ddpg':
        base_config = DDPG_CONFIG.copy()
    elif algo_name == 'ppo':
        base_config = PPO_CONFIG.copy()
    elif algo_name == 'sac':
        base_config = SAC_CONFIG.copy()
    
    # 测试每个组合
    for combo_idx, combo in enumerate(tqdm(combinations, desc="Combinations")):
        # 创建配置
        config = base_config.copy()
        combo_dict = dict(zip(param_names, combo))
        config.update(combo_dict)
        
        # 多次试验
        trial_rewards = []
        
        for trial in range(n_trials):
            set_seed(COMMON_CONFIG['seed'] + trial)
            
            env = gym.make(env_name)
            agent = create_agent(algo_name, env, config, device)
            
            # 快速训练
            episode_rewards = quick_train(agent, env, quick_episodes, algo_name)
            
            # 计算性能指标
            final_performance = np.mean(episode_rewards[-20:])
            trial_rewards.append(final_performance)
            
            env.close()
        
        # 记录结果
        mean_performance = np.mean(trial_rewards)
        std_performance = np.std(trial_rewards)
        
        result = {
            'params': combo_dict,
            'mean_reward': mean_performance,
            'std_reward': std_performance,
            'all_rewards': trial_rewards
        }
        results.append(result)
    
    # 排序结果
    results.sort(key=lambda x: x['mean_reward'], reverse=True)
    
    # 保存结果
    save_dir = f'hyperparameter_tuning/{algo_name}_{env_name}'
    os.makedirs(save_dir, exist_ok=True)
    
    with open(f'{save_dir}/results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # 打印最佳结果
    print("\n" + "="*60)
    print("Top 5 Hyperparameter Configurations:")
    print("="*60)
    
    for i, result in enumerate(results[:5], 1):
        print(f"\nRank {i}:")
        print(f"Mean Reward: {result['mean_reward']:.2f} ± {result['std_reward']:.2f}")
        print("Parameters:")
        for param, value in result['params'].items():
            print(f"  {param}: {value}")
    
    # 可视化
    visualize_hyperparameter_effects(results, param_names, save_dir)
    
    return results


def visualize_hyperparameter_effects(results, param_names, save_dir):
    """可视化超参数影响"""
    
    # 为每个超参数创建箱线图
    n_params = len(param_names)
    fig, axes = plt.subplots(1, n_params, figsize=(5*n_params, 4))
    
    if n_params == 1:
        axes = [axes]
    
    fig.suptitle('Hyperparameter Effects on Performance', fontsize=14, fontweight='bold')
    
    for ax, param_name in zip(axes, param_names):
        # 按参数值分组
        param_groups = {}
        
        for result in results:
            param_value = result['params'][param_name]
            if param_value not in param_groups:
                param_groups[param_value] = []
            param_groups[param_value].append(result['mean_reward'])
        
        # 绘制箱线图
        positions = list(range(len(param_groups)))
        data = [param_groups[val] for val in sorted(param_groups.keys())]
        labels = [str(val) for val in sorted(param_groups.keys())]
        
        bp = ax.boxplot(data, positions=positions, labels=labels, patch_artist=True)
        
        # 美化
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        ax.set_xlabel(param_name)
        ax.set_ylabel('Mean Reward')
        ax.set_title(f'Effect of {param_name}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/hyperparameter_effects.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved visualization: {save_dir}/hyperparameter_effects.png")
    plt.close()
    
    # 创建热力图（如果有2个参数）
    if len(param_names) == 2:
        create_heatmap(results, param_names, save_dir)


def create_heatmap(results, param_names, save_dir):
    """创建超参数热力图"""
    param1_name, param2_name = param_names[:2]
    
    # 提取唯一值
    param1_values = sorted(set(r['params'][param1_name] for r in results))
    param2_values = sorted(set(r['params'][param2_name] for r in results))
    
    # 创建矩阵
    matrix = np.zeros((len(param2_values), len(param1_values)))
    
    for result in results:
        p1_val = result['params'][param1_name]
        p2_val = result['params'][param2_name]
        
        i = param1_values.index(p1_val)
        j = param2_values.index(p2_val)
        
        matrix[j, i] = result['mean_reward']
    
    # 绘制热力图
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, 
                xticklabels=[str(v) for v in param1_values],
                yticklabels=[str(v) for v in param2_values],
                annot=True, fmt='.2f', cmap='YlOrRd')
    
    plt.xlabel(param1_name)
    plt.ylabel(param2_name)
    plt.title('Hyperparameter Heatmap')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/hyperparameter_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"Saved heatmap: {save_dir}/hyperparameter_heatmap.png")
    plt.close()


def random_search(algo_name, env_name, device='cpu', n_samples=20, n_trials=3, quick_episodes=100):
    """随机搜索超参数"""
    print(f"\n{'='*60}")
    print(f"Random Hyperparameter Search for {algo_name.upper()}")
    print(f"{'='*60}\n")
    
    search_space = HYPERPARAMETER_SEARCH_SPACE.get(algo_name, {})
    
    if not search_space:
        print(f"No search space defined for {algo_name}")
        return
    
    # 获取基础配置
    if algo_name == 'dqn':
        base_config = DQN_CONFIG.copy()
    elif algo_name == 'ddpg':
        base_config = DDPG_CONFIG.copy()
    elif algo_name == 'ppo':
        base_config = PPO_CONFIG.copy()
    elif algo_name == 'sac':
        base_config = SAC_CONFIG.copy()
    
    results = []
    
    for sample_idx in tqdm(range(n_samples), desc="Random Samples"):
        # 随机选择超参数
        config = base_config.copy()
        combo_dict = {}
        
        for param_name, param_values in search_space.items():
            combo_dict[param_name] = np.random.choice(param_values)
        
        config.update(combo_dict)
        
        # 测试
        trial_rewards = []
        for trial in range(n_trials):
            set_seed(COMMON_CONFIG['seed'] + sample_idx * n_trials + trial)
            
            env = gym.make(env_name)
            agent = create_agent(algo_name, env, config, device)
            
            episode_rewards = quick_train(agent, env, quick_episodes, algo_name)
            final_performance = np.mean(episode_rewards[-20:])
            trial_rewards.append(final_performance)
            
            env.close()
        
        result = {
            'params': combo_dict,
            'mean_reward': np.mean(trial_rewards),
            'std_reward': np.std(trial_rewards),
            'all_rewards': trial_rewards
        }
        results.append(result)
    
    # 保存和显示
    results.sort(key=lambda x: x['mean_reward'], reverse=True)
    
    save_dir = f'hyperparameter_tuning/{algo_name}_{env_name}_random'
    os.makedirs(save_dir, exist_ok=True)
    
    with open(f'{save_dir}/results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*60)
    print("Top 5 Configurations:")
    print("="*60)
    
    for i, result in enumerate(results[:5], 1):
        print(f"\nRank {i}:")
        print(f"Mean Reward: {result['mean_reward']:.2f} ± {result['std_reward']:.2f}")
        print("Parameters:")
        for param, value in result['params'].items():
            print(f"  {param}: {value}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter Tuning for RL Algorithms')
    parser.add_argument('--algo', type=str, required=True,
                        choices=['dqn', 'ddpg', 'ppo', 'sac'],
                        help='Algorithm to tune')
    parser.add_argument('--env', type=str, default='CartPole-v1',
                        help='Environment name')
    parser.add_argument('--method', type=str, default='grid',
                        choices=['grid', 'random'],
                        help='Search method')
    parser.add_argument('--n_trials', type=int, default=3,
                        help='Number of trials per configuration')
    parser.add_argument('--quick_episodes', type=int, default=100,
                        help='Episodes for quick evaluation')
    parser.add_argument('--n_samples', type=int, default=20,
                        help='Number of random samples (for random search)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'])
    
    args = parser.parse_args()
    
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    if args.method == 'grid':
        grid_search(args.algo, args.env, device, args.n_trials, args.quick_episodes)
    else:
        random_search(args.algo, args.env, device, args.n_samples, args.n_trials, args.quick_episodes)


if __name__ == '__main__':
    main()
