"""评估脚本 - 评估训练好的模型"""
import argparse
import os
import json
import gymnasium as gym
import torch
import numpy as np

from algorithms import DQN, DoubleDQN, DDPG, PPO, SAC


def load_agent(run_dir, device='cpu'):
    """加载训练好的智能体"""
    config_path = os.path.join(run_dir, 'config.json')
    model_path = os.path.join(run_dir, 'best_model.pth')
    
    if not os.path.exists(config_path):
        model_path = os.path.join(run_dir, 'final_model.pth')
    
    if not os.path.exists(config_path) or not os.path.exists(model_path):
        raise FileNotFoundError(f"Config or model not found in {run_dir}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    algo_name = config['algo']
    env_name = config['env']
    algo_config = config['algo_config']
    
    # 创建环境
    env = gym.make(env_name)
    
    # 创建智能体
    state_dim = env.observation_space.shape[0]
    
    if algo_name in ['dqn', 'double_dqn']:
        action_dim = env.action_space.n
        if algo_name == 'dqn':
            agent = DQN(state_dim, action_dim, algo_config, device)
        else:
            agent = DoubleDQN(state_dim, action_dim, algo_config, device)
    
    elif algo_name == 'ddpg':
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])
        agent = DDPG(state_dim, action_dim, algo_config, device, max_action)
    
    elif algo_name == 'ppo':
        action_dim = env.action_space.n
        agent = PPO(state_dim, action_dim, algo_config, device)
    
    elif algo_name == 'sac':
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])
        agent = SAC(state_dim, action_dim, algo_config, device, max_action)
    
    # 加载模型
    agent.load(model_path)
    
    env.close()
    
    return agent, env_name, algo_name


def evaluate(agent, env_name, n_episodes=100, render=False, verbose=True):
    """评估智能体"""
    env = gym.make(env_name, render_mode='human' if render else None)
    
    all_rewards = []
    all_lengths = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            if render:
                env.render()
            
            # 选择动作
            if hasattr(agent, 'select_action'):
                action = agent.select_action(state, eval_mode=True)
            else:
                action, _ = agent.select_action(state, eval_mode=True)
            
            # 执行
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)
        
        if verbose and (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{n_episodes}: Reward = {episode_reward:.2f}")
    
    env.close()
    
    # 统计
    mean_reward = np.mean(all_rewards)
    std_reward = np.std(all_rewards)
    mean_length = np.mean(all_lengths)
    
    return {
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_length': mean_length,
        'min_reward': np.min(all_rewards),
        'max_reward': np.max(all_rewards),
        'all_rewards': all_rewards,
        'all_lengths': all_lengths
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Trained RL Agent')
    parser.add_argument('--run_dir', type=str, required=True,
                        help='Directory containing trained model')
    parser.add_argument('--n_episodes', type=int, default=100,
                        help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                        help='Render environment')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'])
    
    args = parser.parse_args()
    
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Loading agent from {args.run_dir}...")
    agent, env_name, algo_name = load_agent(args.run_dir, device)
    
    print(f"\nEvaluating {algo_name.upper()} on {env_name}")
    print(f"Episodes: {args.n_episodes}\n")
    
    results = evaluate(agent, env_name, args.n_episodes, args.render)
    
    print("\n" + "="*60)
    print("Evaluation Results:")
    print("="*60)
    print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Min Reward: {results['min_reward']:.2f}")
    print(f"Max Reward: {results['max_reward']:.2f}")
    print(f"Mean Episode Length: {results['mean_length']:.1f}")
    
    # 保存评估结果
    eval_results_path = os.path.join(args.run_dir, 'eval_results.json')
    with open(eval_results_path, 'w') as f:
        # 转换numpy类型为python类型
        save_results = {
            k: (v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, (np.float32, np.float64)) else v)
            for k, v in results.items()
        }
        json.dump(save_results, f, indent=4)
    
    print(f"\nResults saved to: {eval_results_path}")


if __name__ == '__main__':
    main()
