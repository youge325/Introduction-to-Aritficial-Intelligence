"""主训练脚本 - 训练和比较不同的深度强化学习算法"""
import argparse
import os
import time
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm

from algorithms import DQN, DoubleDQN, DDPG, PPO, SAC
from utils import Logger
from config import (
    COMMON_CONFIG, ENV_CONFIGS, DQN_CONFIG, DDPG_CONFIG, PPO_CONFIG, SAC_CONFIG
)


def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def create_agent(algo_name, env, config, device):
    """创建智能体"""
    state_dim = env.observation_space.shape[0]
    
    if algo_name == 'dqn':
        action_dim = env.action_space.n
        return DQN(state_dim, action_dim, config, device)
    
    elif algo_name == 'double_dqn':
        action_dim = env.action_space.n
        return DoubleDQN(state_dim, action_dim, config, device)
    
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


def evaluate_agent(agent, env_name, n_episodes=10, render=False):
    """评估智能体性能"""
    eval_env = gym.make(env_name)
    rewards = []
    
    for _ in range(n_episodes):
        state, _ = eval_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            if render:
                eval_env.render()
            
            # 根据算法类型选择动作
            action_result = agent.select_action(state, eval_mode=True)
            # 处理不同算法的返回值
            if isinstance(action_result, tuple):
                action = action_result[0]
            else:
                action = action_result
            
            next_state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
        
        rewards.append(episode_reward)
    
    eval_env.close()
    return np.mean(rewards), np.std(rewards)


def train_dqn_based(agent, env, config, logger, algo_name):
    """训练基于DQN的算法"""
    max_episodes = config['max_episodes']
    eval_interval = COMMON_CONFIG['eval_interval']
    
    best_reward = -float('inf')
    
    for episode in tqdm(range(max_episodes), desc=f"Training {algo_name}"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, reward, next_state, done)
            
            # 更新网络
            metrics = agent.update()
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        # 记录
        epsilon = agent.epsilon if hasattr(agent, 'epsilon') else None
        logger.log_episode(episode, episode_reward, episode_length, epsilon, metrics)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(logger.episode_rewards[-100:]) if len(logger.episode_rewards) >= 100 else np.mean(logger.episode_rewards)
            logger.print_episode(episode + 1, episode_reward, episode_length, avg_reward)
        
        # 评估
        if (episode + 1) % eval_interval == 0:
            mean_reward, std_reward = evaluate_agent(agent, env.spec.id)
            logger.log_eval(episode + 1, mean_reward, std_reward)
            print(f"Evaluation: Mean Reward = {mean_reward:.2f} ± {std_reward:.2f}")
            
            # 保存最佳模型
            if mean_reward > best_reward:
                best_reward = mean_reward
                agent.save(os.path.join(logger.run_dir, 'best_model.pth'))
    
    return agent, logger


def train_ddpg_based(agent, env, config, logger, algo_name):
    """训练基于DDPG的算法（DDPG, SAC）"""
    max_episodes = config['max_episodes']
    eval_interval = COMMON_CONFIG['eval_interval']
    
    best_reward = -float('inf')
    
    for episode in tqdm(range(max_episodes), desc=f"Training {algo_name}"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        if hasattr(agent, 'reset_noise'):
            agent.reset_noise()
        
        while not done:
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, reward, next_state, done)
            
            # 更新网络
            metrics = agent.update()
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        # 记录
        logger.log_episode(episode, episode_reward, episode_length, additional_metrics=metrics)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(logger.episode_rewards[-100:]) if len(logger.episode_rewards) >= 100 else np.mean(logger.episode_rewards)
            logger.print_episode(episode + 1, episode_reward, episode_length, avg_reward)
        
        # 评估
        if (episode + 1) % eval_interval == 0:
            mean_reward, std_reward = evaluate_agent(agent, env.spec.id)
            logger.log_eval(episode + 1, mean_reward, std_reward)
            print(f"Evaluation: Mean Reward = {mean_reward:.2f} ± {std_reward:.2f}")
            
            if mean_reward > best_reward:
                best_reward = mean_reward
                agent.save(os.path.join(logger.run_dir, 'best_model.pth'))
    
    return agent, logger


def train_ppo(agent, env, config, logger):
    """训练PPO算法"""
    max_episodes = config['max_episodes']
    max_steps = config['max_steps']
    eval_interval = COMMON_CONFIG['eval_interval']
    
    best_reward = -float('inf')
    
    for episode in tqdm(range(max_episodes), desc="Training PPO"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(max_steps):
            # 选择动作（训练模式返回元组）
            action_result = agent.select_action(state)
            if isinstance(action_result, tuple):
                action, extra = action_result
                value, log_prob = extra if extra else (None, None)
            else:
                action = action_result
                value, log_prob = None, None
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, reward, value, log_prob, done)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
            
            if done:
                break
        
        # 更新网络
        metrics = agent.update(next_state)
        
        # 记录
        logger.log_episode(episode, episode_reward, episode_length, additional_metrics=metrics)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(logger.episode_rewards[-100:]) if len(logger.episode_rewards) >= 100 else np.mean(logger.episode_rewards)
            logger.print_episode(episode + 1, episode_reward, episode_length, avg_reward)
        
        # 评估
        if (episode + 1) % eval_interval == 0:
            mean_reward, std_reward = evaluate_agent(agent, env.spec.id)
            logger.log_eval(episode + 1, mean_reward, std_reward)
            print(f"Evaluation: Mean Reward = {mean_reward:.2f} ± {std_reward:.2f}")
            
            if mean_reward > best_reward:
                best_reward = mean_reward
                agent.save(os.path.join(logger.run_dir, 'best_model.pth'))
    
    return agent, logger


def train(algo_name, env_name, device='cpu', log_dir='logs'):
    """训练单个算法"""
    print(f"\n{'='*60}")
    print(f"Training {algo_name.upper()} on {env_name}")
    print(f"{'='*60}\n")
    
    # 设置随机种子
    set_seed(COMMON_CONFIG['seed'])
    
    # 创建环境
    env = gym.make(env_name)
    
    # 获取配置
    env_config = ENV_CONFIGS[env_name]
    
    if algo_name in ['dqn', 'double_dqn']:
        algo_config = DQN_CONFIG
    elif algo_name == 'ddpg':
        algo_config = DDPG_CONFIG
    elif algo_name == 'ppo':
        algo_config = PPO_CONFIG
    elif algo_name == 'sac':
        algo_config = SAC_CONFIG
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")
    
    # 创建智能体
    agent = create_agent(algo_name, env, algo_config, device)
    
    # 创建logger
    logger = Logger(log_dir, algo_name, env_name)
    logger.save_config({
        'algo': algo_name,
        'env': env_name,
        'algo_config': algo_config,
        'env_config': env_config,
        'common_config': COMMON_CONFIG
    })
    
    # 训练
    start_time = time.time()
    
    if algo_name in ['dqn', 'double_dqn']:
        agent, logger = train_dqn_based(agent, env, env_config, logger, algo_name)
    elif algo_name in ['ddpg', 'sac']:
        agent, logger = train_ddpg_based(agent, env, env_config, logger, algo_name)
    elif algo_name == 'ppo':
        agent, logger = train_ppo(agent, env, env_config, logger)
    
    training_time = time.time() - start_time
    
    # 最终评估
    print("\nFinal Evaluation:")
    final_mean, final_std = evaluate_agent(agent, env_name, n_episodes=100)
    print(f"Mean Reward: {final_mean:.2f} ± {final_std:.2f}")
    print(f"Training Time: {training_time:.2f}s")
    
    # 保存最终模型
    agent.save(os.path.join(logger.run_dir, 'final_model.pth'))
    
    # 关闭
    logger.close()
    env.close()
    
    print(f"\nResults saved to: {logger.run_dir}")
    
    return agent, logger


def main():
    parser = argparse.ArgumentParser(description='Train Deep RL Algorithms')
    parser.add_argument('--algo', type=str, default='dqn',
                        choices=['dqn', 'double_dqn', 'ddpg', 'ppo', 'sac', 'all'],
                        help='Algorithm to train')
    parser.add_argument('--env', type=str, default='CartPole-v1',
                        choices=['CartPole-v1', 'Acrobot-v1', 'MountainCar-v0', 
                                 'Pendulum-v1', 'MountainCarContinuous-v0'],
                        help='Environment name')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device to use')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory to save logs')
    
    args = parser.parse_args()
    
    # 确保设备可用
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    if args.algo == 'all':
        # 训练所有适用的算法
        if args.env in ['CartPole-v1', 'Acrobot-v1', 'MountainCar-v0']:
            # 离散动作空间环境
            algos = ['dqn', 'double_dqn', 'ppo']
        elif args.env in ['Pendulum-v1', 'MountainCarContinuous-v0']:
            # 连续动作空间环境
            algos = ['ddpg', 'sac', 'ppo']
        else:
            algos = ['dqn', 'double_dqn', 'ppo']
        
        for algo in algos:
            train(algo, args.env, device, args.log_dir)
    else:
        train(args.algo, args.env, device, args.log_dir)


if __name__ == '__main__':
    main()
