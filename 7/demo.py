"""简单示例 - 快速训练DQN解决CartPole"""
import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from algorithms.dqn import DQN
from config import DQN_CONFIG


def train_simple_demo():
    """简单的训练演示"""
    print("="*60)
    print("  简单示例: DQN训练CartPole-v1")
    print("="*60)
    print()
    
    # 创建环境
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 创建智能体
    config = DQN_CONFIG.copy()
    config['epsilon_decay'] = 0.995
    agent = DQN(state_dim, action_dim, config, 'cpu')
    
    # 训练
    n_episodes = 300
    episode_rewards = []
    
    print(f"开始训练 {n_episodes} 轮...\n")
    
    for episode in tqdm(range(n_episodes)):
        state, _ = env.reset()
        episode_reward = 0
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
            agent.update()
            
            episode_reward += reward
            state = next_state
        
        episode_rewards.append(episode_reward)
        
        # 每50轮打印一次
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"\nEpisode {episode+1}: Avg Reward = {avg_reward:.2f}, Epsilon = {agent.epsilon:.3f}")
    
    env.close()
    
    # 绘制学习曲线
    print("\n绘制学习曲线...")
    plt.figure(figsize=(10, 6))
    
    # 原始奖励
    plt.subplot(2, 1, 1)
    plt.plot(episode_rewards, alpha=0.3, label='Episode Reward')
    
    # 移动平均
    window = 50
    moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
    plt.plot(range(window-1, len(episode_rewards)), moving_avg, label=f'Moving Average ({window})', linewidth=2)
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('DQN Training on CartPole-v1')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Epsilon衰减
    plt.subplot(2, 1, 2)
    epsilons = [config['epsilon_start'] * (config['epsilon_decay'] ** i) for i in range(n_episodes)]
    epsilons = [max(config['epsilon_end'], e) for e in epsilons]
    plt.plot(epsilons)
    plt.xlabel('Episode')
    plt.ylabel('Epsilon')
    plt.title('Exploration Rate (Epsilon) Decay')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_training_curve.png', dpi=150)
    print(f"学习曲线已保存到: demo_training_curve.png")
    
    # 评估
    print("\n评估训练好的智能体...")
    eval_rewards = []
    n_eval = 10
    
    env = gym.make('CartPole-v1')
    for _ in range(n_eval):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, eval_mode=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            state = next_state
        
        eval_rewards.append(episode_reward)
    
    env.close()
    
    print(f"\n评估结果 ({n_eval} 轮):")
    print(f"  平均奖励: {np.mean(eval_rewards):.2f}")
    print(f"  标准差: {np.std(eval_rewards):.2f}")
    print(f"  最小/最大: {np.min(eval_rewards):.0f} / {np.max(eval_rewards):.0f}")
    
    # 判断是否解决
    if np.mean(eval_rewards) >= 475:
        print("\n🎉 成功! CartPole环境已解决!")
    else:
        print("\n继续训练可能会获得更好的结果")
    
    print("\n" + "="*60)
    print("示例完成!")
    print("\n下一步:")
    print("  1. 运行完整实验: python train.py --all --env CartPole-v1")
    print("  2. 尝试其他算法: python train.py --algo ppo --env CartPole-v1")
    print("  3. 查看使用指南: USAGE.md")
    print("="*60)


if __name__ == '__main__':
    train_simple_demo()
