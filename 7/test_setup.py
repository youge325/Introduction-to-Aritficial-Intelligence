"""测试脚本 - 验证环境和算法实现"""
import sys
import gymnasium as gym
import torch
import numpy as np

from algorithms import DQN, PPO, DDPG, SAC
from config import DQN_CONFIG, PPO_CONFIG, DDPG_CONFIG, SAC_CONFIG


def test_environment(env_name):
    """测试环境是否正常"""
    print(f"Testing environment: {env_name}")
    try:
        env = gym.make(env_name)
        state, _ = env.reset()
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        env.close()
        print(f"  ✓ {env_name} works correctly")
        return True
    except Exception as e:
        print(f"  ✗ {env_name} failed: {e}")
        return False


def test_algorithm(algo_class, config, env_name, algo_name):
    """测试算法实现"""
    print(f"Testing algorithm: {algo_name}")
    try:
        env = gym.make(env_name)
        state_dim = env.observation_space.shape[0]
        
        if algo_name in ['DQN', 'PPO']:
            action_dim = env.action_space.n
            agent = algo_class(state_dim, action_dim, config, 'cpu')
        else:  # DDPG, SAC
            action_dim = env.action_space.shape[0]
            max_action = float(env.action_space.high[0])
            agent = algo_class(state_dim, action_dim, config, 'cpu', max_action)
        
        # 测试选择动作
        state, _ = env.reset()
        
        if algo_name == 'PPO':
            action, extra = agent.select_action(state)
        else:
            action = agent.select_action(state)
        
        # 测试存储和更新
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        if algo_name == 'PPO':
            value, log_prob = extra if extra else (0, 0)
            agent.store_transition(state, action, reward, value, log_prob, False)
            agent.update(next_state)
        else:
            agent.store_transition(state, action, reward, next_state, False)
            # 填充一些经验以便更新
            for _ in range(64):
                s, _ = env.reset()
                a = agent.select_action(s) if algo_name != 'PPO' else agent.select_action(s)[0]
                ns, r, t, tr, _ = env.step(a)
                agent.store_transition(s, a, r, ns, t or tr)
            agent.update()
        
        env.close()
        print(f"  ✓ {algo_name} works correctly")
        return True
    except Exception as e:
        print(f"  ✗ {algo_name} failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*70)
    print("  深度强化学习算法测试")
    print("="*70)
    print()
    
    # 检查依赖
    print("Checking dependencies...")
    try:
        import torch
        import gymnasium
        import numpy
        import matplotlib
        print("  ✓ All dependencies installed")
    except ImportError as e:
        print(f"  ✗ Missing dependency: {e}")
        print("\nPlease install dependencies:")
        print("  pip install -r requirements.txt")
        return
    
    print()
    
    # 检查设备
    print("Checking device...")
    if torch.cuda.is_available():
        print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("  ℹ CUDA not available, will use CPU")
    
    print()
    
    # 测试环境
    print("Testing environments...")
    envs_ok = []
    envs_ok.append(test_environment('CartPole-v1'))
    envs_ok.append(test_environment('LunarLander-v2'))
    envs_ok.append(test_environment('LunarLanderContinuous-v2'))
    
    print()
    
    # 测试算法
    print("Testing algorithms...")
    algos_ok = []
    algos_ok.append(test_algorithm(DQN, DQN_CONFIG, 'CartPole-v1', 'DQN'))
    algos_ok.append(test_algorithm(PPO, PPO_CONFIG, 'CartPole-v1', 'PPO'))
    algos_ok.append(test_algorithm(DDPG, DDPG_CONFIG, 'LunarLanderContinuous-v2', 'DDPG'))
    algos_ok.append(test_algorithm(SAC, SAC_CONFIG, 'LunarLanderContinuous-v2', 'SAC'))
    
    print()
    print("="*70)
    print("  Test Summary")
    print("="*70)
    print(f"Environments: {sum(envs_ok)}/{len(envs_ok)} passed")
    print(f"Algorithms: {sum(algos_ok)}/{len(algos_ok)} passed")
    
    if all(envs_ok) and all(algos_ok):
        print("\n✓ All tests passed! Ready to start training.")
        print("\nNext steps:")
        print("  1. Run quick start: python quick_start.py")
        print("  2. Or train manually: python train.py --algo dqn --env CartPole-v1")
        print("  3. See USAGE.md for more details")
    else:
        print("\n✗ Some tests failed. Please check the error messages above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
