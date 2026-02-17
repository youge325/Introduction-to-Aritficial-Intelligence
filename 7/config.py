"""配置文件 - 定义所有算法和环境的超参数"""

# 通用配置
COMMON_CONFIG = {
    'seed': 42,
    'device': 'cuda',  # 'cuda' or 'cpu'
    'log_interval': 10,
    'eval_interval': 50,
    'eval_episodes': 10,
    'save_interval': 100,
}

# 环境配置
ENV_CONFIGS = {
    'CartPole-v1': {
        'max_episodes': 500,
        'max_steps': 500,
        'target_reward': 475,
    },
    'Acrobot-v1': {
        'max_episodes': 1000,
        'max_steps': 500,
        'target_reward': -100,
    },
    'MountainCar-v0': {
        'max_episodes': 1000,
        'max_steps': 200,
        'target_reward': -110,
    },
    'Pendulum-v1': {
        'max_episodes': 300,
        'max_steps': 200,
        'target_reward': -200,
    },
    'MountainCarContinuous-v0': {
        'max_episodes': 500,
        'max_steps': 999,
        'target_reward': 90,
    },
}

# DQN 配置
DQN_CONFIG = {
    'lr': 1e-3,
    'gamma': 0.99,
    'epsilon_start': 1.0,
    'epsilon_end': 0.01,
    'epsilon_decay': 0.995,
    'batch_size': 64,
    'buffer_size': 100000,
    'target_update': 10,
    'hidden_dim': 128,
}

# DDPG 配置
DDPG_CONFIG = {
    'lr_actor': 1e-4,
    'lr_critic': 1e-3,
    'gamma': 0.99,
    'tau': 0.005,  # soft update参数
    'batch_size': 128,
    'buffer_size': 100000,
    'noise_std': 0.1,
    'hidden_dim': 256,
}

# PPO 配置
PPO_CONFIG = {
    'lr': 3e-4,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'batch_size': 64,
    'n_epochs': 10,
    'hidden_dim': 64,
    'value_coef': 0.5,
    'entropy_coef': 0.01,
}

# SAC 配置
SAC_CONFIG = {
    'lr': 3e-4,
    'gamma': 0.99,
    'tau': 0.005,
    'alpha': 0.2,  # 温度参数
    'auto_entropy_tuning': True,
    'batch_size': 256,
    'buffer_size': 1000000,
    'hidden_dim': 256,
}

# 超参数搜索空间
HYPERPARAMETER_SEARCH_SPACE = {
    'dqn': {
        'lr': [1e-4, 5e-4, 1e-3, 5e-3],
        'gamma': [0.95, 0.99, 0.999],
        'batch_size': [32, 64, 128],
        'epsilon_decay': [0.99, 0.995, 0.999],
    },
    'ppo': {
        'lr': [1e-4, 3e-4, 1e-3],
        'gamma': [0.95, 0.99, 0.999],
        'clip_epsilon': [0.1, 0.2, 0.3],
        'entropy_coef': [0.0, 0.01, 0.05],
    },
    'ddpg': {
        'lr_actor': [1e-5, 1e-4, 1e-3],
        'lr_critic': [1e-4, 1e-3, 1e-2],
        'tau': [0.001, 0.005, 0.01],
        'batch_size': [64, 128, 256],
    },
    'sac': {
        'lr': [1e-4, 3e-4, 1e-3],
        'alpha': [0.1, 0.2, 0.3],
        'batch_size': [128, 256, 512],
    }
}
