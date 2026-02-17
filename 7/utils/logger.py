"""日志记录工具"""
import os
import json
import time
import numpy as np
from collections import defaultdict
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """统一的日志记录器"""
    
    def __init__(self, log_dir, algo_name, env_name):
        self.log_dir = log_dir
        self.algo_name = algo_name
        self.env_name = env_name
        
        # 创建目录
        self.run_dir = os.path.join(log_dir, f"{algo_name}_{env_name}_{int(time.time())}")
        os.makedirs(self.run_dir, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(self.run_dir)
        
        # 存储指标
        self.metrics = defaultdict(list)
        self.episode_rewards = []
        self.episode_lengths = []
        self.eval_rewards = []
        
        # 时间统计
        self.start_time = time.time()
        self.episode_times = []
        
    def log_episode(self, episode, reward, length, epsilon=None, additional_metrics=None):
        """记录episode信息"""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        
        # 写入TensorBoard
        self.writer.add_scalar('Train/Episode_Reward', reward, episode)
        self.writer.add_scalar('Train/Episode_Length', length, episode)
        
        if epsilon is not None:
            self.writer.add_scalar('Train/Epsilon', epsilon, episode)
        
        if additional_metrics:
            for key, value in additional_metrics.items():
                self.writer.add_scalar(f'Train/{key}', value, episode)
                self.metrics[key].append(value)
        
        # 计算移动平均
        if len(self.episode_rewards) >= 100:
            avg_reward = np.mean(self.episode_rewards[-100:])
            self.writer.add_scalar('Train/Avg_Reward_100', avg_reward, episode)
    
    def log_eval(self, episode, mean_reward, std_reward):
        """记录评估结果"""
        self.eval_rewards.append((episode, mean_reward, std_reward))
        
        self.writer.add_scalar('Eval/Mean_Reward', mean_reward, episode)
        self.writer.add_scalar('Eval/Std_Reward', std_reward, episode)
    
    def log_metrics(self, step, metrics_dict):
        """记录其他指标（如loss）"""
        for key, value in metrics_dict.items():
            self.writer.add_scalar(f'Metrics/{key}', value, step)
            self.metrics[key].append(value)
    
    def save_config(self, config):
        """保存配置"""
        config_path = os.path.join(self.run_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
    
    def save_results(self):
        """保存训练结果"""
        results = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'eval_rewards': self.eval_rewards,
            'total_time': time.time() - self.start_time,
            'metrics': dict(self.metrics)
        }
        
        results_path = os.path.join(self.run_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        # 保存numpy数组
        np.save(os.path.join(self.run_dir, 'episode_rewards.npy'), 
                np.array(self.episode_rewards))
        np.save(os.path.join(self.run_dir, 'episode_lengths.npy'), 
                np.array(self.episode_lengths))
    
    def print_episode(self, episode, reward, length, avg_reward=None):
        """打印episode信息"""
        elapsed_time = time.time() - self.start_time
        
        info = f"[{self.algo_name}] Episode {episode}: "
        info += f"Reward={reward:.2f}, Length={length}, "
        
        if avg_reward is not None:
            info += f"Avg100={avg_reward:.2f}, "
        
        info += f"Time={elapsed_time:.1f}s"
        
        print(info)
    
    def close(self):
        """关闭logger"""
        self.save_results()
        self.writer.close()


class MetricsTracker:
    """简单的指标追踪器"""
    
    def __init__(self):
        self.metrics = defaultdict(list)
        
    def add(self, name, value):
        """添加指标"""
        self.metrics[name].append(value)
    
    def get_mean(self, name, last_n=None):
        """获取平均值"""
        values = self.metrics[name]
        if last_n:
            values = values[-last_n:]
        return np.mean(values) if values else 0
    
    def get_std(self, name, last_n=None):
        """获取标准差"""
        values = self.metrics[name]
        if last_n:
            values = values[-last_n:]
        return np.std(values) if values else 0
    
    def reset(self):
        """重置所有指标"""
        self.metrics.clear()
