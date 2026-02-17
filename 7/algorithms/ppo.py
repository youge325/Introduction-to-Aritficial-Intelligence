"""Proximal Policy Optimization (PPO) 算法实现"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from utils.replay_buffer import RolloutBuffer
from utils.networks import ActorCritic


class PPO:
    """PPO算法 - 适用于离散和连续动作空间"""
    
    def __init__(self, state_dim, action_dim, config, device='cpu', continuous=False):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.continuous = continuous
        
        # 超参数
        self.lr = config['lr']
        self.gamma = config['gamma']
        self.gae_lambda = config['gae_lambda']
        self.clip_epsilon = config['clip_epsilon']
        self.batch_size = config['batch_size']
        self.n_epochs = config['n_epochs']
        self.value_coef = config['value_coef']
        self.entropy_coef = config['entropy_coef']
        
        # 网络
        self.policy = ActorCritic(state_dim, action_dim, config['hidden_dim']).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)
        
        # 轨迹缓冲区
        self.buffer = RolloutBuffer()
        
        # 统计
        self.loss_history = []
        self.value_loss_history = []
        self.policy_loss_history = []
        self.entropy_history = []
        
    def select_action(self, state, eval_mode=False):
        """选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_logits, value = self.policy(state_tensor)
            
            if eval_mode:
                # 评估模式：选择概率最大的动作，只返回动作
                probs = F.softmax(action_logits, dim=-1)
                action = torch.argmax(probs, dim=-1).item()
                return action
            else:
                # 训练模式：采样动作，返回动作和额外信息
                probs = F.softmax(action_logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                
                return action.item(), (value.item(), log_prob.item())
    
    def store_transition(self, state, action, reward, value, log_prob, done):
        """存储经验"""
        self.buffer.push(state, action, reward, value, log_prob, done)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """计算广义优势估计(GAE)"""
        advantages = []
        gae = 0
        
        values = np.append(values, next_value)
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        returns = advantages + values[:-1]
        
        return advantages, returns
    
    def update(self, next_state):
        """更新网络"""
        if len(self.buffer) == 0:
            return None
        
        # 获取缓冲区数据
        states, actions, rewards, values, log_probs, dones = self.buffer.get()
        
        # 计算next_value
        with torch.no_grad():
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            _, next_value = self.policy(next_state_tensor)
            next_value = next_value.item()
        
        # 计算GAE
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        # 多轮更新
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        
        for epoch in range(self.n_epochs):
            # 小批量更新
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # 前向传播
                action_logits, values = self.policy(batch_states)
                probs = F.softmax(action_logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                # 计算ratio
                ratio = torch.exp(log_probs - batch_old_log_probs)
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值函数损失
                value_loss = F.mse_loss(values.squeeze(), batch_returns)
                
                # 总损失
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # 优化
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
        
        # 清空缓冲区
        self.buffer.clear()
        
        # 记录损失
        n_updates = self.n_epochs * (len(states) // self.batch_size + 1)
        avg_loss = total_loss / n_updates
        avg_policy_loss = total_policy_loss / n_updates
        avg_value_loss = total_value_loss / n_updates
        avg_entropy = total_entropy / n_updates
        
        self.loss_history.append(avg_loss)
        self.policy_loss_history.append(avg_policy_loss)
        self.value_loss_history.append(avg_value_loss)
        self.entropy_history.append(avg_entropy)
        
        return {
            'loss': avg_loss,
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'entropy': avg_entropy
        }
    
    def save(self, filepath):
        """保存模型"""
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, filepath)
    
    def load(self, filepath):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
