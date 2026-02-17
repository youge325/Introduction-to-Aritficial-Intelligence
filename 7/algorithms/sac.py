"""Soft Actor-Critic (SAC) 算法实现"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import copy

from utils.replay_buffer import ReplayBuffer
from utils.networks import GaussianActor, DoubleQCritic


class SAC:
    """SAC算法 - 用于连续动作空间，具有自动温度调节"""
    
    def __init__(self, state_dim, action_dim, config, device='cpu', max_action=1.0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.max_action = max_action
        
        # 超参数
        self.lr = config['lr']
        self.gamma = config['gamma']
        self.tau = config['tau']
        self.batch_size = config['batch_size']
        self.auto_entropy_tuning = config['auto_entropy_tuning']
        
        # Actor网络
        self.actor = GaussianActor(state_dim, action_dim, config['hidden_dim']).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.lr)
        
        # Critic网络（双Q）
        self.critic = DoubleQCritic(state_dim, action_dim, config['hidden_dim']).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.lr)
        
        # 温度参数
        if self.auto_entropy_tuning:
            self.target_entropy = -action_dim  # 启发式目标熵
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha = self.log_alpha.exp()
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.lr)
        else:
            self.alpha = config['alpha']
        
        # 经验回放
        self.replay_buffer = ReplayBuffer(config['buffer_size'])
        
        # 统计
        self.actor_loss_history = []
        self.critic_loss_history = []
        self.alpha_history = []
        
    def select_action(self, state, eval_mode=False):
        """选择动作"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            if eval_mode:
                # 评估模式：使用确定性策略（均值）
                mean, _ = self.actor(state_tensor)
                action = torch.tanh(mean)
            else:
                # 训练模式：采样
                action, _, _ = self.actor.sample(state_tensor)
            
            action = action.cpu().numpy()[0]
        
        return action * self.max_action
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        # 归一化动作
        action = action / self.max_action
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """更新网络"""
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # 采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # 更新Critic
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_q = rewards + (1 - dones) * self.gamma * target_q
        
        current_q1, current_q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # 更新Actor
        new_actions, log_probs, _ = self.actor.sample(states)
        q1_new, q2_new = self.critic(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (self.alpha * log_probs - q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # 更新温度参数
        alpha_loss = 0
        if self.auto_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp()
        
        # 软更新目标网络
        self._soft_update(self.critic, self.critic_target)
        
        # 记录
        self.actor_loss_history.append(actor_loss.item())
        self.critic_loss_history.append(critic_loss.item())
        if isinstance(self.alpha, torch.Tensor):
            self.alpha_history.append(self.alpha.item())
        else:
            self.alpha_history.append(self.alpha)
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'alpha': self.alpha.item() if isinstance(self.alpha, torch.Tensor) else self.alpha,
            'q_mean': current_q1.mean().item()
        }
    
    def _soft_update(self, source, target):
        """软更新目标网络"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filepath):
        """保存模型"""
        checkpoint = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }
        
        if self.auto_entropy_tuning:
            checkpoint['log_alpha'] = self.log_alpha
            checkpoint['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        
        torch.save(checkpoint, filepath)
    
    def load(self, filepath):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        
        if self.auto_entropy_tuning and 'log_alpha' in checkpoint:
            self.log_alpha = checkpoint['log_alpha']
            self.alpha = self.log_alpha.exp()
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
