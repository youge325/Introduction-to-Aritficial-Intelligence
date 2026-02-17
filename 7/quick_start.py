"""快速开始脚本 - 运行完整的实验流程"""
import os
import subprocess
import sys


def print_section(title):
    """打印分节标题"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def run_command(cmd, description):
    """运行命令并显示描述"""
    print(f">>> {description}")
    print(f"$ {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"\n⚠️  Warning: Command failed with return code {result.returncode}")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    print()


def main():
    print_section("深度强化学习算法对比实验 - 快速开始")
    
    print("""
本脚本将自动运行完整的实验流程：
1. 安装依赖包
2. 训练所有算法 (DQN, PPO, SAC等)
3. 生成可视化结果
4. 运行超参数调优实验

预计总时间：15-30分钟（使用GPU加速）
    """)
    
    response = input("是否继续? (y/n): ")
    if response.lower() != 'y':
        print("已取消")
        return
    
    # 检测GPU
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        print(f"\n✅ 检测到GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print("   将使用GPU加速训练\n")
    else:
        device = "cpu"
        print("\n⚠️  未检测到CUDA GPU，将使用CPU训练")
        print("   提示: 使用GPU可大幅加速训练\n")
        response = input("是否继续使用CPU? (y/n): ")
        if response.lower() != 'y':
            print("已取消")
            return
    
    # 1. 安装依赖
    print_section("步骤 1/5: 安装依赖包")
    run_command("pip install -r requirements.txt", "安装Python依赖包")
    
    # 2. 在CartPole环境训练DQN, PPO
    print_section("步骤 2/5: 训练算法 - CartPole-v1")
    
    run_command(
        f"python train.py --algo dqn --env CartPole-v1 --device {device}",
        "训练 DQN 算法"
    )
    
    run_command(
        f"python train.py --algo ppo --env CartPole-v1 --device {device}",
        "训练 PPO 算法"
    )
    
    # 3. 在Acrobot环境训练
    print_section("步骤 3/5: 训练算法 - Acrobot-v1")
    
    run_command(
        f"python train.py --algo dqn --env Acrobot-v1 --device {device}",
        "训练 DQN 算法"
    )
    
    run_command(
        f"python train.py --algo ppo --env Acrobot-v1 --device {device}",
        "训练 PPO 算法"
    )
    
    # 如果用户想训练更多环境
    print("\n是否训练第三个环境? (MountainCar-v0 - 离散动作)")
    if device == "cuda":
        print("提示: GPU加速下预计5-10分钟")
    else:
        print("注意: CPU模式下这将需要更长时间（20-30分钟）")
    response = input("(y/n): ")
    
    if response.lower() == 'y':
        run_command(
            f"python train.py --algo dqn --env MountainCar-v0 --device {device}",
            "训练 DQN 算法"
        )
        
        run_command(
            f"python train.py --algo ppo --env MountainCar-v0 --device {device}",
            "训练 PPO 算法"
        )
    
    # 连续动作环境 - 测试 DDPG 和 SAC
    print("\n是否训练连续动作环境? (Pendulum-v1 - 测试 DDPG/SAC/PPO)")
    if device == "cuda":
        print("提示: GPU加速下预计10-15分钟")
    else:
        print("注意: CPU模式下这将需要更长时间（30-40分钟）")
    response = input("(y/n): ")
    
    if response.lower() == 'y':
        run_command(
            f"python train.py --algo ddpg --env Pendulum-v1 --device {device}",
            "训练 DDPG 算法"
        )
        
        run_command(
            f"python train.py --algo sac --env Pendulum-v1 --device {device}",
            "训练 SAC 算法"
        )
        
        run_command(
            f"python train.py --algo ppo --env Pendulum-v1 --device {device}",
            "训练 PPO 算法 (连续动作)"
        )
    
    # 4. 生成可视化
    print_section("步骤 4/5: 生成可视化结果")
    
    run_command(
        "python visualize.py --log_dir logs --save_dir results",
        "生成学习曲线和对比图表"
    )
    
    # 5. 超参数调优（可选）
    print("\n是否运行超参数调优实验?")
    if device == "cuda":
        print("提示: GPU加速下测试10组配置约需5-10分钟")
    else:
        print("注意: CPU模式下这将测试多个超参数组合，需要较长时间")
    response = input("(y/n): ")
    
    if response.lower() == 'y':
        print_section("步骤 5/5: 超参数调优")
        
        run_command(
            f"python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method random --n_samples 10 --device {device}",
            "运行 PPO 超参数调优 (随机搜索)"
        )
    
    # 完成
    print_section("实验完成!")
    
    print("""
✅ 所有实验已完成！

查看结果：
- 训练日志: logs/
- 可视化结果: results/
- 超参数调优: hyperparameter_tuning/

下一步：
1. 查看 results/ 目录中的图表
2. 阅读 results/experiment_report.md
3. 使用 evaluate.py 评估特定模型
4. 调整超参数重新训练

示例命令：
  python evaluate.py --run_dir logs/dqn_CartPole-v1_xxx --n_episodes 100
  python visualize.py --log_dir logs
    """)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 实验被用户中断")
        sys.exit(0)
