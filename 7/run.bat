@echo off
REM 深度强化学习算法对比 - Windows启动脚本
REM 使用方法: 双击运行或在cmd中执行

echo ============================================================
echo   深度强化学习算法对比实验
echo ============================================================
echo.

:menu
echo 请选择操作:
echo.
echo 1. 安装依赖包
echo 2. 测试环境
echo 3. 运行快速演示 (5分钟)
echo 4. 训练DQN算法
echo 5. 训练PPO算法
echo 6. 训练所有算法 (CartPole)
echo 7. 生成可视化结果
echo 8. 超参数调优
echo 9. 查看TensorBoard
echo 0. 退出
echo.

set /p choice=请输入选项 (0-9): 

if "%choice%"=="1" goto install
if "%choice%"=="2" goto test
if "%choice%"=="3" goto demo
if "%choice%"=="4" goto train_dqn
if "%choice%"=="5" goto train_ppo
if "%choice%"=="6" goto train_all
if "%choice%"=="7" goto visualize
if "%choice%"=="8" goto tuning
if "%choice%"=="9" goto tensorboard
if "%choice%"=="0" goto end

echo 无效选项，请重新输入
echo.
goto menu

:install
echo.
echo [安装依赖包]
echo ----------------------------------------
pip install -r requirements.txt
echo.
echo 安装完成！
pause
goto menu

:test
echo.
echo [测试环境]
echo ----------------------------------------
python test_setup.py
echo.
pause
goto menu

:demo
echo.
echo [运行快速演示]
echo ----------------------------------------
python demo.py
echo.
pause
goto menu

:train_dqn
echo.
echo [训练DQN算法 - CartPole]
echo ----------------------------------------
python train.py --algo dqn --env CartPole-v1
echo.
echo 训练完成！
pause
goto menu

:train_ppo
echo.
echo [训练PPO算法 - CartPole]
echo ----------------------------------------
python train.py --algo ppo --env CartPole-v1
echo.
echo 训练完成！
pause
goto menu

:train_all
echo.
echo [训练所有算法 - CartPole]
echo ----------------------------------------
python train.py --all --env CartPole-v1
echo.
echo 所有训练完成！
pause
goto menu

:visualize
echo.
echo [生成可视化结果]
echo ----------------------------------------
python visualize.py --log_dir logs --save_dir results
echo.
echo 可视化完成！结果保存在 results/ 目录
pause
goto menu

:tuning
echo.
echo [超参数调优 - PPO]
echo ----------------------------------------
python hyperparameter_tuning.py --algo ppo --env CartPole-v1 --method random --n_samples 10
echo.
echo 调优完成！
pause
goto menu

:tensorboard
echo.
echo [启动TensorBoard]
echo ----------------------------------------
echo 在浏览器中打开: http://localhost:6006
echo 按 Ctrl+C 停止TensorBoard
echo.
tensorboard --logdir logs
pause
goto menu

:end
echo.
echo 感谢使用！再见！
pause
