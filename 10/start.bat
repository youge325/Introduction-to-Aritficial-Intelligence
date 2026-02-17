@echo off
REM 快速启动脚本 - Windows
REM 自动检查环境并启动演示程序

echo ====================================
echo   LLM Agent System 启动脚本
echo ====================================
echo.

REM 检查 Python
echo [1/4] 检查 Python 环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)
python --version
echo.

REM 检查依赖
echo [2/4] 检查依赖包...
pip show requests >nul 2>&1
if errorlevel 1 (
    echo [提示] 正在安装依赖...
    pip install -r requirements.txt
) else (
    echo [完成] 依赖已安装
)
echo.

REM 检查 Ollama
echo [3/4] 检查 Ollama 服务...
curl -s http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo [警告] Ollama 服务未运行
    echo.
    echo 请在另一个终端运行: ollama serve
    echo 然后下载模型: ollama pull gemma3:latest
    echo.
    set /p continue="是否继续? (y/n): "
    if /i not "%continue%"=="y" exit /b 1
) else (
    echo [完成] Ollama 服务正在运行
)
echo.

REM 启动程序
echo [4/4] 启动演示程序...
echo.
python demo.py

pause
