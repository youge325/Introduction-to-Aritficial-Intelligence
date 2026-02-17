#!/bin/bash
# 快速启动脚本 - Linux/Mac
# 自动检查环境并启动演示程序

echo "===================================="
echo "  LLM Agent System 启动脚本"
echo "===================================="
echo ""

# 检查 Python
echo "[1/4] 检查 Python 环境..."
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未找到 Python，请先安装 Python 3.8+"
    exit 1
fi
python3 --version
echo ""

# 检查依赖
echo "[2/4] 检查依赖包..."
if ! python3 -c "import requests" &> /dev/null; then
    echo "[提示] 正在安装依赖..."
    pip3 install -r requirements.txt
else
    echo "[完成] 依赖已安装"
fi
echo ""

# 检查 Ollama
echo "[3/4] 检查 Ollama 服务..."
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo "[警告] Ollama 服务未运行"
    echo ""
    echo "请在另一个终端运行: ollama serve"
    echo "然后下载模型: ollama pull gemma3:latest"
    echo ""
    read -p "是否继续? (y/n): " continue
    if [ "$continue" != "y" ] && [ "$continue" != "Y" ]; then
        exit 1
    fi
else
    echo "[完成] Ollama 服务正在运行"
fi
echo ""

# 启动程序
echo "[4/4] 启动演示程序..."
echo ""
python3 demo.py
