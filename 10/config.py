"""
配置文件 - LLM Agent System
"""

# Ollama API 配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:latest"  # 推荐: gemma3:latest, gemma2, llama3

# 记忆管理配置
MAX_MEMORY_HISTORY = 10  # 最大对话历史数

# ReAct 配置
MAX_ITERATIONS = 5  # 最大推理迭代次数

# LLM 生成配置
TEMPERATURE = 0.7
MAX_TOKENS = 500

# 天气 API 配置
# OpenWeatherMap API Key (免费注册: https://openweathermap.org/api)
# 如果不提供API密钥，将使用模拟数据
WEATHER_API_KEY = ""  # 你的API密钥
WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"

# 货币转换API - 使用免费的 exchangerate-api.com (无需API密钥)
# 单位转换 - 本地实现，无需API

# 搜索API - 使用 DuckDuckGo 即时答案API (无需API密钥)

# 日志配置
LOG_LEVEL = "INFO"
LOG_FILE = "agent_system.log"

