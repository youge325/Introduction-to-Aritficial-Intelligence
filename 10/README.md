# LLM Agent System

一个基于 Ollama API 的智能代理系统，实现了工具调用、记忆管理和推理循环。

## 项目结构

```
第十次实验/
├── main.py              # 单代理系统 (ReAct 风格)
├── multi_agent.py       # 多代理协作系统
├── requirements.txt     # 依赖包
├── config.py           # 配置文件
├── demo.py             # 演示脚本
└── README.md           # 项目说明
```

## 功能特性

### 基础单代理系统 (main.py)

### 基础单代理系统 (main.py)

1. **工具调用 (Tool Use)** - ⭐ 使用真实API
   - 计算器: 执行数学计算
   - 天气查询: 🌐 OpenWeatherMap实时天气API
   - 时间查询: 获取当前时间
   - 活动推荐: 根据天气推荐活动
   - 网络搜索: 🌐 DuckDuckGo搜索API
   - 货币转换: 🌐 实时汇率API (exchangerate-api)
   - 单位转换: 长度、重量、温度转换

2. **记忆管理 (Memory)**
   - 短期记忆: 存储对话历史 (可配置容量)
   - 长期记忆: 保存重要信息
   - 上下文管理: 自动管理对话上下文

3. **推理循环 (ReAct)**
   - Think-Act-Observe 循环
   - 自动解析工具调用
   - 迭代式问题解决
   - 最多5轮推理

### 多代理协作系统 (multi_agent.py)

1. **搜索代理 (SearchAgent)**
   - 负责工具调用和信息检索
   - 收集原始数据

2. **推理代理 (ReasoningAgent)**
   - 负责数据分析和总结
   - 生成最终建议

3. **协调代理 (CoordinatorAgent)**
   - 任务分配和流程控制
   - 代理间消息传递
   - 结果整合

## 安装说明

### 1. 安装 Ollama

```bash
# Windows/Mac/Linux
# 访问 https://ollama.ai 下载安装

# 启动 Ollama 服务
ollama serve
```

### 2. 下载模型

```bash
# 推荐使用 qwen2.5 (中文友好)
ollama pull gemma3:latest

# 或使用其他模型
ollama pull gemma2
ollama pull llama3
```

### 3. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 方式一: 运行单代理系统

```bash
python main.py
```

**示例输出:**
```
用户输入: 北京现在天气怎么样？根据天气推荐一些活动

--- 迭代 1 ---
LLM 响应:
Thought: 用户想知道北京的天气并需要活动推荐，我需要先查询天气
Action: get_weather("北京")

执行工具: get_weather(北京)
观察结果: 北京的天气: 温度15°C, 晴朗, 湿度45%

--- 迭代 2 ---
LLM 响应:
Thought: 已获取天气信息，现在推荐活动
Action: recommend_activity("晴朗", "15°C")

执行工具: recommend_activity(晴朗, 15°C)
观察结果: 建议: 户外运动、公园散步、骑行、野餐

--- 迭代 3 ---
LLM 响应:
Final Answer: 北京今天天气晴朗，温度15°C，适合户外活动。推荐您去公园散步、骑行或野餐。
```

### 方式二: 运行多代理系统

```bash
python multi_agent.py
```

**工作流程:**
1. 协调者接收任务并制定计划
2. 搜索代理调用工具收集数据
3. 推理代理分析数据生成建议
4. 协调者整合最终结果

### 方式三: 运行演示脚本

```bash
python demo.py
```

## 配置选项

编辑 [config.py](config.py):

```python
# Ollama API 配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:latest"  # 可选: gemma2, llama3

# 记忆配置
MAX_MEMORY_HISTORY = 10

# ReAct 配置
MAX_ITERATIONS = 5
```

## 核心实现

### ReAct 提示词模板

```python
system_prompt = """你是一个智能助手，使用 ReAct 方法解决问题。

格式:
Thought: [思考]
Action: [工具](参数)
Observation: [结果]
Final Answer: [答案]
"""
```

### 工具调用解析

```python
def parse_action(response: str):
    pattern = r'Action:\s*(\w+)\((.*?)\)'
    match = re.search(pattern, response)
    return (tool_name, params) if match else None
```

### 多代理消息传递

```python
class Message:
    def __init__(self, sender, receiver, content, msg_type):
        self.sender = sender
        self.receiver = receiver
        self.content = content
        self.msg_type = msg_type
```

## 测试案例

### 单代理测试

```python
queries = [
    "北京天气如何？推荐活动",
    "计算 (123 + 456) * 2",
    "现在几点了？"
]
```

### 多代理测试

```python
tasks = [
    "查询上海天气并推荐穿衣建议",
    "计算并记录当前时间",
    "综合天气和时间推荐活动"
]
```

## 扩展功能

### 添加新工具

```python
class ToolBox:
    @staticmethod
    def my_new_tool(param: str) -> str:
        """工具描述"""
        # 实现逻辑
        return result
```

### 添加新代理

```python
class MyAgent(BaseAgent):
    def __init__(self, name, llm):
        super().__init__(name, "角色描述", llm)
    
    def process(self, task):
        # 处理逻辑
        return result
```

## 技术栈

- Python 3.8+
- Ollama (本地 LLM)
- requests (HTTP 客户端)
- re (正则表达式)

## 项目亮点

✅ **完整的 ReAct 实现** - Think-Act-Observe 循环  
✅ **工具系统** - 可扩展的工具调用框架  
✅ **记忆管理** - 短期和长期记忆分离  
✅ **多代理协作** - 模拟 AutoGen/CrewAI 风格  
✅ **消息传递** - 代理间通信机制  
✅ **中文友好** - 完整的中文支持  

## 常见问题

### Q: Ollama 连接失败？
A: 确保 Ollama 服务正在运行: `ollama serve`

### Q: 如何更换模型？
A: 修改 config.py 中的 `OLLAMA_MODEL` 或在初始化时指定

### Q: 如何添加真实的天气 API？
A: 修改 `ToolBox.get_weather()` 方法，接入实际 API (如 OpenWeatherMap)

### Q: 多代理如何增加代理数量？
A: 继承 `BaseAgent` 类创建新代理，在 `MultiAgentSystem` 中注册

## 作业要求对照

| 要求 | 实现 | 文件 |
|-----|------|-----|
| 开源 LLM API | ✅ Ollama API | main.py |
| 工具调用 | ✅ 4个工具 | main.py |
| 记忆管理 | ✅ 短期+长期记忆 | main.py |
| ReAct 推理 | ✅ Think-Act-Observe | main.py |
| 多代理协作 | ✅ 3个代理 | multi_agent.py |
| 消息传递 | ✅ Message 类 | multi_agent.py |
| 角色分工 | ✅ 搜索/推理/协调 | multi_agent.py |

## 演示视频

运行 `demo.py` 可以看到完整的交互演示。

## 作者

IAI 课程第十次实验

## 许可证

MIT License
