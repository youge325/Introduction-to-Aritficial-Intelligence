"""
LLM Agent System with Tool Use, Memory Management and Reasoning Loop
使用 Ollama API 实现的智能代理系统
"""

import requests
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import re
import urllib.parse
import math


class Memory:
    """记忆管理模块 - 实现短期和长期记忆"""
    
    def __init__(self, max_history: int = 10):
        self.short_term: List[Dict[str, str]] = []  # 存储对话历史
        self.long_term: Dict[str, Any] = {}  # 存储重要信息
        self.max_history = max_history
    
    def add_message(self, role: str, content: str):
        """添加消息到短期记忆"""
        self.short_term.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        
        # 保持记忆在限制范围内
        if len(self.short_term) > self.max_history:
            self.short_term.pop(0)
    
    def add_long_term(self, key: str, value: Any):
        """添加到长期记忆"""
        self.long_term[key] = value
    
    def get_context(self) -> str:
        """获取当前上下文"""
        context = "### 对话历史:\n"
        for msg in self.short_term:
            context += f"{msg['role']}: {msg['content']}\n"
        
        if self.long_term:
            context += "\n### 记忆中的重要信息:\n"
            for key, value in self.long_term.items():
                context += f"- {key}: {value}\n"
        
        return context
    
    def clear(self):
        """清空记忆"""
        self.short_term.clear()
        self.long_term.clear()


class ToolBox:
    """工具箱 - 集成各种工具"""
    
    @staticmethod
    def calculator(expression: str) -> str:
        """计算器工具 - 执行数学计算"""
        try:
            # 安全的数学计算
            allowed_chars = set("0123456789+-*/(). ")
            if not all(c in allowed_chars for c in expression):
                return "错误: 表达式包含非法字符"
            
            result = eval(expression, {"__builtins__": {}}, {})
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {str(e)}"
    
    @staticmethod
    def get_weather(city: str) -> str:
        """天气查询工具 - 使用真实的天气API（OpenWeatherMap）"""
        try:
            # 使用 OpenWeatherMap API
            from config import WEATHER_API_KEY
            
            if not WEATHER_API_KEY:
                return "错误: 未配置天气API密钥。请在 config.py 中设置 WEATHER_API_KEY。获取免费密钥: https://openweathermap.org/api"
            
            # 城市名称映射（中文到英文）
            city_mapping = {
                "北京": "Beijing",
                "上海": "Shanghai",
                "广州": "Guangzhou",
                "深圳": "Shenzhen",
                "杭州": "Hangzhou",
                "成都": "Chengdu",
                "武汉": "Wuhan",
                "西安": "Xi'an",
                "南京": "Nanjing",
                "重庆": "Chongqing",
                "天津": "Tianjin",
                "苏州": "Suzhou",
                "郑州": "Zhengzhou",
                "长沙": "Changsha",
                "沈阳": "Shenyang",
                "青岛": "Qingdao",
                "大连": "Dalian",
                "厦门": "Xiamen",
            }
            
            # 转换城市名
            city_en = city_mapping.get(city, city)
            
            # 调用 OpenWeatherMap API
            url = f"http://api.openweathermap.org/data/2.5/weather"
            params = {
                "q": city_en,
                "appid": WEATHER_API_KEY,
                "units": "metric",  # 使用摄氏度
                "lang": "zh_cn"      # 中文描述
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                temp = round(data["main"]["temp"])
                feels_like = round(data["main"]["feels_like"])
                humidity = data["main"]["humidity"]
                description = data["weather"][0]["description"]
                wind_speed = data["wind"]["speed"]
                
                return f"{city}的天气: 温度{temp}°C (体感{feels_like}°C), {description}, 湿度{humidity}%, 风速{wind_speed}m/s"
            elif response.status_code == 401:
                return "错误: API密钥无效。请检查 config.py 中的 WEATHER_API_KEY"
            elif response.status_code == 404:
                return f"错误: 未找到城市 '{city}'。请确认城市名称是否正确"
            else:
                return f"错误: 无法获取{city}的天气信息（API返回状态码: {response.status_code}）"
                
        except requests.exceptions.Timeout:
            return f"错误: 天气API请求超时。请检查网络连接"
        except requests.exceptions.ConnectionError:
            return f"错误: 无法连接到天气API服务器。请检查网络连接"
        except KeyError as e:
            return f"错误: API返回数据格式异常 - {str(e)}"
        except Exception as e:
            return f"错误: 天气查询失败 - {str(e)}"
    
    @staticmethod
    def get_time() -> str:
        """获取当前时间"""
        now = datetime.now()
        return f"当前时间: {now.strftime('%Y年%m月%d日 %H:%M:%S')}"
    
    @staticmethod
    def recommend_activity(weather_condition: str, temperature: str) -> str:
        """根据天气推荐活动"""
        temp_value = int(re.search(r'\d+', temperature).group()) if re.search(r'\d+', temperature) else 20
        
        if "雨" in weather_condition:
            return "建议室内活动: 看电影、逛商场、去博物馆"
        elif temp_value > 28:
            return "建议: 游泳、室内运动、找个凉快的咖啡馆"
        elif temp_value < 10:
            return "建议: 室内运动、温泉、品茶、看书"
        elif "晴" in weather_condition:
            return "建议: 户外运动、公园散步、骑行、野餐"
        else:
            return "建议: 逛街、看展览、室内攀岩"
    
    @staticmethod
    def search_web(query: str) -> str:
        """网络搜索工具 - 使用 DuckDuckGo 即时答案API"""
        try:
            url = "https://api.duckduckgo.com/"
            params = {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1
            }
            
            response = requests.get(url, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                
                # 尝试获取摘要
                if data.get("Abstract"):
                    return f"搜索结果: {data['Abstract']}"
                elif data.get("AbstractText"):
                    return f"搜索结果: {data['AbstractText']}"
                elif data.get("RelatedTopics") and len(data["RelatedTopics"]) > 0:
                    first_topic = data["RelatedTopics"][0]
                    if "Text" in first_topic:
                        return f"搜索结果: {first_topic['Text']}"
                
                return f"搜索 '{query}' 未找到即时答案，建议使用浏览器搜索"
            else:
                return f"搜索失败: API返回错误 {response.status_code}"
                
        except Exception as e:
            return f"搜索错误: {str(e)}"
    
    @staticmethod
    def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
        """货币转换工具 - 使用实时汇率API"""
        try:
            # 使用免费的汇率API
            url = f"https://api.exchangerate-api.com/v4/latest/{from_currency.upper()}"
            
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                rates = data.get("rates", {})
                
                if to_currency.upper() in rates:
                    rate = rates[to_currency.upper()]
                    result = amount * rate
                    return f"{amount} {from_currency.upper()} = {result:.2f} {to_currency.upper()} (汇率: {rate:.4f})"
                else:
                    return f"不支持的货币: {to_currency}"
            else:
                return f"汇率查询失败: {response.status_code}"
                
        except Exception as e:
            return f"货币转换错误: {str(e)}"
    
    @staticmethod
    def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
        """单位转换工具"""
        try:
            # 长度转换 (米为基准)
            length_units = {
                "米": 1, "m": 1,
                "千米": 1000, "km": 1000,
                "厘米": 0.01, "cm": 0.01,
                "毫米": 0.001, "mm": 0.001,
                "英里": 1609.34, "mile": 1609.34,
                "英尺": 0.3048, "foot": 0.3048, "ft": 0.3048,
                "英寸": 0.0254, "inch": 0.0254,
            }
            
            # 重量转换 (千克为基准)
            weight_units = {
                "千克": 1, "kg": 1,
                "克": 0.001, "g": 0.001,
                "毫克": 0.000001, "mg": 0.000001,
                "吨": 1000, "t": 1000,
                "磅": 0.453592, "lb": 0.453592,
                "盎司": 0.0283495, "oz": 0.0283495,
            }
            
            # 温度转换
            if from_unit in ["摄氏度", "celsius", "c"] and to_unit in ["华氏度", "fahrenheit", "f"]:
                result = value * 9/5 + 32
                return f"{value}°C = {result:.2f}°F"
            elif from_unit in ["华氏度", "fahrenheit", "f"] and to_unit in ["摄氏度", "celsius", "c"]:
                result = (value - 32) * 5/9
                return f"{value}°F = {result:.2f}°C"
            
            # 尝试长度转换
            if from_unit in length_units and to_unit in length_units:
                meters = value * length_units[from_unit]
                result = meters / length_units[to_unit]
                return f"{value} {from_unit} = {result:.4f} {to_unit}"
            
            # 尝试重量转换
            if from_unit in weight_units and to_unit in weight_units:
                kg = value * weight_units[from_unit]
                result = kg / weight_units[to_unit]
                return f"{value} {from_unit} = {result:.4f} {to_unit}"
            
            return f"不支持的单位转换: {from_unit} -> {to_unit}"
            
        except Exception as e:
            return f"单位转换错误: {str(e)}"


class OllamaAPI:
    """Ollama API 接口封装"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "gemma3:latest"):
        self.base_url = base_url
        self.model = model
        self.api_url = f"{base_url}/api/generate"
    
    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        """调用 Ollama API 生成响应"""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": max_tokens
                }
            }
            
            response = requests.post(self.api_url, json=payload, timeout=60)
            
            # 检查响应状态
            if response.status_code == 404:
                return f"错误: 模型 '{self.model}' 未找到。请运行: ollama pull {self.model}"
            
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "").strip()
        
        except requests.exceptions.ConnectionError:
            return "错误: 无法连接到 Ollama API。请确保 Ollama 服务正在运行 (ollama serve)。"
        except requests.exceptions.Timeout:
            return "错误: Ollama API 请求超时。请检查网络连接或增加超时时间。"
        except requests.exceptions.HTTPError as e:
            return f"错误: HTTP请求失败 - {e}"
        except Exception as e:
            return f"API 调用错误: {str(e)}"


class ReActAgent:
    """ReAct 风格的智能代理 - 实现 Think-Act-Observe 循环"""
    
    def __init__(self, llm: OllamaAPI, tools: ToolBox, memory: Memory):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.max_iterations = 5
        
        # 定义可用工具
        self.available_tools = {
            "calculator": tools.calculator,
            "get_weather": tools.get_weather,
            "get_time": tools.get_time,
            "recommend_activity": tools.recommend_activity,
            "search_web": tools.search_web,
            "convert_currency": tools.convert_currency,
            "unit_converter": tools.unit_converter
        }
    
    def get_system_prompt(self) -> str:
        """获取系统提示词"""
        return """你是一个智能助手，使用 ReAct (Reasoning and Acting) 方法来解决问题。

你可以使用以下工具:
1. calculator(expression) - 执行数学计算，例如: calculator("2+2*3")
2. get_weather(city) - 查询城市天气(实时API)，例如: get_weather("北京")
3. get_time() - 获取当前时间
4. recommend_activity(weather_condition, temperature) - 根据天气推荐活动
5. search_web(query) - 网络搜索，例如: search_web("Python是什么")
6. convert_currency(amount, from, to) - 货币转换，例如: convert_currency(100, "USD", "CNY")
7. unit_converter(value, from, to) - 单位转换，例如: unit_converter(100, "km", "mile")

请按照以下格式思考和行动:
Thought: [你的思考过程]
Action: [工具名称](参数)
Observation: [工具返回的结果]
... (重复这个过程直到得到最终答案)
Final Answer: [最终答案]

重要规则:
- 每次只能执行一个Action
- 必须使用精确的工具调用格式
- 如果不需要工具，直接给出 Final Answer
- 保持简洁，避免冗余
"""
    
    def parse_action(self, response: str) -> Optional[tuple]:
        """解析 LLM 响应中的 Action"""
        # 匹配 Action: tool_name(params) 格式
        action_pattern = r'Action:\s*(\w+)\((.*?)\)'
        match = re.search(action_pattern, response)
        
        if match:
            tool_name = match.group(1)
            params_str = match.group(2).strip().strip('"').strip("'")
            return (tool_name, params_str)
        
        return None
    
    def execute_tool(self, tool_name: str, params: str) -> str:
        """执行工具调用"""
        if tool_name not in self.available_tools:
            return f"错误: 工具 '{tool_name}' 不存在"
        
        tool = self.available_tools[tool_name]
        
        try:
            # 处理多参数情况
            if ',' in params:
                params_list = [p.strip().strip('"').strip("'") for p in params.split(',')]
                # 对于数值参数，尝试转换
                converted_params = []
                for p in params_list:
                    try:
                        # 尝试转为浮点数
                        converted_params.append(float(p))
                    except:
                        # 保持字符串
                        converted_params.append(p)
                result = tool(*converted_params)
            else:
                # 单参数
                params = params.strip().strip('"').strip("'")
                result = tool(params)
            
            return result
        except Exception as e:
            return f"工具执行错误: {str(e)}"
    
    def run(self, user_input: str) -> str:
        """运行 ReAct 循环"""
        print(f"\n{'='*60}")
        print(f"用户输入: {user_input}")
        print(f"{'='*60}\n")
        
        # 添加到记忆
        self.memory.add_message("user", user_input)
        
        # 构建初始提示
        context = self.memory.get_context()
        full_prompt = f"{self.get_system_prompt()}\n\n{context}\n\n现在请处理用户的请求: {user_input}"
        
        reasoning_trace = []
        
        for iteration in range(self.max_iterations):
            print(f"\n--- 迭代 {iteration + 1} ---")
            
            # LLM 生成响应
            response = self.llm.generate(full_prompt)
            print(f"\nLLM 响应:\n{response}\n")
            
            reasoning_trace.append(response)
            
            # 检查是否有最终答案
            if "Final Answer:" in response:
                final_answer = response.split("Final Answer:")[-1].strip()
                self.memory.add_message("assistant", final_answer)
                
                print(f"\n{'='*60}")
                print(f"最终答案: {final_answer}")
                print(f"{'='*60}\n")
                
                return final_answer
            
            # 解析并执行 Action
            action = self.parse_action(response)
            if action:
                tool_name, params = action
                print(f"执行工具: {tool_name}({params})")
                
                observation = self.execute_tool(tool_name, params)
                print(f"观察结果: {observation}")
                
                # 更新提示，加入观察结果
                full_prompt += f"\n{response}\nObservation: {observation}\n"
            else:
                # 如果没有Action也没有Final Answer，让LLM继续思考
                full_prompt += f"\n{response}\n请继续思考或给出最终答案。"
        
        # 达到最大迭代次数
        final_response = "抱歉，我无法在规定步骤内完成任务。"
        self.memory.add_message("assistant", final_response)
        return final_response


def main():
    """主函数 - 单代理演示"""
    print("\n" + "="*60)
    print("  LLM Agent System - ReAct 风格智能代理")
    print("  支持工具调用、记忆管理和推理循环")
    print("="*60 + "\n")
    
    # 初始化组件
    llm = OllamaAPI(model="gemma3:latest")  # 可改为 "gemma2", "llama3" 等
    tools = ToolBox()
    memory = Memory(max_history=10)
    agent = ReActAgent(llm, tools, memory)
    
    # 测试案例 - 使用真实API功能
    test_queries = [
        "北京现在的实时天气怎么样？根据天气推荐一些活动",
        "100美元等于多少人民币？",
        "10公里等于多少英里？",
        "计算 (123 + 456) * 2 的结果",
    ]
    
    print("开始测试...\n")
    
    for query in test_queries:
        try:
            result = agent.run(query)
            print(f"\n处理完成: {query}")
            print(f"结果: {result}\n")
            print("-" * 60)
            input("\n按 Enter 继续下一个测试...\n")
        except KeyboardInterrupt:
            print("\n\n测试中断")
            break
        except Exception as e:
            print(f"错误: {e}")
            continue


if __name__ == "__main__":
    main()
