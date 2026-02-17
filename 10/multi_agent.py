"""
Multi-Agent System - 多代理协作系统
实现类似 AutoGen/CrewAI 的多代理协作框架
"""

import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from main import OllamaAPI, ToolBox, Memory


class Message:
    """代理间通信的消息"""
    
    def __init__(self, sender: str, receiver: str, content: str, msg_type: str = "normal"):
        self.sender = sender
        self.receiver = receiver
        self.content = content
        self.msg_type = msg_type  # normal, request, response, final
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, str]:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "type": self.msg_type,
            "timestamp": self.timestamp
        }


class BaseAgent:
    """基础代理类"""
    
    def __init__(self, name: str, role: str, llm: OllamaAPI):
        self.name = name
        self.role = role
        self.llm = llm
        self.memory = Memory(max_history=15)
        self.message_queue: List[Message] = []
    
    def receive_message(self, message: Message):
        """接收消息"""
        self.message_queue.append(message)
        self.memory.add_message(message.sender, message.content)
    
    def send_message(self, receiver: str, content: str, msg_type: str = "normal") -> Message:
        """发送消息"""
        message = Message(self.name, receiver, content, msg_type)
        self.memory.add_message("self", f"发送给{receiver}: {content}")
        return message
    
    def get_system_prompt(self) -> str:
        """获取系统提示 - 子类实现"""
        raise NotImplementedError
    
    def process(self, task: str) -> str:
        """处理任务 - 子类实现"""
        raise NotImplementedError


class SearchAgent(BaseAgent):
    """搜索代理 - 负责工具调用和信息检索"""
    
    def __init__(self, name: str, llm: OllamaAPI, tools: ToolBox):
        super().__init__(name, "搜索与工具调用", llm)
        self.tools = tools
        self.available_tools = {
            "get_weather": tools.get_weather,
            "calculator": tools.calculator,
            "get_time": tools.get_time,
            "recommend_activity": tools.recommend_activity,
            "search_web": tools.search_web,
            "convert_currency": tools.convert_currency,
            "unit_converter": tools.unit_converter
        }
    
    def get_system_prompt(self) -> str:
        return f"""你是 {self.name}，角色是 {self.role}。

你的职责:
1. 接收任务并确定需要哪些工具
2. 调用合适的工具获取信息
3. 将工具返回的原始数据传递给其他代理

可用工具:
- get_weather(city): 查询实时天气
- calculator(expression): 数学计算
- get_time(): 获取当前时间
- recommend_activity(weather, temp): 推荐活动
- search_web(query): 网络搜索
- convert_currency(amount, from, to): 货币转换
- unit_converter(value, from, to): 单位转换

工作流程:
1. 分析任务需要哪些信息
2. 列出需要调用的工具
3. 说明每个工具调用的目的

输出格式:
分析: [任务分析]
需要的工具: [工具列表]
"""
    
    def process(self, task: str) -> Dict[str, Any]:
        """处理搜索任务"""
        print(f"\n[{self.name}] 开始处理任务...")
        
        prompt = f"{self.get_system_prompt()}\n\n任务: {task}\n\n请分析并说明需要调用哪些工具。"
        
        response = self.llm.generate(prompt, max_tokens=300)
        print(f"[{self.name}] 分析结果:\n{response}\n")
        
        # 根据任务自动执行相关工具
        results = {}
        
        if "天气" in task or "weather" in task.lower():
            # 提取城市名 - 扩展支持更多城市
            cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", 
                     "西安", "南京", "重庆", "天津", "苏州", "郑州", "长沙",
                     "沈阳", "青岛", "大连", "厦门"]
            city_found = False
            for city in cities:
                if city in task:
                    weather = self.tools.get_weather(city)
                    results["weather"] = weather
                    results["city"] = city
                    print(f"[{self.name}] 工具调用 - get_weather({city}): {weather}")
                    city_found = True
                    break
            
            if not city_found:
                results["weather"] = "未能识别城市名称"
                print(f"[{self.name}] 警告: 未能从任务中识别城市名称")
        
        # 货币转换
        if "美元" in task or "人民币" in task or "英镑" in task or "欧元" in task or "日元" in task:
            import re
            # 提取数字和货币
            amount_match = re.search(r'(\d+)\s*(美元|英镑|欧元|日元|人民币)', task)
            if amount_match:
                amount = float(amount_match.group(1))
                from_currency_cn = amount_match.group(2)
                
                # 货币代码映射
                currency_map = {"美元": "USD", "英镑": "GBP", "欧元": "EUR", 
                              "日元": "JPY", "人民币": "CNY"}
                
                # 识别目标货币
                to_currency_cn = None
                for curr in ["美元", "英镑", "欧元", "日元", "人民币"]:
                    if curr in task and curr != from_currency_cn:
                        to_currency_cn = curr
                        break
                
                if to_currency_cn:
                    from_curr = currency_map[from_currency_cn]
                    to_curr = currency_map[to_currency_cn]
                    result = self.tools.convert_currency(amount, from_curr, to_curr)
                    results["currency"] = result
                    print(f"[{self.name}] 工具调用 - convert_currency({amount}, {from_curr}, {to_curr}): {result}")
        
        # 单位转换
        if "公里" in task or "英里" in task or "米" in task or "英尺" in task:
            import re
            amount_match = re.search(r'(\d+)\s*(公里|米|英里|英尺)', task)
            if amount_match:
                amount = float(amount_match.group(1))
                from_unit_cn = amount_match.group(2)
                
                unit_map = {"公里": "km", "米": "m", "英里": "mile", "英尺": "ft"}
                
                to_unit_cn = None
                for unit in ["公里", "米", "英里", "英尺"]:
                    if unit in task and unit != from_unit_cn:
                        to_unit_cn = unit
                        break
                
                if to_unit_cn:
                    from_unit = unit_map[from_unit_cn]
                    to_unit = unit_map[to_unit_cn]
                    result = self.tools.unit_converter(amount, from_unit, to_unit)
                    results["unit"] = result
                    print(f"[{self.name}] 工具调用 - unit_converter({amount}, {from_unit}, {to_unit}): {result}")
        
        # 温度转换
        if "摄氏度" in task or "华氏度" in task:
            import re
            # 如果有天气数据，从中提取温度
            if "weather" in results:
                temp_match = re.search(r'温度(-?\d+)°C', results["weather"])
                if temp_match:
                    temp_c = float(temp_match.group(1))
                    result = self.tools.unit_converter(temp_c, "c", "f")
                    results["temperature_conversion"] = result
                    print(f"[{self.name}] 工具调用 - unit_converter({temp_c}, c, f): {result}")
        
        if "计算" in task or "+" in task or "-" in task or "*" in task:
            # 简单提取数学表达式（更复杂的可以用正则）
            import re
            expr_match = re.search(r'[\d+\-*/().\s]+', task)
            if expr_match:
                expr = expr_match.group().strip()
                calc_result = self.tools.calculator(expr)
                results["calculation"] = calc_result
                print(f"[{self.name}] 工具调用 - calculator({expr}): {calc_result}")
        
        if "时间" in task or "几点" in task:
            time_result = self.tools.get_time()
            results["time"] = time_result
            print(f"[{self.name}] 工具调用 - get_time(): {time_result}")
        
        if "推荐" in task or "活动" in task:
            if "weather" in results:
                # 从天气结果中提取信息
                weather_info = results["weather"]
                # 简单解析（实际应用可以更复杂）
                if "晴" in weather_info:
                    rec = self.tools.recommend_activity("晴朗", "20°C")
                elif "雨" in weather_info:
                    rec = self.tools.recommend_activity("小雨", "20°C")
                else:
                    rec = self.tools.recommend_activity("多云", "20°C")
                
                results["recommendation"] = rec
                print(f"[{self.name}] 工具调用 - recommend_activity: {rec}")
        
        return results


class ReasoningAgent(BaseAgent):
    """推理代理 - 负责分析和总结"""
    
    def __init__(self, name: str, llm: OllamaAPI):
        super().__init__(name, "推理与总结", llm)
    
    def get_system_prompt(self) -> str:
        return f"""你是 {self.name}，角色是 {self.role}。

你的职责:
1. 接收其他代理收集的原始数据
2. 进行逻辑推理和分析
3. 生成清晰、有用的总结和建议

工作原则:
- 基于事实进行推理
- 提供有洞察力的分析
- 给出实用的建议
- 保持简洁明了
"""
    
    def process(self, task: str, data: Dict[str, Any]) -> str:
        """处理推理任务"""
        print(f"\n[{self.name}] 开始推理分析...")
        
        # 构建数据摘要
        data_summary = "收集到的数据:\n"
        for key, value in data.items():
            data_summary += f"- {key}: {value}\n"
        
        prompt = f"""{self.get_system_prompt()}

原始任务: {task}

{data_summary}

请基于以上数据进行分析和总结，给出有用的建议。保持简洁。
"""
        
        response = self.llm.generate(prompt, max_tokens=400)
        print(f"[{self.name}] 推理结果:\n{response}\n")
        
        return response


class CoordinatorAgent(BaseAgent):
    """协调代理 - 负责任务分配和流程控制"""
    
    def __init__(self, name: str, llm: OllamaAPI):
        super().__init__(name, "协调与调度", llm)
        self.agents: Dict[str, BaseAgent] = {}
    
    def register_agent(self, agent: BaseAgent):
        """注册代理"""
        self.agents[agent.name] = agent
        print(f"[{self.name}] 注册代理: {agent.name} ({agent.role})")
    
    def get_system_prompt(self) -> str:
        agents_info = "\n".join([f"- {name}: {agent.role}" 
                                 for name, agent in self.agents.items()])
        
        return f"""你是 {self.name}，角色是 {self.role}。

可用的代理:
{agents_info}

你的职责:
1. 分析用户任务
2. 制定执行计划
3. 协调各个代理的工作
4. 整合最终结果

输出格式:
任务分析: [分析内容]
执行计划: [步骤列表]
"""
    
    def process(self, task: str) -> str:
        """协调处理任务"""
        print(f"\n{'='*60}")
        print(f"[{self.name}] 接收到任务: {task}")
        print(f"{'='*60}")
        
        # 分析任务
        prompt = f"{self.get_system_prompt()}\n\n用户任务: {task}\n\n请制定执行计划。"
        plan = self.llm.generate(prompt, max_tokens=300)
        print(f"\n[{self.name}] 执行计划:\n{plan}\n")
        
        # 执行流程: SearchAgent -> ReasoningAgent
        results = {}
        
        # 第一步: 搜索代理收集数据
        if "SearchAgent" in self.agents or "搜索代理" in self.agents:
            search_agent = self.agents.get("SearchAgent") or self.agents.get("搜索代理")
            search_results = search_agent.process(task)
            results.update(search_results)
        
        # 第二步: 推理代理分析总结
        final_answer = ""
        if "ReasoningAgent" in self.agents or "推理代理" in self.agents:
            reasoning_agent = self.agents.get("ReasoningAgent") or self.agents.get("推理代理")
            final_answer = reasoning_agent.process(task, results)
        
        # 整合最终结果
        print(f"\n{'='*60}")
        print(f"[{self.name}] 任务完成")
        print(f"{'='*60}")
        
        # 显示最终答案
        if final_answer:
            print(f"\n【最终答案】\n{final_answer}\n")
        elif results:
            print(f"\n【收集到的数据】")
            for key, value in results.items():
                print(f"- {key}: {value}")
            print()
        
        return final_answer if final_answer else "任务已完成，请查看上方数据。"


class MultiAgentSystem:
    """多代理系统 - 管理所有代理"""
    
    def __init__(self, llm: OllamaAPI):
        self.llm = llm
        self.tools = ToolBox()
        
        # 创建代理
        self.coordinator = CoordinatorAgent("协调者", llm)
        self.search_agent = SearchAgent("搜索代理", llm, self.tools)
        self.reasoning_agent = ReasoningAgent("推理代理", llm)
        
        # 注册代理
        self.coordinator.register_agent(self.search_agent)
        self.coordinator.register_agent(self.reasoning_agent)
        
        print("\n多代理系统初始化完成!")
        print(f"- {self.coordinator.name}: {self.coordinator.role}")
        print(f"- {self.search_agent.name}: {self.search_agent.role}")
        print(f"- {self.reasoning_agent.name}: {self.reasoning_agent.role}\n")
    
    def run(self, task: str) -> str:
        """运行多代理系统"""
        return self.coordinator.process(task)


def main():
    """主函数 - 多代理系统演示"""
    print("\n" + "="*60)
    print("  Multi-Agent System - 多代理协作系统")
    print("  Agent1: 搜索与工具调用")
    print("  Agent2: 推理与总结")
    print("  Agent3: 协调者")
    print("="*60 + "\n")
    
    # 初始化系统
    llm = OllamaAPI(model="gemma3:latest")
    system = MultiAgentSystem(llm)
    
    # 测试任务
    test_tasks = [
        "查询北京的天气，并根据天气情况推荐一些适合的活动",
        "上海现在天气怎么样？我应该穿什么衣服？",
        "计算 (100 + 200) * 3 并告诉我现在几点了",
    ]
    
    print("开始测试多代理协作...\n")
    
    for i, task in enumerate(test_tasks, 1):
        print(f"\n\n{'#'*60}")
        print(f"# 测试案例 {i}")
        print(f"{'#'*60}\n")
        
        try:
            result = system.run(task)
            print(f"\n最终输出:\n{result}\n")
            print("="*60)
            
            if i < len(test_tasks):
                input("\n按 Enter 继续下一个测试...\n")
        except KeyboardInterrupt:
            print("\n\n测试中断")
            break
        except Exception as e:
            print(f"错误: {e}")
            continue


if __name__ == "__main__":
    main()
