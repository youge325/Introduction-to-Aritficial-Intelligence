"""
演示脚本 - 展示单代理和多代理系统的使用
"""

import sys
from main import OllamaAPI, ToolBox, Memory, ReActAgent
from multi_agent import MultiAgentSystem
import config


def print_header(title: str):
    """打印标题"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def test_single_agent():
    """测试单代理系统"""
    print_header("单代理系统演示 (ReAct 风格)")
    
    # 初始化
    llm = OllamaAPI(model=config.OLLAMA_MODEL)
    tools = ToolBox()
    memory = Memory(max_history=config.MAX_MEMORY_HISTORY)
    agent = ReActAgent(llm, tools, memory)
    
    # 测试案例 - 展示真实API功能
    test_cases = [
        {
            "name": "实时天气查询 + 活动推荐",
            "query": "北京现在的实时天气怎么样？根据天气推荐一些适合的活动",
            "description": "使用真实天气API获取实时数据并推荐活动"
        },
        {
            "name": "货币转换",
            "query": "100美元等于多少人民币？",
            "description": "使用实时汇率API进行货币转换"
        },
        {
            "name": "单位转换",
            "query": "10公里等于多少英里？",
            "description": "测试单位转换工具"
        },
        {
            "name": "数学计算",
            "query": "计算 (123 + 456) * 2 的结果",
            "description": "测试计算器工具的使用"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n{'#'*70}")
        print(f"# 测试案例 {i}: {case['name']}")
        print(f"# 说明: {case['description']}")
        print(f"{'#'*70}\n")
        
        try:
            result = agent.run(case['query'])
            print(f"\n✓ 测试完成")
            
            if i < len(test_cases):
                response = input("\n按 Enter 继续下一个测试，或输入 'q' 退出: ")
                if response.lower() == 'q':
                    break
        except Exception as e:
            print(f"\n✗ 测试失败: {e}")
            continue


def test_multi_agent():
    """测试多代理系统"""
    print_header("多代理协作系统演示")
    
    # 初始化
    llm = OllamaAPI(model=config.OLLAMA_MODEL)
    system = MultiAgentSystem(llm)
    
    # 测试案例
    test_cases = [
        {
            "name": "实时天气 + 活动推荐 (多代理协作)",
            "query": "查询上海的实时天气，并根据天气情况推荐一些适合的活动和穿衣建议",
            "description": "搜索代理获取真实天气数据 -> 推理代理分析并给建议"
        },
        {
            "name": "货币+单位转换综合",
            "query": "50英镑等于多少美元？100米等于多少英尺？",
            "description": "展示多代理协作处理多个工具调用"
        },
        {
            "name": "综合查询",
            "query": "广州现在天气怎么样？温度多少摄氏度相当于多少华氏度？",
            "description": "天气查询 + 温度转换的组合"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n{'#'*70}")
        print(f"# 测试案例 {i}: {case['name']}")
        print(f"# 说明: {case['description']}")
        print(f"{'#'*70}\n")
        
        try:
            result = system.run(case['query'])
            print(f"\n✓ 多代理协作完成")
            
            if i < len(test_cases):
                response = input("\n按 Enter 继续下一个测试，或输入 'q' 退出: ")
                if response.lower() == 'q':
                    break
        except Exception as e:
            print(f"\n✗ 测试失败: {e}")
            continue


def interactive_mode():
    """交互模式 - 让用户输入自定义查询"""
    print_header("交互模式")
    
    print("选择模式:")
    print("1. 单代理模式 (ReAct)")
    print("2. 多代理协作模式")
    
    choice = input("\n请选择 (1/2): ").strip()
    
    llm = OllamaAPI(model=config.OLLAMA_MODEL)
    
    if choice == "1":
        print("\n启动单代理模式...")
        tools = ToolBox()
        memory = Memory()
        agent = ReActAgent(llm, tools, memory)
        
        print("\n可用工具 (支持真实API):")
        print("- calculator(表达式): 数学计算")
        print("- get_weather(城市): 查询实时天气")
        print("- get_time(): 获取当前时间")
        print("- recommend_activity(天气, 温度): 推荐活动")
        print("- search_web(查询): 网络搜索")
        print("- convert_currency(金额, 源货币, 目标货币): 货币转换")
        print("- unit_converter(数值, 源单位, 目标单位): 单位转换")
        print("\n示例:")
        print("  - 北京现在天气怎么样？")
        print("  - 100美元等于多少人民币？")
        print("  - 10公里等于多少英里？")
        print("\n输入 'quit' 退出\n")
        
        while True:
            query = input("请输入您的问题: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            try:
                result = agent.run(query)
                print(f"\n答案: {result}\n")
                print("-"*70)
            except Exception as e:
                print(f"错误: {e}")
    
    elif choice == "2":
        print("\n启动多代理协作模式...")
        system = MultiAgentSystem(llm)
        
        print("\n代理角色:")
        print("- 协调者: 任务分配和流程控制")
        print("- 搜索代理: 工具调用和信息检索")
        print("- 推理代理: 数据分析和总结")
        print("\n输入 'quit' 退出\n")
        
        while True:
            query = input("请输入您的问题: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            try:
                result = system.run(query)
                print(f"\n最终答案: {result}\n")
                print("-"*70)
            except Exception as e:
                print(f"错误: {e}")
    
    else:
        print("无效选择")


def check_ollama_connection():
    """检查 Ollama 连接"""
    print("检查 Ollama 连接...")
    try:
        llm = OllamaAPI(model=config.OLLAMA_MODEL)
        response = llm.generate("你好", max_tokens=10)
        
        if "错误" in response or "无法连接" in response:
            print(f"\n✗ Ollama 连接失败!")
            print(f"  请确保:")
            print(f"  1. Ollama 已安装: https://ollama.ai")
            print(f"  2. Ollama 服务正在运行: ollama serve")
            print(f"  3. 模型已下载: ollama pull {config.OLLAMA_MODEL}")
            return False
        else:
            print(f"✓ Ollama 连接成功! (模型: {config.OLLAMA_MODEL})")
            return True
    except Exception as e:
        print(f"✗ 连接检查失败: {e}")
        return False


def main():
    """主函数"""
    print_header("LLM Agent System - 演示程序")
    
    print("配置信息:")
    print(f"- Ollama URL: {config.OLLAMA_BASE_URL}")
    print(f"- 模型: {config.OLLAMA_MODEL}")
    print(f"- 最大迭代次数: {config.MAX_ITERATIONS}")
    print(f"- 记忆容量: {config.MAX_MEMORY_HISTORY}")
    
    # 检查连接
    if not check_ollama_connection():
        sys.exit(1)
    
    print("\n请选择演示模式:")
    print("1. 单代理系统测试 (预设案例)")
    print("2. 多代理协作测试 (预设案例)")
    print("3. 交互模式 (自定义输入)")
    print("4. 完整演示 (所有测试)")
    print("5. 退出")
    
    choice = input("\n请选择 (1-5): ").strip()
    
    if choice == "1":
        test_single_agent()
    elif choice == "2":
        test_multi_agent()
    elif choice == "3":
        interactive_mode()
    elif choice == "4":
        test_single_agent()
        print("\n" + "="*70)
        input("\n按 Enter 继续多代理测试...")
        test_multi_agent()
    elif choice == "5":
        print("\n再见!")
    else:
        print("\n无效选择")
    
    print("\n演示结束!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n程序错误: {e}")
        sys.exit(1)
