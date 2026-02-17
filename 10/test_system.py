"""
完整系统测试 - 验证所有组件
"""

from main import OllamaAPI, ToolBox, Memory, ReActAgent
import config

def test_full_system():
    """测试完整系统"""
    print("="*70)
    print("  完整系统测试")
    print("="*70 + "\n")
    
    # 1. 测试Ollama API
    print("【1】测试 Ollama API")
    llm = OllamaAPI(model=config.OLLAMA_MODEL)
    response = llm.generate("你好", max_tokens=20)
    if "错误" in response:
        print(f"✗ API测试失败: {response}")
        return
    else:
        print(f"✓ API测试成功: {response[:50]}...")
    print()
    
    # 2. 测试工具
    print("【2】测试工具")
    tools = ToolBox()
    
    # 计算器
    result = tools.calculator("2+2")
    print(f"  计算器: {result}")
    
    # 天气
    result = tools.get_weather("北京")
    print(f"  天气: {result[:60]}...")
    
    # 时间
    result = tools.get_time()
    print(f"  时间: {result}")
    print()
    
    # 3. 测试记忆
    print("【3】测试记忆管理")
    memory = Memory(max_history=5)
    memory.add_message("user", "你好")
    memory.add_message("assistant", "你好！")
    context = memory.get_context()
    print(f"  记忆内容: {len(context)} 字符")
    print()
    
    # 4. 测试简单的Agent
    print("【4】测试 ReAct Agent（简单问题）")
    agent = ReActAgent(llm, tools, memory)
    
    # 使用一个简单的问题
    query = "计算 5 + 3 的结果"
    print(f"  问题: {query}")
    print("  开始推理...")
    print("-" * 70)
    
    result = agent.run(query)
    
    print("-" * 70)
    if "错误" in result:
        print(f"✗ Agent测试失败: {result}")
    else:
        print(f"✓ Agent测试成功")
        print(f"  最终答案: {result}")
    print()
    
    print("="*70)
    print("  测试完成")
    print("="*70)

if __name__ == "__main__":
    try:
        test_full_system()
    except KeyboardInterrupt:
        print("\n\n测试中断")
    except Exception as e:
        print(f"\n测试错误: {e}")
        import traceback
        traceback.print_exc()
