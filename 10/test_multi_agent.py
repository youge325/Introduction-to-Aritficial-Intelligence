"""
快速测试多代理系统
"""

from main import OllamaAPI
from multi_agent import MultiAgentSystem
import config

def quick_test():
    """快速测试"""
    print("="*70)
    print("  快速测试多代理系统")
    print("="*70 + "\n")
    
    llm = OllamaAPI(model=config.OLLAMA_MODEL)
    system = MultiAgentSystem(llm)
    
    # 简单测试
    test_query = "上海现在天气怎么样？"
    
    print(f"测试问题: {test_query}\n")
    print("-" * 70)
    
    result = system.run(test_query)
    
    print("-" * 70)
    print(f"\n返回结果: {result}\n")

if __name__ == "__main__":
    quick_test()
