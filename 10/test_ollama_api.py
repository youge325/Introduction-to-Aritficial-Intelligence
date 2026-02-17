"""
测试Ollama API调用
"""

from main import OllamaAPI

def test_ollama_api():
    """测试Ollama API"""
    print("="*70)
    print("  测试 Ollama API 调用")
    print("="*70 + "\n")
    
    # 测试1: 使用gemma3:latest
    print("【测试1】使用 gemma3:latest 模型")
    llm = OllamaAPI(model="gemma3:latest")
    print(f"模型: {llm.model}")
    print(f"API URL: {llm.api_url}")
    
    response = llm.generate("你好，请用一句话介绍你自己。", max_tokens=50)
    print(f"响应: {response}")
    print()
    
    # 测试2: 简单问题
    print("【测试2】简单数学问题")
    response = llm.generate("1+1等于几？请只回答数字。", max_tokens=10)
    print(f"响应: {response}")
    print()
    
    # 测试3: 检查是否有错误
    if "错误" in response or "Error" in response:
        print("⚠️  检测到错误，可能的原因:")
        print("  1. Ollama 服务未运行 - 运行: ollama serve")
        print("  2. 模型未下载 - 运行: ollama pull gemma3:latest")
        print("  3. 端口被占用 - 检查端口 11434")
        print()
    else:
        print("✓ API 调用成功！")
        print()

if __name__ == "__main__":
    try:
        test_ollama_api()
    except Exception as e:
        print(f"测试错误: {e}")
        import traceback
        traceback.print_exc()
