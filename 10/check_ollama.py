"""
检查Ollama配置和可用模型
"""

import requests
import json

def check_ollama():
    """检查Ollama服务和模型"""
    base_url = "http://localhost:11434"
    
    print("="*70)
    print("  Ollama 配置检查")
    print("="*70 + "\n")
    
    # 1. 检查Ollama服务是否运行
    print("【1】检查 Ollama 服务...")
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            print("✓ Ollama 服务正在运行\n")
            
            # 2. 列出所有可用模型
            data = response.json()
            models = data.get("models", [])
            
            if models:
                print("【2】可用的模型:")
                for i, model in enumerate(models, 1):
                    name = model.get("name", "未知")
                    size = model.get("size", 0) / (1024**3)  # 转换为GB
                    print(f"  {i}. {name} ({size:.2f} GB)")
                print()
            else:
                print("⚠️  未找到已安装的模型\n")
                print("请先下载模型:")
                print("  ollama pull gemma3:latest")
                print("  ollama pull gemma2:latest")
                print("  ollama pull llama3:latest")
                print()
                return
            
            # 3. 测试模型
            print("【3】测试模型调用...")
            
            # 推荐的模型列表
            recommended_models = ["gemma3:latest", "gemma2:latest", "llama3:latest"]
            available_model = None
            
            # 找到第一个可用的模型
            for model in models:
                model_name = model.get("name", "")
                if any(rec in model_name for rec in recommended_models):
                    available_model = model_name
                    break
            
            if not available_model and models:
                available_model = models[0].get("name", "")
            
            if available_model:
                print(f"测试模型: {available_model}")
                
                test_payload = {
                    "model": available_model,
                    "prompt": "你好，请用一句话介绍你自己。",
                    "stream": False,
                    "options": {
                        "num_predict": 50
                    }
                }
                
                response = requests.post(f"{base_url}/api/generate", 
                                       json=test_payload, 
                                       timeout=30)
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result.get("response", "").strip()
                    print(f"✓ 模型响应成功")
                    print(f"回答: {answer[:100]}...")
                    print()
                    
                    print("【4】推荐配置:")
                    print(f"在 config.py 中设置:")
                    print(f'  OLLAMA_MODEL = "{available_model}"')
                    print()
                else:
                    print(f"✗ 模型调用失败: {response.status_code}")
                    print(f"错误: {response.text}")
                    print()
            
        else:
            print(f"✗ 无法访问 Ollama API: {response.status_code}")
            print()
            
    except requests.exceptions.ConnectionError:
        print("✗ 无法连接到 Ollama 服务")
        print()
        print("请确保:")
        print("  1. Ollama 已安装: https://ollama.ai")
        print("  2. Ollama 服务正在运行: ollama serve")
        print("  3. 默认端口 11434 未被占用")
        print()
        
    except Exception as e:
        print(f"✗ 检查失败: {e}")
        print()

if __name__ == "__main__":
    try:
        check_ollama()
    except KeyboardInterrupt:
        print("\n\n检查中断")
    except Exception as e:
        print(f"\n错误: {e}")
