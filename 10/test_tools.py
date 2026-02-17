"""
测试工具脚本 - 验证真实API功能
"""

from main import ToolBox
import config

def test_all_tools():
    """测试所有工具"""
    tools = ToolBox()
    
    print("="*60)
    print("  测试工具功能 - 真实API调用")
    print("="*60 + "\n")
    
    # 测试1: 计算器
    print("【测试1】计算器")
    print("输入: (123 + 456) * 2")
    result = tools.calculator("(123 + 456) * 2")
    print(f"输出: {result}")
    print()
    
    # 测试2: 实时天气
    print("【测试2】实时天气查询（真实API）")
    print("输入: 北京")
    result = tools.get_weather("北京")
    print(f"输出: {result}")
    if "错误" in result:
        print("⚠️  API调用失败，请检查API密钥和网络连接")
    else:
        print("✓ 成功获取真实天气数据")
    print()
    
    # 测试3: 时间
    print("【测试3】获取时间")
    result = tools.get_time()
    print(f"输出: {result}")
    print()
    
    # 测试4: 活动推荐
    print("【测试4】活动推荐")
    print("输入: 晴朗, 20°C")
    result = tools.recommend_activity("晴朗", "20°C")
    print(f"输出: {result}")
    print()
    
    # 测试5: 货币转换
    print("【测试5】货币转换")
    print("输入: 100, USD, CNY")
    result = tools.convert_currency(100, "USD", "CNY")
    print(f"输出: {result}")
    if "错误" not in result:
        print("✓ 成功获取实时汇率")
    print()
    
    # 测试6: 单位转换
    print("【测试6】单位转换")
    print("输入: 10, km, mile")
    result = tools.unit_converter(10, "km", "mile")
    print(f"输出: {result}")
    print()
    
    # 测试7: 网络搜索
    print("【测试7】网络搜索")
    print("输入: Python programming language")
    result = tools.search_web("Python programming language")
    print(f"输出: {result[:200]}...")  # 只显示前200字符
    print()
    
    print("="*60)
    print("  所有工具测试完成")
    print("="*60)
    
    # 显示配置信息
    print("\n当前配置:")
    print(f"- 天气API密钥: {'已配置' if config.WEATHER_API_KEY else '未配置(使用模拟数据)'}")
    print(f"- Ollama模型: {config.OLLAMA_MODEL}")
    print(f"- Ollama地址: {config.OLLAMA_BASE_URL}")
    print()
    
    # 测试API连接
    print("测试API连接...")
    try:
        import requests
        
        # 测试天气API
        if config.WEATHER_API_KEY:
            url = f"http://api.openweathermap.org/data/2.5/weather"
            params = {"q": "Beijing", "appid": config.WEATHER_API_KEY, "units": "metric"}
            resp = requests.get(url, params=params, timeout=5)
            if resp.status_code == 200:
                print("✓ 天气API连接正常")
            else:
                print(f"✗ 天气API连接失败: {resp.status_code}")
        
        # 测试货币API
        url = "https://api.exchangerate-api.com/v4/latest/USD"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            print("✓ 货币转换API连接正常")
        else:
            print(f"✗ 货币转换API连接失败: {resp.status_code}")
        
        # 测试搜索API
        url = "https://api.duckduckgo.com/"
        params = {"q": "test", "format": "json"}
        resp = requests.get(url, params=params, timeout=5)
        if resp.status_code == 200:
            print("✓ 搜索API连接正常")
        else:
            print(f"✗ 搜索API连接失败: {resp.status_code}")
            
    except Exception as e:
        print(f"✗ API连接测试出错: {e}")
    
    print()


if __name__ == "__main__":
    try:
        test_all_tools()
    except KeyboardInterrupt:
        print("\n\n测试中断")
    except Exception as e:
        print(f"\n测试错误: {e}")
        import traceback
        traceback.print_exc()
