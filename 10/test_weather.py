"""
测试天气API - 验证真实API功能（无模拟数据）
"""

from main import ToolBox

def test_weather_api():
    """测试天气API"""
    tools = ToolBox()
    
    print("="*70)
    print("  天气API测试 - 仅使用真实API（已删除模拟数据）")
    print("="*70 + "\n")
    
    # 测试多个城市
    cities = ["北京", "上海", "广州", "深圳", "杭州", "不存在的城市"]
    
    for city in cities:
        print(f"查询城市: {city}")
        result = tools.get_weather(city)
        print(f"结果: {result}")
        print("-" * 70)
        print()
    
    print("\n说明:")
    print("- 所有结果均来自 OpenWeatherMap 实时API")
    print("- 如果看到错误信息，说明API调用失败（非模拟数据）")
    print("- 已删除所有模拟天气数据作为后备方案")
    print()

if __name__ == "__main__":
    try:
        test_weather_api()
    except Exception as e:
        print(f"测试错误: {e}")
        import traceback
        traceback.print_exc()
