"""
测试智谱AI API 连接
用于验证 API 配置是否正确
"""
import os
import sys

# 添加 src 目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from llm_client import get_llm_client


def test_api():
    """测试 API 连接"""
    print("="*50)
    print("测试智谱AI API 连接")
    print("="*50)
    
    # 检查 API Key
    api_key = os.getenv('ZHIPUAI_API_KEY')
    if not api_key:
        print("❌ 错误: 未找到 API 密钥")
        print("请设置环境变量 ZHIPUAI_API_KEY")
        print("例如: export ZHIPUAI_API_KEY='your_api_key'")
        return False
    
    print(f"✓ 找到 API 密钥: {api_key[:10]}...")
    
    try:
        # 创建客户端
        print("\n正在初始化客户端...")
        client = get_llm_client()
        print("✓ 客户端初始化成功")
        
        # 测试调用
        print("\n正在测试 API 调用...")
        test_prompt = "请用一句话介绍你自己。"
        response = client.call(test_prompt, temperature=0.7, max_tokens=100)
        
        if response:
            print("✓ API 调用成功！")
            print(f"\n响应内容: {response}")
            return True
        else:
            print("❌ API 调用失败: 响应为空")
            return False
            
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_api()
    if success:
        print("\n" + "="*50)
        print("✅ API 配置成功，可以开始使用！")
        print("="*50)
    else:
        print("\n" + "="*50)
        print("❌ API 配置失败，请检查配置")
        print("="*50)
        sys.exit(1)

