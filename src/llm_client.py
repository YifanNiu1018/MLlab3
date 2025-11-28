"""
LLM 客户端封装
支持智谱AI API
"""
import os
from typing import Optional


class LLMClient:
    """LLM 客户端封装类"""
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "glm-4"):
        """
        初始化 LLM 客户端
        
        Args:
            api_key: 智谱AI API密钥，如果为None则从环境变量 ZHIPUAI_API_KEY 读取
            model_name: 模型名称，默认为 glm-4
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv('ZHIPUAI_API_KEY')
        
        if not self.api_key:
            raise ValueError(
                "未找到 API 密钥。请设置环境变量 ZHIPUAI_API_KEY 或通过参数传入 api_key"
            )
        
        try:
            from zhipuai import ZhipuAI
            self.client = ZhipuAI(api_key=self.api_key)
            self.available = True
        except ImportError:
            print("警告: 未安装 zhipuai 库，请运行: pip install zhipuai")
            self.client = None
            self.available = False
        except Exception as e:
            print(f"警告: 初始化智谱AI客户端失败: {e}")
            self.client = None
            self.available = False
    
    def call(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
        """
        调用 LLM API
        
        Args:
            prompt: 提示词
            temperature: 温度参数，控制生成的随机性
            max_tokens: 最大生成token数
            
        Returns:
            LLM 生成的文本
        """
        if not self.available or not self.client:
            # 如果 API 不可用，返回模拟响应
            return self._fallback_response(prompt)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # 提取生成的文本
            # 智谱AI SDK 的响应格式：response.choices[0].message.content
            if hasattr(response, 'choices') and response.choices and len(response.choices) > 0:
                choice = response.choices[0]
                if hasattr(choice, 'message'):
                    message = choice.message
                    if hasattr(message, 'content'):
                        return message.content
                    elif isinstance(message, dict):
                        return message.get('content', '')
                elif isinstance(choice, dict):
                    return choice.get('message', {}).get('content', '')
            
            # 如果以上都不匹配，尝试直接访问
            try:
                return response.choices[0].message.content
            except:
                return ""
                
        except Exception as e:
            print(f"调用智谱AI API失败: {e}")
            print("使用备用响应")
            return self._fallback_response(prompt)
    
    def _fallback_response(self, prompt: str) -> str:
        """备用响应（当API不可用时）"""
        # 简单的启发式规则
        if "TODO" in prompt or "FIXME" in prompt or "BUG" in prompt.upper():
            return "需要评审: 是\n原因: 代码中包含待办事项或潜在问题标记"
        elif len(prompt) > 500:
            return "需要评审: 是\n原因: 代码变更较大，需要仔细审查"
        else:
            return "需要评审: 否\n原因: 代码变更较小，风险较低"


# 全局客户端实例
_global_client = None


def get_llm_client(api_key: Optional[str] = None, model_name: str = "glm-4") -> LLMClient:
    """
    获取全局 LLM 客户端实例（单例模式）
    
    Args:
        api_key: API密钥
        model_name: 模型名称
        
    Returns:
        LLMClient 实例
    """
    global _global_client
    if _global_client is None:
        _global_client = LLMClient(api_key=api_key, model_name=model_name)
    return _global_client

