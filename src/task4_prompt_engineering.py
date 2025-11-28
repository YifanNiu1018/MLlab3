"""
任务四：修复代码生成（使用提示工程）
使用 LLM 和提示工程方法生成修复后的代码
"""
import os
import argparse
import json
from typing import List, Tuple
from tqdm import tqdm
import re

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from task4_code_fix import exact_match, code_bleu
from llm_client import get_llm_client


def create_prompt(old_code: str, comment: str) -> str:
    """创建提示词"""
    prompt = f"""你是一个代码修复专家。请根据评审意见修复以下代码。

评审意见:
{comment}

需要修复的代码:
```python
{old_code}
```

请生成修复后的代码，修复后的代码应该：
1. 解决评审意见中提到的问题
2. 保持代码的功能性
3. 遵循最佳实践

修复后的代码：
```python
"""
    return prompt


def call_llm(prompt: str, model_name: str = "glm-4", api_key: str = None) -> str:
    """
    调用 LLM API（智谱AI）
    
    Args:
        prompt: 提示词
        model_name: 模型名称，默认为 glm-4
        api_key: API密钥，如果为None则从环境变量读取
        
    Returns:
        LLM 生成的文本
    """
    client = get_llm_client(api_key=api_key, model_name=model_name)
    return client.call(prompt, temperature=0.3, max_tokens=1024)  # 代码生成使用较低温度


def extract_code_from_response(response: str) -> str:
    """从 LLM 响应中提取代码"""
    # 尝试提取代码块
    code_blocks = re.findall(r'```(?:python)?\n?(.*?)```', response, re.DOTALL)
    if code_blocks:
        return code_blocks[0].strip()
    
    # 如果没有代码块，返回整个响应
    return response.strip()


def evaluate_with_prompt_engineering(test_data: List[Tuple[str, str, str]], model_name: str = "glm-4", api_key: str = None):
    """使用提示工程方法评估"""
    print(f"使用提示工程方法生成修复代码（模型: {model_name}）...")
    
    all_predictions = []
    all_references = []
    
    for old_code, comment, new_code in tqdm(test_data, desc="生成中"):
        # 创建提示
        prompt = create_prompt(old_code, comment)
        
        # 调用 LLM
        response = call_llm(prompt, model_name=model_name, api_key=api_key)
        
        # 提取生成的代码
        generated_code = extract_code_from_response(response)
        
        all_predictions.append(generated_code)
        all_references.append(new_code)
    
    # 计算指标
    print("计算评估指标...")
    
    em = exact_match(all_references, all_predictions)
    codebleu = code_bleu(all_references, all_predictions)
    
    metrics = {
        'Exact Match': em,
        'CodeBLEU': codebleu
    }
    
    print("\n" + "="*50)
    print("任务四：修复代码生成（提示工程）评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def main():
    parser = argparse.ArgumentParser(description='任务四：修复代码生成（提示工程）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task4_prompt', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称（如 glm-4, glm-4-flash）')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥（也可通过环境变量 ZHIPUAI_API_KEY 设置）')
    parser.add_argument('--max_eval_samples', type=int, default=None, help='最大评估样本数')
    
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task4')
    test_data = test_dataset.get_task4_data()
    
    if args.max_eval_samples:
        test_data = test_data[:args.max_eval_samples]
        print(f"只评估前 {args.max_eval_samples} 条数据")
    
    print(f"测试集: {len(test_data)} 条")
    
    # 评估
    metrics, predictions, references = evaluate_with_prompt_engineering(
        test_data, model_name=args.model_name, api_key=args.api_key
    )
    
    # 保存结果
    os.makedirs(args.output_dir, exist_ok=True)
    
    def convert_to_python_type(obj):
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        elif isinstance(obj, dict):
            return {k: convert_to_python_type(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_python_type(item) for item in obj]
        else:
            return obj
    
    results = {
        'metrics': convert_to_python_type(metrics),
        'samples': [
            {
                'old_code': old,
                'comment': comment,
                'prediction': pred,
                'reference': ref
            }
            for (old, comment, _), pred, ref in zip(test_data[:20], predictions[:20], references[:20])
        ],
        'method': 'prompt_engineering',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()

