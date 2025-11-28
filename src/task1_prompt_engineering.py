"""
任务一：代码质量评估（使用提示工程）
使用 LLM 和提示工程方法完成代码质量评估
"""
import os
import argparse
import json
from typing import List, Tuple
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from utils import calculate_classification_metrics, print_metrics
from llm_client import get_llm_client


def create_prompt(code_diff: str) -> str:
    """创建提示词"""
    prompt = f"""你是一个代码评审专家。请分析以下代码变更，判断是否需要人工评审。

代码变更（diff）:
```
{code_diff}
```

请回答：
1. 是否需要人工评审？（是/否）
2. 简要说明原因

回答格式：
需要评审: [是/否]
原因: [简要说明]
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
    return client.call(prompt, temperature=0.7, max_tokens=512)


def parse_llm_response(response: str) -> int:
    """解析 LLM 响应，提取标签"""
    response_lower = response.lower()
    if "需要评审: 是" in response_lower or "是" in response_lower[:50]:
        return 1
    elif "需要评审: 否" in response_lower or "否" in response_lower[:50]:
        return 0
    else:
        # 默认返回需要评审
        return 1


def evaluate_with_prompt_engineering(test_data: List[Tuple[str, int]], model_name: str = "glm-4", api_key: str = None):
    """使用提示工程方法评估"""
    print(f"使用提示工程方法进行评估（模型: {model_name}）...")
    
    all_predictions = []
    all_labels = []
    
    for code_diff, label in tqdm(test_data, desc="评估中"):
        # 创建提示
        prompt = create_prompt(code_diff)
        
        # 调用 LLM
        response = call_llm(prompt, model_name=model_name, api_key=api_key)
        
        # 解析响应
        prediction = parse_llm_response(response)
        
        all_predictions.append(prediction)
        all_labels.append(label)
    
    # 计算指标
    metrics = calculate_classification_metrics(all_labels, all_predictions)
    print_metrics(metrics, "任务一：代码质量评估（提示工程）")
    
    return metrics, all_predictions, all_labels


def main():
    parser = argparse.ArgumentParser(description='任务一：代码质量评估（提示工程）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task1_prompt', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称（如 glm-4, glm-4-flash）')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥（也可通过环境变量 ZHIPUAI_API_KEY 设置）')
    parser.add_argument('--max_eval_samples', type=int, default=None, help='最大评估样本数')
    
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task1')
    test_data = test_dataset.get_task1_data()
    
    if args.max_eval_samples:
        test_data = test_data[:args.max_eval_samples]
        print(f"只评估前 {args.max_eval_samples} 条数据")
    
    print(f"测试集: {len(test_data)} 条")
    
    # 评估
    metrics, predictions, labels = evaluate_with_prompt_engineering(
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
        'predictions': convert_to_python_type(predictions),
        'labels': convert_to_python_type(labels),
        'method': 'prompt_engineering',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()


