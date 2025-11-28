"""
任务三：评审意见生成（使用提示工程）
使用 LLM 和提示工程方法生成评审意见
"""
import os
import argparse
import json
from typing import List, Tuple
from tqdm import tqdm
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from task3_review_generation import calculate_bleu, calculate_rouge_l
from llm_client import get_llm_client


def create_prompt(code_diff: str) -> str:
    """创建提示词"""
    prompt = f"""你是一个代码评审专家。请分析以下代码变更，生成专业的代码评审意见。

代码变更（diff）:
```
{code_diff}
```

请生成评审意见，指出代码中的问题、改进建议或需要注意的地方。评审意见应该：
1. 明确指出问题所在
2. 提供改进建议
3. 简洁明了，易于理解

评审意见：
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


def evaluate_with_prompt_engineering(test_data: List[Tuple[str, str]], tokenizer, model_name: str = "glm-4", api_key: str = None):
    """使用提示工程方法评估"""
    print(f"使用提示工程方法生成评审意见（模型: {model_name}）...")
    
    all_predictions = []
    all_references = []
    
    for code_diff, comment in tqdm(test_data, desc="生成中"):
        # 创建提示
        prompt = create_prompt(code_diff)
        
        # 调用 LLM
        response = call_llm(prompt, model_name=model_name, api_key=api_key)
        
        # 提取生成的评审意见（去除提示部分）
        generated_comment = response.strip()
        
        all_predictions.append(generated_comment)
        all_references.append(comment)
    
    # 计算指标
    print("计算评估指标...")
    
    bleu4 = calculate_bleu(all_references, all_predictions, tokenizer)
    rouge_l = calculate_rouge_l(all_references, all_predictions)
    
    # BERTScore（可选）
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(all_predictions, all_references, lang='en', verbose=True)
        bertscore = F1.mean().item()
    except:
        bertscore = 0.0
    
    metrics = {
        'BLEU-4': bleu4,
        'ROUGE-L': rouge_l,
        'BERTScore': bertscore
    }
    
    print("\n" + "="*50)
    print("任务三：评审意见生成（提示工程）评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def main():
    parser = argparse.ArgumentParser(description='任务三：评审意见生成（提示工程）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task3_prompt', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称（如 glm-4, glm-4-flash）')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥（也可通过环境变量 ZHIPUAI_API_KEY 设置）')
    parser.add_argument('--max_eval_samples', type=int, default=None, help='最大评估样本数')
    
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task3')
    test_data = test_dataset.get_task3_data()
    
    if args.max_eval_samples:
        test_data = test_data[:args.max_eval_samples]
        print(f"只评估前 {args.max_eval_samples} 条数据")
    
    print(f"测试集: {len(test_data)} 条")
    
    # 加载 tokenizer（用于 BLEU 计算）
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base')
    
    # 评估
    metrics, predictions, references = evaluate_with_prompt_engineering(
        test_data, tokenizer, model_name=args.model_name, api_key=args.api_key
    )
    
    # 保存结果
    os.makedirs(args.output_dir, exist_ok=True)
    
    def convert_to_python_type(obj):
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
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
                'prediction': pred,
                'reference': ref
            }
            for pred, ref in zip(predictions[:50], references[:50])
        ],
        'method': 'prompt_engineering',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()

