"""
任务三：评审意见生成（AI Agent方法）
使用AI Agent架构完成评审意见生成任务
"""
import os
import argparse
import json
from typing import List, Tuple
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from task3_review_generation import calculate_bleu, calculate_rouge_l
from ai_agent import CodeReviewAgent, TaskType
from transformers import AutoTokenizer


def evaluate_with_ai_agent(test_data: List[Tuple[str, str]], tokenizer, api_key: str = None, model_name: str = "glm-4"):
    """使用AI Agent方法评估"""
    print(f"使用AI Agent方法生成评审意见（模型: {model_name}）...")
    
    agent = CodeReviewAgent(api_key=api_key, model_name=model_name)
    
    all_predictions = []
    all_references = []
    
    for code_diff, comment in tqdm(test_data, desc="生成中"):
        # 准备输入数据
        input_data = {
            "code_diff": code_diff,
            "code": code_diff
        }
        
        # 运行Agent任务
        result = agent.run_task(TaskType.REVIEW_GENERATION, input_data)
        
        # 提取生成的评审意见
        generated_comment = extract_review_comment(result)
        
        all_predictions.append(generated_comment)
        all_references.append(comment)
    
    # 计算指标
    print("计算评估指标...")
    
    bleu = calculate_bleu(all_references, all_predictions, tokenizer)
    rouge_l = calculate_rouge_l(all_references, all_predictions)
    
    metrics = {
        'BLEU-4': bleu,
        'ROUGE-L': rouge_l
    }
    
    print("\n" + "="*50)
    print("任务三：评审意见生成（AI Agent）评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def extract_review_comment(result: str) -> str:
    """从Agent结果中提取评审意见"""
    if isinstance(result, dict):
        result_str = str(result.get("result", ""))
    else:
        result_str = str(result)
    
    # 清理结果文本
    result_str = result_str.strip()
    
    # 如果包含评审意见标记，提取相关部分
    if "评审意见" in result_str:
        parts = result_str.split("评审意见")
        if len(parts) > 1:
            result_str = parts[1].strip()
            if result_str.startswith(":"):
                result_str = result_str[1:].strip()
    
    return result_str


def main():
    parser = argparse.ArgumentParser(description='任务三：评审意见生成（AI Agent）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task3_agent', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥')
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
    
    # 加载tokenizer（用于BLEU计算）
    print("加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('microsoft/codereviewer')
    
    # 评估
    metrics, predictions, references = evaluate_with_ai_agent(
        test_data, tokenizer, api_key=args.api_key, model_name=args.model_name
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
                'code_diff': code_diff[:200] + "..." if len(code_diff) > 200 else code_diff,
                'prediction': pred,
                'reference': ref
            }
            for (code_diff, _), pred, ref in zip(test_data[:20], predictions[:20], references[:20])
        ],
        'method': 'ai_agent',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()

