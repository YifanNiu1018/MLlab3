"""
任务四：修复代码生成（AI Agent方法）
使用AI Agent架构完成修复代码生成任务
"""
import os
import argparse
import json
import re
from typing import List, Tuple
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from task4_code_fix import exact_match, code_bleu
from ai_agent import CodeReviewAgent, TaskType


def evaluate_with_ai_agent(test_data: List[Tuple[str, str, str]], api_key: str = None, model_name: str = "glm-4"):
    """使用AI Agent方法评估"""
    print(f"使用AI Agent方法生成修复代码（模型: {model_name}）...")
    
    agent = CodeReviewAgent(api_key=api_key, model_name=model_name)
    
    all_predictions = []
    all_references = []
    
    for old_code, comment, new_code in tqdm(test_data, desc="生成中"):
        # 准备输入数据
        input_data = {
            "old_code": old_code,
            "comment": comment,
            "review_comment": comment
        }
        
        # 运行Agent任务
        result = agent.run_task(TaskType.CODE_FIX, input_data)
        
        # 提取生成的代码
        generated_code = extract_code_from_result(result)
        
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
    print("任务四：修复代码生成（AI Agent）评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def extract_code_from_result(result: str) -> str:
    """从Agent结果中提取代码"""
    if isinstance(result, dict):
        result_str = str(result.get("result", ""))
    else:
        result_str = str(result)
    
    # 尝试提取代码块
    code_blocks = re.findall(r'```(?:python)?\n?(.*?)```', result_str, re.DOTALL)
    if code_blocks:
        return code_blocks[0].strip()
    
    # 如果没有代码块，返回整个响应
    return result_str.strip()


def main():
    parser = argparse.ArgumentParser(description='任务四：修复代码生成（AI Agent）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task4_agent', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥')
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
    metrics, predictions, references = evaluate_with_ai_agent(
        test_data, api_key=args.api_key, model_name=args.model_name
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
                'old_code': old[:200] + "..." if len(old) > 200 else old,
                'comment': comment,
                'prediction': pred[:200] + "..." if len(pred) > 200 else pred,
                'reference': ref[:200] + "..." if len(ref) > 200 else ref
            }
            for (old, comment, _), pred, ref in zip(test_data[:20], predictions[:20], references[:20])
        ],
        'method': 'ai_agent',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()

