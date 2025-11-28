"""
任务二：问题代码行定位（AI Agent方法）
使用AI Agent架构完成问题代码行定位任务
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
from ai_agent import CodeReviewAgent, TaskType


def evaluate_with_ai_agent(test_data: List[Tuple[str, List[int]]], api_key: str = None, model_name: str = "glm-4"):
    """使用AI Agent方法评估"""
    print(f"使用AI Agent方法进行问题行定位（模型: {model_name}）...")
    
    agent = CodeReviewAgent(api_key=api_key, model_name=model_name)
    
    all_predictions = []
    all_references = []
    
    for code_diff, ref_lines in tqdm(test_data, desc="定位中"):
        # 准备输入数据
        input_data = {
            "code_diff": code_diff,
            "code": code_diff
        }
        
        # 运行Agent任务
        result = agent.run_task(TaskType.LINE_LOCALIZATION, input_data)
        
        # 解析结果，提取行号
        predicted_lines = parse_line_numbers(result, code_diff)
        
        all_predictions.append(predicted_lines)
        all_references.append(ref_lines)
    
    # 计算指标
    metrics = calculate_localization_metrics(all_references, all_predictions)
    
    print("\n" + "="*50)
    print("任务二：问题代码行定位（AI Agent）评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def parse_line_numbers(result: str, code: str) -> List[int]:
    """从Agent结果中解析行号"""
    if isinstance(result, dict):
        result_str = str(result.get("result", ""))
    else:
        result_str = str(result)
    
    # 尝试从文本中提取数字（行号）
    numbers = re.findall(r'\d+', result_str)
    line_numbers = [int(n) for n in numbers if int(n) > 0]
    
    # 如果结果中包含列表格式
    if "[" in result_str and "]" in result_str:
        try:
            list_str = result_str[result_str.find("["):result_str.rfind("]")+1]
            line_numbers = json.loads(list_str)
        except:
            pass
    
    # 限制行号范围（基于代码行数）
    code_lines = code.split('\n')
    max_line = len(code_lines)
    line_numbers = [ln for ln in line_numbers if 1 <= ln <= max_line]
    
    # 去重并排序
    line_numbers = sorted(list(set(line_numbers)))
    
    return line_numbers if line_numbers else []


def calculate_localization_metrics(references: List[List[int]], predictions: List[List[int]]) -> dict:
    """计算定位指标"""
    tp = 0  # True Positive
    fp = 0  # False Positive
    fn = 0  # False Negative
    
    for ref_lines, pred_lines in zip(references, predictions):
        ref_set = set(ref_lines)
        pred_set = set(pred_lines)
        
        tp += len(ref_set & pred_set)
        fp += len(pred_set - ref_set)
        fn += len(ref_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }


def main():
    parser = argparse.ArgumentParser(description='任务二：问题代码行定位（AI Agent）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task2_agent', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥')
    parser.add_argument('--max_eval_samples', type=int, default=None, help='最大评估样本数')
    
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task2')
    test_data = test_dataset.get_task2_data()
    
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
                'code_diff': code_diff[:200] + "..." if len(code_diff) > 200 else code_diff,
                'predicted_lines': pred,
                'reference_lines': ref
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

