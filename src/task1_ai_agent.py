"""
任务一：代码质量评估（AI Agent方法）
使用AI Agent架构完成代码质量评估任务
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
from ai_agent import CodeReviewAgent, TaskType


def evaluate_with_ai_agent(test_data: List[Tuple[str, int]], api_key: str = None, model_name: str = "glm-4"):
    """使用AI Agent方法评估"""
    print(f"使用AI Agent方法进行评估（模型: {model_name}）...")
    
    agent = CodeReviewAgent(api_key=api_key, model_name=model_name)
    
    all_predictions = []
    all_labels = []
    
    for code_diff, label in tqdm(test_data, desc="评估中"):
        # 准备输入数据
        input_data = {
            "code_diff": code_diff,
            "code": code_diff
        }
        
        # 运行Agent任务
        result = agent.run_task(TaskType.QUALITY_ASSESSMENT, input_data)
        
        # 解析结果
        prediction = parse_agent_result(result)
        
        all_predictions.append(prediction)
        all_labels.append(label)
    
    # 计算指标
    metrics = calculate_classification_metrics(all_labels, all_predictions)
    
    print("\n" + "="*50)
    print("任务一：代码质量评估（AI Agent）评估结果")
    print("="*50)
    print_metrics(metrics)
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_labels


def parse_agent_result(result: str) -> int:
    """解析Agent结果，提取标签"""
    if isinstance(result, dict):
        result_str = str(result.get("result", ""))
    else:
        result_str = str(result)
    
    result_lower = result_str.lower()
    
    # 判断是否需要评审
    if any(keyword in result_lower for keyword in ["需要评审", "需要", "是", "1", "yes", "true"]):
        return 1
    elif any(keyword in result_lower for keyword in ["不需要评审", "不需要", "否", "0", "no", "false"]):
        return 0
    else:
        # 默认返回需要评审（保守策略）
        return 1


def main():
    parser = argparse.ArgumentParser(description='任务一：代码质量评估（AI Agent）')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task1_agent', help='输出目录')
    parser.add_argument('--model_name', type=str, default='glm-4', help='LLM 模型名称')
    parser.add_argument('--api_key', type=str, default=None, help='智谱AI API密钥')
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
    metrics, predictions, labels = evaluate_with_ai_agent(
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
                'prediction': pred,
                'label': label
            }
            for (code_diff, _), pred, label in zip(test_data[:20], predictions[:20], labels[:20])
        ],
        'method': 'ai_agent',
        'model': args.model_name
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到 {args.output_dir}/results.json")


if __name__ == '__main__':
    main()

