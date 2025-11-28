"""
工具函数
"""
import json
import os
from typing import List, Dict, Any
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def load_jsonl(file_path: str) -> List[Dict]:
    """加载 JSONL 格式的数据"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], file_path: str):
    """保存数据为 JSONL 格式"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def calculate_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """计算分类任务的评估指标"""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def print_metrics(metrics: Dict[str, float], task_name: str = ""):
    """打印评估指标"""
    print(f"\n{'='*50}")
    print(f"{task_name} 评估结果")
    print(f"{'='*50}")
    for key, value in metrics.items():
        print(f"{key.capitalize()}: {value:.4f}")
    print(f"{'='*50}\n")


