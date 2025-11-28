"""
任务二：问题代码行定位
在代码片段中识别需要修改的具体位置，输出可疑区域的索引
"""
import os
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
import numpy as np
from tqdm import tqdm
import json
import re

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from utils import calculate_classification_metrics, print_metrics


class LineLocalizationDataset(Dataset):
    """问题代码行定位数据集"""
    
    def __init__(self, data: list, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        code_diff, comment, problematic_lines = self.data[idx]
        
        # 将代码 diff 按行分割
        lines = code_diff.split('\n')
        
        # 编码输入
        encoding = self.tokenizer(
            lines,
            is_split_into_words=True,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 创建标签：1 表示问题行，0 表示正常行
        labels = [0] * len(lines)
        for line_idx in problematic_lines:
            if 0 <= line_idx < len(lines):
                labels[line_idx] = 1
        
        # 对齐标签长度
        word_ids = encoding.word_ids()
        aligned_labels = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)  # 忽略特殊 token
            elif word_idx != previous_word_idx:
                aligned_labels.append(labels[word_idx] if word_idx < len(labels) else 0)
            else:
                aligned_labels.append(-100)  # 同一单词的其他子词
            previous_word_idx = word_idx
        
        # 填充到 max_length
        while len(aligned_labels) < self.max_length:
            aligned_labels.append(-100)
        aligned_labels = aligned_labels[:self.max_length]
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(aligned_labels, dtype=torch.long)
        }


def extract_problematic_lines(code_diff, comment):
    """
    从代码 diff 和评论中提取问题行索引
    这是一个简化的实现，实际应该根据 diff 格式和评论内容来定位
    """
    problematic_lines = []
    lines = code_diff.split('\n')
    
    # 查找包含 "-" 的行（被删除或修改的行）
    for i, line in enumerate(lines):
        if line.startswith('-') and not line.startswith('---'):
            problematic_lines.append(i)
    
    # 如果评论中提到行号，提取行号
    line_numbers = re.findall(r'line\s+(\d+)', comment, re.IGNORECASE)
    for line_num in line_numbers:
        try:
            line_idx = int(line_num) - 1  # 转换为 0-based 索引
            if 0 <= line_idx < len(lines):
                problematic_lines.append(line_idx)
        except:
            pass
    
    return list(set(problematic_lines))  # 去重


def load_model_and_tokenizer(model_name='microsoft/codebert-base'):
    """加载模型和分词器"""
    print(f"正在加载模型: {model_name}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=2  # 0: 正常行, 1: 问题行
        )
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("尝试使用 CodeBERT...")
        model_name = 'microsoft/codebert-base'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=2
        )
    
    return model, tokenizer


def train_model(model, tokenizer, train_data, val_data, output_dir):
    """训练模型"""
    print("准备训练数据...")
    train_dataset = LineLocalizationDataset(train_data, tokenizer)
    val_dataset = LineLocalizationDataset(val_data, tokenizer)
    
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    print("开始训练...")
    trainer.train()
    
    print("保存模型...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    return trainer


def evaluate_model(model, tokenizer, test_data, device):
    """评估模型"""
    print("评估模型...")
    model.eval()
    
    test_dataset = LineLocalizationDataset(test_data, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    all_predictions = []
    all_labels = []
    all_line_indices = []  # 保存预测的问题行索引
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
            
            # 处理每个样本
            for i in range(predictions.shape[0]):
                pred_seq = predictions[i].cpu().numpy()
                label_seq = labels[i].cpu().numpy()
                
                # 提取问题行索引
                pred_lines = []
                label_lines = []
                
                # 根据 word_ids 还原行索引（简化处理）
                for j, (pred, label) in enumerate(zip(pred_seq, label_seq)):
                    if label != -100:  # 不是特殊 token
                        if pred == 1:
                            pred_lines.append(j)
                        if label == 1:
                            label_lines.append(j)
                
                all_predictions.append(pred_lines)
                all_labels.append(label_lines)
                all_line_indices.append({
                    'predicted': pred_lines,
                    'ground_truth': label_lines
                })
    
    # 计算指标（基于行级别的匹配）
    def calculate_line_metrics(pred_lines_list, label_lines_list):
        """计算行级别的指标"""
        tp = fp = fn = 0
        
        for pred_lines, label_lines in zip(pred_lines_list, label_lines_list):
            pred_set = set(pred_lines)
            label_set = set(label_lines)
            
            tp += len(pred_set & label_set)  # 交集
            fp += len(pred_set - label_set)  # 预测但不在标签中
            fn += len(label_set - pred_set)  # 标签中但未预测
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }
    
    metrics = calculate_line_metrics(all_predictions, all_labels)
    
    print("\n" + "="*50)
    print("任务二：问题代码行定位 评估结果")
    print("="*50)
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_labels, all_line_indices


def main():
    parser = argparse.ArgumentParser(description='任务二：问题代码行定位')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task2', help='输出目录')
    parser.add_argument('--model_name', type=str, default='microsoft/codebert-base', help='模型名称')
    parser.add_argument('--do_train', action='store_true', help='是否训练')
    parser.add_argument('--do_eval', action='store_true', help='是否评估')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("加载数据...")
    # 任务二可以使用任务三的数据（有评论的代码）
    train_dataset = CodeReviewDataset(args.data_dir, split='train', task='task3')
    val_dataset = CodeReviewDataset(args.data_dir, split='valid', task='task3')
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task3')
    
    # 准备任务二的数据：需要代码 diff 和问题行索引
    def prepare_task2_data(dataset):
        task_data = []
        for item in dataset.data:
            code_diff = item.get('hunk', '') or item.get('old_hunk', '')
            comment = item.get('comment', '')
            if code_diff and comment:
                problematic_lines = extract_problematic_lines(code_diff, comment)
                if problematic_lines:  # 只保留有问题行的样本
                    task_data.append((code_diff, comment, problematic_lines))
        return task_data
    
    train_data = prepare_task2_data(train_dataset)
    val_data = prepare_task2_data(val_dataset)
    test_data = prepare_task2_data(test_dataset)
    
    print(f"训练集: {len(train_data)} 条")
    print(f"验证集: {len(val_data)} 条")
    print(f"测试集: {len(test_data)} 条")
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    model.to(device)
    
    # 训练
    if args.do_train and len(train_data) > 0:
        train_model(model, tokenizer, train_data, val_data, args.output_dir)
        model = AutoModelForTokenClassification.from_pretrained(args.output_dir)
        model.to(device)
    
    # 评估
    if args.do_eval or not args.do_train:
        if len(test_data) > 0:
            metrics, predictions, labels, line_indices = evaluate_model(
                model, tokenizer, test_data, device
            )
            
            # 保存结果
            os.makedirs(args.output_dir, exist_ok=True)
            
            def convert_to_python_type(obj):
                """将 numpy 类型转换为 Python 原生类型"""
                if isinstance(obj, np.integer):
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
                'samples': line_indices[:50]  # 保存前50个样本
            }
            
            with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            print(f"结果已保存到 {args.output_dir}/results.json")
        else:
            print("测试集为空，无法进行评估")


if __name__ == '__main__':
    main()


