"""
任务一：代码质量评估（评审必要性预测）
二分类任务：判定某 PR 是否需要人工评审
"""
import os
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer
import numpy as np
from tqdm import tqdm
import json

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from utils import calculate_classification_metrics, print_metrics, save_jsonl


class QualityAssessmentDataset(Dataset):
    """代码质量评估数据集"""
    
    def __init__(self, data: list, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        code_diff, label = self.data[idx]
        
        # 编码输入
        encoding = self.tokenizer(
            code_diff,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def load_model_and_tokenizer(model_name='microsoft/codereviewer'):
    """加载 CodeReviewer 模型和分词器"""
    print(f"正在加载模型: {model_name}")
    
    try:
        # 尝试加载预训练模型
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 对于分类任务，我们需要修改模型为序列分类
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            ignore_mismatched_sizes=True  # 如果模型结构不匹配，允许调整
        )
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("尝试使用基础 CodeBERT 模型...")
        # 如果 CodeReviewer 不可用，使用 CodeBERT
        model_name = 'microsoft/codebert-base'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2
        )
    
    return model, tokenizer


def train_model(model, tokenizer, train_data, val_data, output_dir):
    """训练模型"""
    print("准备训练数据...")
    train_dataset = QualityAssessmentDataset(train_data, tokenizer)
    val_dataset = QualityAssessmentDataset(val_data, tokenizer)
    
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
    )
    
    print("开始训练...")
    trainer.train()
    
    print("保存模型...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    return trainer


def evaluate_model(model, tokenizer, test_data, device, max_samples=None):
    """评估模型"""
    print("评估模型...")
    model.eval()
    
    # 如果指定了最大样本数，只评估部分数据
    if max_samples and len(test_data) > max_samples:
        print(f"只评估前 {max_samples} 条数据（总共 {len(test_data)} 条）")
        test_data = test_data[:max_samples]
    
    test_dataset = QualityAssessmentDataset(test_data, tokenizer)
    # 根据设备调整 batch_size
    batch_size = 32 if device.type == 'cuda' else 16
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    metrics = calculate_classification_metrics(all_labels, all_predictions)
    print_metrics(metrics, "任务一：代码质量评估")
    
    return metrics, all_predictions, all_labels


def main():
    parser = argparse.ArgumentParser(description='任务一：代码质量评估')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task1', help='输出目录')
    parser.add_argument('--model_name', type=str, default='microsoft/codereviewer', help='模型名称')
    parser.add_argument('--do_train', action='store_true', help='是否训练')
    parser.add_argument('--do_eval', action='store_true', help='是否评估')
    parser.add_argument('--max_eval_samples', type=int, default=None, 
                       help='最大评估样本数（用于快速测试，None 表示评估全部）')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("加载数据...")
    train_dataset = CodeReviewDataset(args.data_dir, split='train', task='task1')
    val_dataset = CodeReviewDataset(args.data_dir, split='valid', task='task1')
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task1')
    
    train_data = train_dataset.get_task1_data()
    val_data = val_dataset.get_task1_data()
    test_data = test_dataset.get_task1_data()
    
    print(f"训练集: {len(train_data)} 条")
    print(f"验证集: {len(val_data)} 条")
    print(f"测试集: {len(test_data)} 条")
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    model.to(device)
    
    # 训练
    if args.do_train and len(train_data) > 0:
        train_model(model, tokenizer, train_data, val_data, args.output_dir)
        # 重新加载最佳模型
        model = AutoModelForSequenceClassification.from_pretrained(args.output_dir)
        model.to(device)
    
    # 评估
    if args.do_eval or not args.do_train:
        if len(test_data) > 0:
            metrics, predictions, labels = evaluate_model(
                model, tokenizer, test_data, device, 
                max_samples=args.max_eval_samples
            )
            
            # 保存结果
            os.makedirs(args.output_dir, exist_ok=True)
            
            # 确保所有 numpy 类型都转换为 Python 原生类型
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
                'predictions': convert_to_python_type(predictions),
                'labels': convert_to_python_type(labels)
            }
            
            with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            print(f"结果已保存到 {args.output_dir}/results.json")
        else:
            print("测试集为空，无法进行评估")


if __name__ == '__main__':
    main()

