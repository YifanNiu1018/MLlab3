"""
任务四：修复代码生成
根据问题定位结果与评审意见，自动修复有问题的代码
"""
import os
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForSeq2SeqLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer,
    DataCollatorForSeq2Seq
)
import numpy as np
from tqdm import tqdm
import json
import re

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CodeReviewDataset
from utils import save_jsonl


class CodeFixDataset(Dataset):
    """代码修复数据集"""
    
    def __init__(self, data: list, tokenizer, max_source_length=512, max_target_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        old_code, comment, new_code = self.data[idx]
        
        # 将 old_code 和 comment 组合作为输入
        source_text = f"Comment: {comment}\nCode:\n{old_code}"
        
        # 编码输入
        source_encoding = self.tokenizer(
            source_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_source_length,
            return_tensors='pt'
        )
        
        # 编码目标（new_code）
        target_encoding = self.tokenizer(
            new_code,
            truncation=True,
            padding='max_length',
            max_length=self.max_target_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': source_encoding['input_ids'].flatten(),
            'attention_mask': source_encoding['attention_mask'].flatten(),
            'labels': target_encoding['input_ids'].flatten()
        }


def load_model_and_tokenizer(model_name='microsoft/codereviewer'):
    """加载 CodeReviewer 模型和分词器"""
    print(f"正在加载模型: {model_name}")
    
    try:
        # 尝试加载预训练模型（用于序列到序列生成）
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("尝试使用 CodeT5 模型...")
        # 如果 CodeReviewer 不可用，使用 CodeT5
        model_name = 'Salesforce/codet5-base'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    return model, tokenizer


def train_model(model, tokenizer, train_data, val_data, output_dir):
    """训练模型"""
    print("准备训练数据...")
    train_dataset = CodeFixDataset(train_data, tokenizer)
    val_dataset = CodeFixDataset(val_data, tokenizer)
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        predict_with_generate=True,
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


def exact_match(references, predictions):
    """计算 Exact Match 分数"""
    exact_matches = 0
    for ref, pred in zip(references, predictions):
        # 标准化：去除空白字符和特殊字符
        ref_normalized = re.sub(r'\s+', ' ', ref.strip())
        pred_normalized = re.sub(r'\s+', ' ', pred.strip())
        if ref_normalized == pred_normalized:
            exact_matches += 1
    return exact_matches / len(references) if references else 0.0


def code_bleu(references, predictions):
    """计算 CodeBLEU 分数（简化版）"""
    # 这里使用简化的 CodeBLEU 计算
    # 完整的 CodeBLEU 需要 AST 匹配等，这里使用基于 token 的匹配
    
    def tokenize_code(code):
        # 简单的代码 tokenization
        tokens = re.findall(r'\w+|[^\w\s]', code)
        return tokens
    
    bleu_scores = []
    
    for ref, pred in zip(references, predictions):
        ref_tokens = tokenize_code(ref)
        pred_tokens = tokenize_code(pred)
        
        if len(ref_tokens) == 0:
            bleu_scores.append(1.0 if len(pred_tokens) == 0 else 0.0)
            continue
        
        # 计算 n-gram 匹配
        matches = 0
        for i in range(len(pred_tokens)):
            if i < len(ref_tokens) and pred_tokens[i] == ref_tokens[i]:
                matches += 1
        
        bleu = matches / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
        bleu_scores.append(bleu)
    
    return np.mean(bleu_scores)


def evaluate_model(model, tokenizer, test_data, device):
    """评估模型"""
    print("评估模型...")
    model.eval()
    
    all_predictions = []
    all_references = []
    
    # 批量生成
    batch_size = 4
    for i in tqdm(range(0, len(test_data), batch_size), desc="生成修复代码"):
        batch = test_data[i:i+batch_size]
        
        # 构建输入
        sources = []
        references = []
        for old_code, comment, new_code in batch:
            source_text = f"Comment: {comment}\nCode:\n{old_code}"
            sources.append(source_text)
            references.append(new_code)
        
        # 编码输入
        inputs = tokenizer(
            sources,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors='pt'
        ).to(device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=512,
                num_beams=4,
                early_stopping=True
            )
        
        # 解码
        predictions = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        all_predictions.extend(predictions)
        all_references.extend(references)
    
    # 计算指标
    print("计算评估指标...")
    
    # Exact Match
    em = exact_match(all_references, all_predictions)
    
    # CodeBLEU
    codebleu = code_bleu(all_references, all_predictions)
    
    metrics = {
        'Exact Match': em,
        'CodeBLEU': codebleu
    }
    
    print("\n" + "="*50)
    print("任务四：修复代码生成 评估结果")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    
    return metrics, all_predictions, all_references


def main():
    parser = argparse.ArgumentParser(description='任务四：修复代码生成')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='results/task4', help='输出目录')
    parser.add_argument('--model_name', type=str, default='microsoft/codereviewer', help='模型名称')
    parser.add_argument('--do_train', action='store_true', help='是否训练')
    parser.add_argument('--do_eval', action='store_true', help='是否评估')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("加载数据...")
    train_dataset = CodeReviewDataset(args.data_dir, split='train', task='task4')
    val_dataset = CodeReviewDataset(args.data_dir, split='valid', task='task4')
    test_dataset = CodeReviewDataset(args.data_dir, split='test', task='task4')
    
    train_data = train_dataset.get_task4_data()
    val_data = val_dataset.get_task4_data()
    test_data = test_dataset.get_task4_data()
    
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
        model = AutoModelForSeq2SeqLM.from_pretrained(args.output_dir)
        model.to(device)
    
    # 评估
    if args.do_eval or not args.do_train:
        if len(test_data) > 0:
            metrics, predictions, references = evaluate_model(model, tokenizer, test_data, device)
            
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
                'samples': []
            }
            
            # 保存前50个样本
            for i in range(min(50, len(predictions))):
                old_code, comment, _ = test_data[i]
                results['samples'].append({
                    'old_code': old_code,
                    'comment': comment,
                    'prediction': predictions[i],
                    'reference': references[i]
                })
            
            with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            print(f"结果已保存到 {args.output_dir}/results.json")
        else:
            print("测试集为空，无法进行评估")


if __name__ == '__main__':
    main()

