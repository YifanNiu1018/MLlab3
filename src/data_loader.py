"""
数据加载器
"""
import json
import os
from typing import List, Dict, Tuple
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import load_jsonl


class CodeReviewDataset:
    """代码评审数据集加载器"""
    
    def __init__(self, data_dir: str, split: str = 'train', task: str = None):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录路径
            split: 数据集分割 ('train', 'valid', 'test')
            task: 任务类型 ('task1', 'task3', 'task4')，用于确定从哪个子目录加载
        """
        self.data_dir = data_dir
        self.split = split
        self.task = task
        self.data = []
        self._load_data()
    
    def _load_data(self):
        """加载数据"""
        # 根据任务类型确定子目录和文件前缀
        task_dirs = {
            'task1': 'Diff_Quality_Estimation',
            'task3': 'Comment_Generation',
            'task4': 'Code_Refinement'
        }
        
        file_prefixes = {
            'task1': 'cls',
            'task3': 'msg',
            'task4': 'ref'
        }
        
        # 如果指定了任务，尝试从对应的子目录加载
        if self.task and self.task in task_dirs:
            task_dir = os.path.join(self.data_dir, task_dirs[self.task])
            prefix = file_prefixes[self.task]
            
            if os.path.isdir(task_dir):
                # 任务一：train 数据可能分多个 chunk
                if self.task == 'task1' and self.split == 'train':
                    # 查找所有 train chunk 文件
                    chunk_files = []
                    for file in os.listdir(task_dir):
                        if file.startswith(f'{prefix}-train-chunk-') and file.endswith('.jsonl'):
                            chunk_files.append(os.path.join(task_dir, file))
                    if chunk_files:
                        chunk_files.sort()  # 按文件名排序
                        print(f"找到 {len(chunk_files)} 个训练数据 chunk 文件")
                        for chunk_file in chunk_files:
                            chunk_data = load_jsonl(chunk_file)
                            self.data.extend(chunk_data)
                            print(f"  加载 {len(chunk_data)} 条数据从 {chunk_file}")
                        print(f"总共加载 {len(self.data)} 条训练数据")
                        return
                
                # 其他情况：直接查找对应的文件
                split_map = {'train': 'train', 'valid': 'valid', 'val': 'valid', 'test': 'test'}
                split_name = split_map.get(self.split, self.split)
                filename = f"{prefix}-{split_name}.jsonl"
                file_path = os.path.join(task_dir, filename)
                
                if os.path.exists(file_path):
                    self.data = load_jsonl(file_path)
                    print(f"成功加载 {len(self.data)} 条数据从 {file_path}")
                    return
        
        # 尝试不同的可能文件名（直接在当前目录）
        possible_files = [
            f"{self.split}.jsonl",
            f"{self.split}.json",
            f"codereview_{self.split}.jsonl",
        ]
        
        for filename in possible_files:
            file_path = os.path.join(self.data_dir, filename)
            if os.path.exists(file_path):
                if filename.endswith('.jsonl'):
                    self.data = load_jsonl(file_path)
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        self.data = json.load(f)
                print(f"成功加载 {len(self.data)} 条数据从 {file_path}")
                return
        
        # 如果没有找到文件，尝试加载目录下的所有 jsonl 文件（但排除 example.jsonl）
        if os.path.isdir(self.data_dir):
            jsonl_files = [f for f in os.listdir(self.data_dir) 
                          if f.endswith('.jsonl') and f != 'example.jsonl']
            if jsonl_files:
                # 按文件名排序，优先选择包含 split 名称的文件
                jsonl_files.sort()
                for file in jsonl_files:
                    if self.split in file.lower():
                        file_path = os.path.join(self.data_dir, file)
                        self.data = load_jsonl(file_path)
                        print(f"成功加载 {len(self.data)} 条数据从 {file_path}")
                        return
                # 如果没找到包含 split 的文件，使用第一个
                file_path = os.path.join(self.data_dir, jsonl_files[0])
                self.data = load_jsonl(file_path)
                print(f"成功加载 {len(self.data)} 条数据从 {file_path}")
                return
        
        print(f"警告: 在 {self.data_dir} 中未找到 {self.split} 数据文件")
        print(f"提示: 请确保数据文件命名为 {self.split}.jsonl 或包含 '{self.split}' 的文件名")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def get_task1_data(self) -> List[Tuple[str, int]]:
        """
        获取任务一（代码质量评估）的数据
        返回: [(code_diff, label), ...]
        label: 0 表示不需要评审，1 表示需要评审
        """
        task_data = []
        for item in self.data:
            # 根据数据格式提取 code diff（支持多种字段名）
            code_diff = (item.get('hunk', '') or item.get('old_hunk', '') or 
                        item.get('patch', ''))
            
            # 判断是否需要评审（支持多种字段名）
            # Diff_Quality_Estimation 使用 'y' 字段（1表示需要评审，0表示不需要）
            # 其他数据集：如果有 comment 或 msg，则 label=1
            if 'y' in item:
                label = int(item.get('y', 0))
            else:
                comment = item.get('comment', '') or item.get('msg', '')
                label = 1 if comment and comment.strip() else 0
            
            if code_diff:  # 只保留有代码 diff 的样本
                task_data.append((code_diff, label))
        return task_data
    
    def get_task3_data(self) -> List[Tuple[str, str]]:
        """
        获取任务三（评审意见生成）的数据
        返回: [(code_diff, comment), ...]
        """
        task_data = []
        for item in self.data:
            # 根据数据格式提取 code diff（支持多种字段名）
            code_diff = (item.get('hunk', '') or item.get('old_hunk', '') or 
                        item.get('patch', ''))
            
            # 提取评审意见（支持多种字段名）
            comment = item.get('comment', '') or item.get('msg', '')
            
            if code_diff and comment and comment.strip():
                task_data.append((code_diff, comment))
        return task_data
    
    def get_task2_data(self) -> List[Tuple[str, List[int]]]:
        """
        获取任务二（问题代码行定位）的数据
        返回: [(code_diff, problematic_lines), ...]
        problematic_lines: 问题行的索引列表
        """
        task_data = []
        for item in self.data:
            # 根据数据格式提取 code diff（支持多种字段名）
            code_diff = (item.get('hunk', '') or item.get('old_hunk', '') or 
                        item.get('patch', ''))
            
            # 提取评审意见（用于推断问题行）
            comment = item.get('comment', '') or item.get('msg', '')
            
            if code_diff:
                # 从代码diff中提取问题行（简化实现）
                # 实际应该根据diff格式和comment来定位
                problematic_lines = self._extract_problematic_lines(code_diff, comment)
                task_data.append((code_diff, problematic_lines))
        return task_data
    
    def _extract_problematic_lines(self, code_diff: str, comment: str = "") -> List[int]:
        """从代码diff中提取问题行索引"""
        import re
        problematic_lines = []
        lines = code_diff.split('\n')
        
        # 查找包含 "-" 的行（被删除或修改的行）
        for i, line in enumerate(lines):
            if line.startswith('-') and not line.startswith('---'):
                problematic_lines.append(i)
        
        # 如果评论中提到行号，提取行号
        if comment:
            line_numbers = re.findall(r'line\s+(\d+)', comment, re.IGNORECASE)
            for ln_str in line_numbers:
                try:
                    ln = int(ln_str) - 1  # 转换为0-based索引
                    if 0 <= ln < len(lines):
                        problematic_lines.append(ln)
                except:
                    pass
        
        # 去重并排序
        problematic_lines = sorted(list(set(problematic_lines)))
        return problematic_lines
    
    def get_task4_data(self) -> List[Tuple[str, str, str]]:
        """
        获取任务四（修复代码生成）的数据
        返回: [(old_code, comment, new_code), ...]
        """
        task_data = []
        for item in self.data:
            # 提取旧代码（支持多种字段名）
            old_code = item.get('old', '') or item.get('old_hunk', '')
            
            # 提取评审意见（支持多种字段名）
            comment = item.get('comment', '') or item.get('msg', '')
            
            # 提取新代码（支持多种字段名）
            new_code = item.get('new', '') or item.get('hunk', '')
            
            if old_code and comment and new_code:
                task_data.append((old_code, comment, new_code))
        return task_data

