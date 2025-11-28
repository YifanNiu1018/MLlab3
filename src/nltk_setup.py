"""
设置 NLTK 数据路径
确保 NLTK 数据从项目目录加载
"""
import os
import nltk

def setup_nltk_data():
    """设置 NLTK 数据路径为项目目录"""
    # 获取项目根目录（lab3 目录）
    current_file = os.path.abspath(__file__)
    src_dir = os.path.dirname(current_file)
    project_dir = os.path.dirname(src_dir)  # 上一级目录就是项目根目录
    
    nltk_data_dir = os.path.join(project_dir, 'nltk_data')
    
    # 将项目目录的 nltk_data 添加到 NLTK 数据路径的最前面
    # 这样 NLTK 会优先从项目目录加载数据
    if nltk_data_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_data_dir)
    
    return nltk_data_dir

# 自动设置（导入此模块时自动执行）
_nltk_data_dir = setup_nltk_data()


