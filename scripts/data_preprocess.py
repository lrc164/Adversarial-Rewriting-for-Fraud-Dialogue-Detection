# -*- coding: utf-8 -*-
"""
数据预处理脚本：
1.  加载原始欺诈对话数据集（课堂数据集 + CTFD 公开数据集）
2.  执行数据清洗（去重、去无效字符、缺失值处理）
3.  中文分词、去停用词
4.  按 7:1:2 划分训练集/验证集/测试集
5.  保存预处理后的标准化数据集至 data/processed/
"""
import pandas as pd
import numpy as np
import jieba
import re
import os  # 新增：用于创建输出文件夹
from sklearn.model_selection import train_test_split
from typing import Tuple

# 配置项
CLASS_DATA_PATH = "../data/raw/class_fraud_dialogue.csv"
CTFD_DATA_PATH = "../data/raw/ctfd_fraud_dialogue.csv"
STOPWORDS_PATH = "../data/stopwords.txt"
PROCESSED_OUTPUT_PATH = "../data/processed/"
RANDOM_SEED = 42  # 固定随机种子，保证结果可复现
TEST_SIZE = 0.2  # 测试集占比
VAL_SIZE = 0.125  # 验证集占比（从训练集中划分，最终整体 7:1:2）


def load_stopwords(stopwords_path: str) -> set:
    """加载中文停用词表"""
    with open(stopwords_path, "r", encoding="utf-8") as f:
        stopwords = set([line.strip() for line in f.readlines()])
    return stopwords


def clean_text(text: str) -> str:
    """
    文本清洗：
    1.  去除特殊字符、乱码、多余空格
    2.  统一大小写（中文无大小写，仅处理英文标点）
    3.  去除过长空白字符
    """
    if pd.isna(text):
        return ""
    # 去除特殊字符（保留中文、英文、数字、常见标点）
    pattern = r"[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：“”‘’（）《》【】]"
    clean_text = re.sub(pattern, "", text)
    # 去除多余空格和换行符
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    return clean_text


def chinese_tokenize(text: str, stopwords: set) -> str:
    """
    中文分词 + 去停用词
    返回分词后的拼接字符串（便于后续 TF-IDF/Word2Vec 处理）
    """
    if not text:
        return ""
    # 结巴分词
    tokens = jieba.lcut(text)
    # 去停用词 + 过滤长度为 1 的无意义词汇
    filtered_tokens = [token for token in tokens if token not in stopwords and len(token) > 1]
    return " ".join(filtered_tokens)


def load_and_merge_datasets(class_path: str, ctfd_path: str) -> pd.DataFrame:
    """加载并合并两个原始数据集"""
    # 加载数据集（假设列名统一为：dialogue_id, content, label（0=正常，1=欺诈）, scene, rounds）
    df_class = pd.read_csv(class_path, encoding="utf-8")
    df_ctfd = pd.read_csv(ctfd_path, encoding="utf-8")

    # 统一列名（兼容不同数据集的列名差异）
    required_columns = ["dialogue_id", "content", "label"]
    for df in [df_class, df_ctfd]:
        assert all(col in df.columns for col in required_columns), f"数据集缺少必要列：{required_columns}"

    # 合并数据集
    df_merged = pd.concat([df_class, df_ctfd], ignore_index=True, axis=0)

    # 去重（基于对话内容）
    df_merged = df_merged.drop_duplicates(subset=["content"], keep="first")

    return df_merged


def split_train_val_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按 7:1:2 划分训练集、验证集、测试集"""
    # 先划分训练集+验证集 和 测试集（8:2）
    df_train_val, df_test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"]  # 分层抽样，保证各类别占比一致
    )

    # 从训练集+验证集中划分训练集 和 验证集（7:1，对应整体 7:1:2）
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=df_train_val["label"]
    )

    print(f"数据集划分完成：")
    print(f"训练集：{len(df_train)} 条（正例：{df_train['label'].sum()}，负例：{len(df_train) - df_train['label'].sum()}）")
    print(f"验证集：{len(df_val)} 条（正例：{df_val['label'].sum()}，负例：{len(df_val) - df_val['label'].sum()}）")
    print(f"测试集：{len(df_test)} 条（正例：{df_test['label'].sum()}，负例：{len(df_test) - df_test['label'].sum()}）")

    return df_train, df_val, df_test


def main():
    """主执行函数"""
    # 新增：创建输出文件夹（若不存在），避免保存文件时报错
    if not os.path.exists(PROCESSED_OUTPUT_PATH):
        os.makedirs(PROCESSED_OUTPUT_PATH)

    # 1.  加载停用词
    print("正在加载停用词表...")
    stopwords = load_stopwords(STOPWORDS_PATH)

    # 2.  加载并合并原始数据集
    print("正在加载并合并原始数据集...")
    df_merged = load_and_merge_datasets(CLASS_DATA_PATH, CTFD_DATA_PATH)

    # 3.  数据清洗
    print("正在执行数据清洗...")
    df_merged["clean_content"] = df_merged["content"].apply(clean_text)

    # 4.  中文分词 + 去停用词
    print("正在执行中文分词...")
    df_merged["tokenized_content"] = df_merged["clean_content"].apply(lambda x: chinese_tokenize(x, stopwords))

    # 5.  过滤空内容样本
    df_merged = df_merged[df_merged["tokenized_content"] != ""].reset_index(drop=True)
    print(f"过滤空内容后，剩余样本：{len(df_merged)} 条")

    # 新增：标签映射为数值型（避免分层抽样时因标签为字符串报错）
    # 若你的标签已是 0/1，可注释此段；若为分类字符串，可自定义映射规则
    df_merged["label"] = df_merged["label"].map(
        lambda x: 1 if "诈骗" in str(x) else 0  # 适配你之前的标签格式（"诈骗咨询"→1，"正常咨询"→0）
    )

    # 6.  划分训练集/验证集/测试集
    df_train, df_val, df_test = split_train_val_test(df_merged)

    # 7.  保存预处理后的数据集
    print("正在保存预处理后的数据集...")
    df_train.to_csv(f"{PROCESSED_OUTPUT_PATH}train.csv", index=False, encoding="utf-8")
    df_val.to_csv(f"{PROCESSED_OUTPUT_PATH}val.csv", index=False, encoding="utf-8")
    df_test.to_csv(f"{PROCESSED_OUTPUT_PATH}test.csv", index=False, encoding="utf-8")

    print("数据预处理全部完成！结果已保存至 ../data/processed/")


if __name__ == "__main__":
    main()  # 已删除无效字符 ·，语法干净合规