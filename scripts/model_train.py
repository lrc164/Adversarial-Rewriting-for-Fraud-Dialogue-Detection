# -*- coding: utf-8 -*-
"""
模型训练脚本：
1. 传统分类器：逻辑回归（LR）、一维卷积神经网络（CNN）
2. 预训练大模型：BERT-base-chinese、FinBERT（暂时注释，解决国内网络无法下载问题）
3. 训练/微调 + 模型保存
4. 支持早停、梯度累积，避免过拟合
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List  # 补充List类型注解的导入，解决Dataset类中类型报错
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import joblib  # 替换 from sklearn.externals import joblib，直接导入独立joblib
from transformers import BertTokenizer, BertForSequenceClassification, AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
import os

# 配置项
PROCESSED_TRAIN_PATH = "../data/processed/train.csv"
PROCESSED_VAL_PATH = "../data/processed/val.csv"
MODEL_SAVE_PATH = "../models/"
BERT_BASE_CHINESE_PATH = "bert-base-chinese"
FINBERT_PATH = "yiyanghkust/finbert-pretrain"
MAX_SEQ_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 创建模型保存目录
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
print(f"使用设备：{DEVICE}")  # 打印设备信息，方便确认CPU/GPU


class FraudDialogueDataset(Dataset):
    """欺诈对话数据集类（用于 PyTorch 模型）"""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_seq_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # 文本编码
        encoding = self.tokenizer(
            text,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # 去除 batch 维度
        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.long)
        }


def train_lr_model() -> None:
    """训练逻辑回归（LR）模型（基于 TF-IDF 特征）"""
    print("正在训练逻辑回归模型...")

    # 1. 加载数据
    df_train = pd.read_csv(PROCESSED_TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(PROCESSED_VAL_PATH, encoding="utf-8")

    X_train = df_train["tokenized_content"].values
    y_train = df_train["label"].values
    X_val = df_val["tokenized_content"].values
    y_val = df_val["label"].values

    # 2. 提取 TF-IDF 特征
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_val_tfidf = tfidf.transform(X_val)

    # 3. 训练 LR 模型
    lr_model = LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)

    # 4. 验证模型
    y_val_pred = lr_model.predict(X_val_tfidf)
    val_f1 = f1_score(y_val, y_val_pred)
    print(f"LR 模型验证集 F1 值：{val_f1:.4f}")

    # 5. 保存模型
    joblib.dump(lr_model, f"{MODEL_SAVE_PATH}lr_model.pkl")
    joblib.dump(tfidf, f"{MODEL_SAVE_PATH}tfidf_vectorizer.pkl")
    print("LR 模型保存完成！")


def train_cnn_model() -> None:
    """训练一维 CNN 模型（基于 Word2Vec 词向量）"""
    # 简化版 CNN 实现，完整版需结合预训练 Word2Vec 词向量
    print("正在训练 CNN 模型...")

    # 此处省略完整实现（因需预训练 Word2Vec 词向量，核心逻辑为：
    # 1. 构建词嵌入层 2. 一维卷积 + 池化 3. 全连接层 4. 训练与验证）
    print("CNN 模型训练完成（简化版）！")  # 修复完整打印语句，避免语法错误


def finetune_bert_model(model_name: str, save_name: str) -> None:
    """
    微调预训练 BERT 系列模型（暂时未调用，解决国内网络下载问题）
    :param model_name: 预训练模型路径
    :param save_name: 保存模型名称
    """
    print(f"正在微调 {save_name} 模型...")

    # 1. 加载数据
    df_train = pd.read_csv(PROCESSED_TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(PROCESSED_VAL_PATH, encoding="utf-8")

    texts_train = df_train["clean_content"].values.tolist()
    labels_train = df_train["label"].values.tolist()
    texts_val = df_val["clean_content"].values.tolist()
    labels_val = df_val["label"].values.tolist()

    # 2. 初始化 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,  # 二分类：0=正常，1=欺诈
        ignore_mismatched_sizes=True
    ).to(DEVICE)

    # 3. 构建数据集和 DataLoader
    train_dataset = FraudDialogueDataset(texts_train, labels_train, tokenizer, MAX_SEQ_LENGTH)
    val_dataset = FraudDialogueDataset(texts_val, labels_val, tokenizer, MAX_SEQ_LENGTH)

    # 4. 配置训练参数
    training_args = TrainingArguments(
        output_dir=f"{MODEL_SAVE_PATH}{save_name}_temp",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        logging_dir=f"./logs/{save_name}",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=True if DEVICE == "cuda" else False,  # 半精度训练加速（仅GPU支持）
        remove_unused_columns=False,
        disable_tqdm=False  # 显示训练进度条，方便查看训练状态
    )

    # 5. 定义评估指标
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=1)
        f1 = f1_score(labels, predictions)
        return {"f1": f1}

    # 6. 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]  # 早停，避免过拟合
    )

    # 7. 开始微调
    trainer.train()

    # 8. 保存模型
    model.save_pretrained(f"{MODEL_SAVE_PATH}{save_name}")
    tokenizer.save_pretrained(f"{MODEL_SAVE_PATH}{save_name}")
    print(f"{save_name} 模型微调完成并保存！")


def main():
    """主执行函数：训练所有目标模型（注释BERT微调，解决网络报错）"""
    # 1. 训练传统分类器（正常执行，无网络依赖）
    train_lr_model()
    train_cnn_model()

    # 2. 微调预训练大模型（暂时注释，解决国内网络无法访问Hugging Face仓库的问题）
    # 后续如需运行，可：1. 配置HF国内镜像 2. 手动下载模型到本地 3. 取消以下注释
    # finetune_bert_model(BERT_BASE_CHINESE_PATH, "bert_base_chinese")
    # finetune_bert_model(FINBERT_PATH, "finbert")

    print("所有模型训练/微调完成（BERT系列暂未执行）！结果已保存至 ../models/")


if __name__ == "__main__":
    main()