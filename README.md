# Adversarial-Rewriting-for-Fraud-Dialogue-Detection
对抗性数据改写在欺诈对话检测中的应用研究——课程大作业

## 项目简介
本项目围绕「对抗性数据改写在欺诈对话检测中的应用」主题，复现了 TextFooler、BERT-Attack、Prompt-based 三种主流 NLP 对抗样本生成方法，在欺诈对话数据集上实现了语义保持的文本改写，验证了现有大模型与传统分类器的对抗脆弱性，并通过消融实验分析了不同改写策略的效果差异。

## 项目结构
├── data/ # 数据集目录（含原始 / 预处理 / 对抗改写数据）
├── scripts/ # 核心运行脚本（数据预处理 / 对抗生成 / 模型训练 / 评估）
├── models/ # 模型权重目录（训练好的 LR/CNN/BERT/FinBERT）
├── requirements.txt # 环境依赖清单
└── README.md # 项目说明文档