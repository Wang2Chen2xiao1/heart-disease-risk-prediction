# 心脏病患病风险预测（UCI Heart Disease 数据集）

**课程作业：机器学习数据分析项目**

- 姓名：王晨骁
- 学号：20236508
- 班级：人工智能2402班
- 学院：计算机科学与工程学院

## 项目简介

基于 UCI 心脏病数据集（Cleveland 子集），对患者是否存在心脏病进行二分类预测。项目按
**数据层面 → 方法层面 → 分析层面** 的流程完成：数据清洗与探索性分析、多模型训练与超参搜索、
交叉验证与测试集评估、模型对比与特征重要性分析。

## 目录结构

```
heart-disease-risk-prediction/
├── data/
│   └── processed.cleveland.data      # UCI 原始数据集（303 行，14 列）
├── scripts/
│   ├── utils.py                     # 数据加载、清洗、常量定义
│   ├── 01_eda.py                    # 探索性数据分析与图表
│   └── 02_models.py                 # 预处理、模型训练、评估与可视化
├── results/
│   ├── eda_summary.csv              # 各特征统计描述与目标相关性
│   ├── eda_findings.txt              # EDA 关键结论
│   ├── model_metrics.csv            # 六个模型完整评估指标
│   └── model_findings.txt           # 最优模型结论
├── figures/                         # EDA 与建模图表（PNG）
├── notebooks/
│   └── pipeline_demo.ipynb          # 流程演示 Notebook
├── REPORT.md                        # 完整设计与分析报告
├── requirements.txt
└── README.md
```

## 复现步骤

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行 EDA
python scripts/01_eda.py

# 3. 训练与评估模型
python scripts/02_models.py
```

运行后指标写入 `results/model_metrics.csv`，图表输出到 `figures/`。

## 主要结果（测试集 60 例，随机种子 42）

| 模型 | 测试准确率 | 精确率 | 召回率 | F1 | AUC |
|---|---|---|---|---|---|
| 逻辑回归 | 0.8167 | 0.8696 | 0.7143 | 0.7843 | 0.9408 |
| K 近邻 | **0.8667** | 0.8571 | **0.8571** | **0.8571** | 0.9314 |
| 决策树 | 0.8000 | 0.8333 | 0.7143 | 0.7692 | 0.8025 |
| 随机森林 | 0.8333 | 0.8750 | 0.7500 | 0.8077 | 0.9464 |
| 支持向量机 | 0.8500 | **0.8800** | 0.7857 | 0.8302 | **0.9520** |
| 梯度提升 | 0.7500 | 0.7600 | 0.6786 | 0.7170 | 0.8895 |

> 数据量较小（清洗后 297 例，测试集仅 60 例，指标存在抽样波动；详细分析与局限性见 `REPORT.md`。

## GitHub 仓库

https://github.com/Wang2Chen2xiao1/heart-disease-risk-prediction
