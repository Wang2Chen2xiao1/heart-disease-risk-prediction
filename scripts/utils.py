# -*- coding: utf-8 -*-
"""数据加载、清洗与公共工具函数。

数据集：UCI Heart Disease（Cleveland 子集，processed.cleveland.data）
任务：二分类，预测患者是否存在心脏病（num=0 为无病，num>0 为患病）。
"""
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

# 连续型数值特征（参与标准化）
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
# 类别型特征（做独热编码）
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

FEATURE_CN = {
    "age": "年龄",
    "sex": "性别（0女/1男）",
    "cp": "胸痛类型",
    "trestbps": "静息血压",
    "chol": "血清胆固醇",
    "fbs": "空腹血糖>120",
    "restecg": "静息心电图",
    "thalach": "最大心率",
    "exang": "运动诱发心绞痛",
    "oldpeak": "ST 压低值",
    "slope": "ST 段斜率",
    "ca": "主要血管数",
    "thal": "地中海贫血类型",
    "target": "是否患病",
}


def load_raw() -> pd.DataFrame:
    """读取原始 .data 文件，缺失值 '?' 转为 NaN。"""
    path = os.path.join(DATA_DIR, "processed.cleveland.data")
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """清洗：目标二值化；类别列转 Int64；连续列转 float；删除缺失行。"""
    df = df.copy()
    # 原始 num: 0=无病, 1/2/3/4=患病 -> 二分类 0/1
    df["target"] = (df["target"] > 0).astype(int)
    # 缺失值统计后，本数据集缺失仅出现在 ca、thal，样本量小，直接删除缺失行
    df = df.dropna(subset=["ca", "thal"]).reset_index(drop=True)
    df["ca"] = df["ca"].astype(int)
    df["thal"] = df["thal"].astype(int)
    return df


def load_dataset() -> pd.DataFrame:
    return clean(load_raw())


def ensure_dirs() -> None:
    for d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    raw = load_raw()
    print("原始样本数:", len(raw))
    print("缺失值统计:\n", raw.isna().sum()[raw.isna().sum() > 0])
    df = clean(raw)
    print("清洗后样本数:", len(df))
    print("类别分布:\n", df["target"].value_counts())
    print(df.describe().round(2))
