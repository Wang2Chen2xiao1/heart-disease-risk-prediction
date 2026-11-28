# -*- coding: utf-8 -*-
"""01 探索性数据分析（EDA）：统计描述、分布、相关性与特征-目标关系。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    load_dataset, ensure_dirs, RESULTS_DIR, FIGURES_DIR,
    CONTINUOUS, CATEGORICAL, FEATURE_CN,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ensure_dirs()
    df = load_dataset()
    n = len(df)

    # 1. 汇总描述表
    desc = df.describe().T.round(3)
    desc["missing"] = df.isna().sum()
    desc["target_corr"] = df.corr(numeric_only=True)["target"].round(3)
    desc.to_csv(os.path.join(RESULTS_DIR, "eda_summary.csv"), encoding="utf-8-sig")

    # 2. 目标分布
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["target"].value_counts().sort_index()
    labels = ["无心脏病", "有心脏病"]
    bars = ax.bar(labels, counts.values, color=["#667eea", "#764ba2"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center")
    ax.set_title("样本类别分布")
    ax.set_ylabel("样本数")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "01_target_distribution.png"), dpi=150)
    plt.close(fig)

    # 3. 连续特征直方图
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.flat, CONTINUOUS):
        ax.hist(df[col], bins=20, color="#667eea", edgecolor="white")
        ax.set_title(FEATURE_CN[col])
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "02_continuous_hist.png"), dpi=150)
    plt.close(fig)

    # 4. 相关性热力图
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("特征相关系数热力图")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "03_correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    # 5. 连续特征按目标分组箱线图
    fig, axes = plt.subplots(1, len(CONTINUOUS), figsize=(15, 4))
    for ax, col in zip(axes, CONTINUOUS):
        data = [df.loc[df.target == 0, col], df.loc[df.target == 1, col]]
        ax.boxplot(data, tick_labels=["无病", "患病"])
        ax.set_title(FEATURE_CN[col])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "04_box_by_target.png"), dpi=150)
    plt.close(fig)

    # 6. 类别特征分组患病率
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, col in zip(axes.flat, CATEGORICAL):
        rate = df.groupby(col)["target"].mean()
        ax.bar(rate.index.astype(str), rate.values, color="#764ba2")
        ax.set_title(FEATURE_CN[col])
        ax.set_ylabel("患病率")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "05_categorical_rate.png"), dpi=150)
    plt.close(fig)

    # 文本结论摘要
    top = corr["target"].drop("target").abs().sort_values(ascending=False).head(6)
    lines = [
        f"样本总数: {n}（无病 {int((df.target==0).sum())}，患病 {int((df.target==1).sum())}）",
        "与目标相关性绝对值最高的特征:",
    ]
    for col, v in top.items():
        lines.append(f"  - {FEATURE_CN[col]}({col}): {corr.loc[col,'target']:.3f}")
    with open(os.path.join(RESULTS_DIR, "eda_findings.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("EDA 图表已保存至 figures/")


if __name__ == "__main__":
    main()
