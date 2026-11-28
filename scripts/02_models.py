# -*- coding: utf-8 -*-
"""02 建模与对比：预处理 -> 多模型训练 -> 交叉验证 -> 测试集评估 -> 可视化。"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix,
)

from utils import (
    load_dataset, ensure_dirs, RESULTS_DIR, FIGURES_DIR,
    CONTINUOUS, CATEGORICAL,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
RANDOM_STATE = 42


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CONTINUOUS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def build_models():
    return {
        "逻辑回归": Pipeline([
            ("pre", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "K近邻": Pipeline([
            ("pre", build_preprocessor()),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "决策树": Pipeline([
            ("pre", build_preprocessor()),
            ("model", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
        ]),
        "随机森林": Pipeline([
            ("pre", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
        ]),
        "支持向量机": Pipeline([
            ("pre", build_preprocessor()),
            ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]),
        "梯度提升": Pipeline([
            ("pre", build_preprocessor()),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }


def main():
    ensure_dirs()
    df = load_dataset()
    X = df.drop(columns="target")
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"训练集 {len(X_train)}，测试集 {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    # 轻量超参搜索：随机森林与 SVM
    rf = models["随机森林"]
    rf_grid = GridSearchCV(
        rf,
        {"model__n_estimators": [200, 300], "model__max_depth": [3, 5, None]},
        cv=cv, scoring="f1", n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    models["随机森林"] = rf_grid.best_estimator_

    svm = models["支持向量机"]
    svm_grid = GridSearchCV(
        svm,
        {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.1]},
        cv=cv, scoring="f1", n_jobs=-1,
    )
    svm_grid.fit(X_train, y_train)
    models["支持向量机"] = svm_grid.best_estimator_

    rows = []
    trained = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        trained[name] = pipe

        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "模型": name,
            "CV准确率": cv_acc.mean(),
            "CV_F1": cv_f1.mean(),
            "CV_AUC": cv_auc.mean(),
            "测试准确率": accuracy_score(y_test, y_pred),
            "精确率": precision_score(y_test, y_pred),
            "召回率": recall_score(y_test, y_pred),
            "测试F1": f1_score(y_test, y_pred),
            "测试AUC": roc_auc_score(y_test, y_proba),
        })

    metrics = pd.DataFrame(rows).set_index("模型")
    metrics.round(4).to_csv(os.path.join(RESULTS_DIR, "model_metrics.csv"), encoding="utf-8-sig")
    print(metrics.round(4))

    # 图1：测试集 F1 / AUC 对比
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metrics))
    w = 0.38
    ax.bar(x - w / 2, metrics["测试F1"], w, label="测试 F1", color="#667eea")
    ax.bar(x + w / 2, metrics["测试AUC"], w, label="测试 AUC", color="#764ba2")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.index, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_title("各模型测试集 F1 与 AUC 对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "06_model_comparison.png"), dpi=150)
    plt.close(fig)

    # 图2：ROC 曲线
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, pipe in trained.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR")
    ax.set_title("ROC 曲线对比")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "07_roc_curves.png"), dpi=150)
    plt.close(fig)

    # 图3：混淆矩阵
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (name, pipe) in zip(axes.flat, trained.items()):
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Purples")
        ax.set_title(name)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["无病", "患病"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["无病", "患病"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "08_confusion_matrices.png"), dpi=150)
    plt.close(fig)

    # 图4：随机森林特征重要性
    rf_pipe = trained["随机森林"]
    pre = rf_pipe.named_steps["pre"]
    model = rf_pipe.named_steps["model"]
    feat_names = pre.get_feature_names_out()
    imp = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    imp.sort_values().plot.barh(ax=ax, color="#764ba2")
    ax.set_title("随机森林特征重要性 Top12")
    ax.set_xlabel("重要性")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "09_feature_importance.png"), dpi=150)
    plt.close(fig)

    best = metrics["测试F1"].idxmax()
    best_auc = metrics["测试AUC"].idxmax()
    with open(os.path.join(RESULTS_DIR, "model_findings.txt"), "w", encoding="utf-8") as f:
        f.write(f"按测试集 F1 最优: {best}\n")
        f.write(f"按测试集 AUC 最优: {best_auc}\n")
        f.write("\n模型指标明细见 model_metrics.csv\n")
    print(f"\nF1 最优: {best}；AUC 最优: {best_auc}")


if __name__ == "__main__":
    main()
