"""YCR 色浆指导训练，使用 YCR 固定训练集和测试集。"""

import pandas as pd
import numpy as np
import joblib
import sys
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ========== 0. 配置 ==========
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from 应用服务.model_layout import ModelSet, write_manifest

MODEL_SET = ModelSet("YCR")
TRAIN_PATH = MODEL_SET.data_dir / "YCR训练集1106.xlsx"
TRAIN_SHEET_NAME = "YCR"
TEST_PATH = MODEL_SET.data_dir / "YCR测试集1106.xlsx"
MODEL_PATH = MODEL_SET.paths["pigments"]

CAT_COLS = ["颜色"]
NUM_COLS = ["L", "a", "b",
            "dL", "da", "db",
            "温度平均值", "湿度平均值"]
PIGMENTS = ["红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄"]

# ========== 1. 读取并检查数据 ==========
df = pd.read_excel(TRAIN_PATH, sheet_name=TRAIN_SHEET_NAME)
df.rename(columns={"温度": "温度平均值", "湿度": "湿度平均值"}, inplace=True)
test_df = pd.read_excel(TEST_PATH)
required_columns = CAT_COLS + NUM_COLS + PIGMENTS
for dataset_name, dataset in (("训练集", df), ("测试集", test_df)):
    supplier = "具体的油漆供货商"
    if supplier not in dataset or not dataset[supplier].astype(str).str.strip().eq("YCR").all():
        raise ValueError(f"YCR {dataset_name}混入其他供应商，拒绝训练。")
    missing_columns = [column for column in required_columns if column not in dataset.columns]
    if missing_columns:
        raise ValueError(f"{dataset_name} Excel 缺少必需字段：" + "、".join(missing_columns))
    dataset.drop(columns=dataset.columns.difference(required_columns), inplace=True)
    for column in NUM_COLS + PIGMENTS:
        dataset[column] = pd.to_numeric(dataset[column], errors="raise")
    dataset[PIGMENTS] = dataset[PIGMENTS].fillna(0)

# ========== 2. 构造 0/1 标签（同一行：用量>0 记 1） ==========
for p in PIGMENTS:
    df[f"y_{p}"] = (df[p] > 0).astype(int)
    test_df[f"y_{p}"] = (test_df[p] > 0).astype(int)

print(f"训练集样本数：{len(df)}；测试集样本数：{len(test_df)}")
print("各色浆正样本数：", {p: int(df[f'y_{p}'].sum()) for p in PIGMENTS})

# ========== 3. 使用用户指定的固定训练集和测试集 ==========
X_tr = df[CAT_COLS + NUM_COLS]
X_te = test_df[CAT_COLS + NUM_COLS]

# ========== 4. 训练 10 个二分类模型 ==========
def make_model():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("num", "passthrough", NUM_COLS),
    ])
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", clf)])

models = {}
print("\n===== 各色浆模型 =====")
for p in PIGMENTS:
    y_tr = df[f"y_{p}"]
    if y_tr.nunique() < 2:   # 全是0或全是1，无法训练分类器
        print(f"[跳过] {p}：训练集只有一种类别")
        continue
    m = make_model().fit(X_tr, y_tr)
    models[p] = m

    y_te = test_df[f"y_{p}"]
    y_pred = m.predict(X_te)
    accuracy = accuracy_score(y_te, y_pred)
    precision = precision_score(y_te, y_pred, zero_division=0)
    recall = recall_score(y_te, y_pred, zero_division=0)
    f1 = f1_score(y_te, y_pred, zero_division=0)

    if y_te.nunique() == 2:
        auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
        balanced_accuracy = balanced_accuracy_score(y_te, y_pred)
        auc_text = f"{auc:.3f}"
        balanced_accuracy_text = f"{balanced_accuracy:.3f}"
    else:
        auc_text = "N/A（测试集只有一个类别）"
        balanced_accuracy_text = "N/A（测试集只有一个类别）"

    print(
        f"{p}: 正样本={int(y_te.sum())}/{len(y_te)}, "
        f"Accuracy={accuracy:.3f}, Precision={precision:.3f}, "
        f"Recall={recall:.3f}, F1={f1:.3f}, "
        f"BalancedAccuracy={balanced_accuracy_text}, ROC-AUC={auc_text}"
    )

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(models, MODEL_PATH)
write_manifest(MODEL_SET)
print(f"\n模型已保存到：{MODEL_PATH}")

# ========== 6. 整体评估：Top-1 / Top-3 命中率 ==========
# 批量算出测试集每条样本对每种色浆的概率
prob_te = pd.DataFrame({p: m.predict_proba(X_te)[:, 1] for p, m in models.items()},
                       index=test_df.index)

def topk_hit(k):
    hits, total = 0, 0
    for i in test_df.index:
        true_set = {p for p in PIGMENTS if test_df.loc[i, f"y_{p}"] == 1}
        if not true_set:
            continue
        topk = set(prob_te.loc[i].sort_values(ascending=False).index[:k])
        hits += bool(topk & true_set)
        total += 1
    return hits / total if total else np.nan

def topk_all_hit(k):
    hits, total = 0, 0
    for i in test_df.index:
        true_set = {p for p in PIGMENTS if test_df.loc[i, f"y_{p}"] == 1}
        if not true_set:
            continue
        topk = set(prob_te.loc[i].sort_values(ascending=False).index[:k])
        hits += true_set.issubset(topk)
        total += 1
    return hits / total if total else np.nan

print(f"\nTop-1 单个颜色命中率: {topk_hit(1):.2%}")
print(f"Top-3 单个颜色命中率: {topk_hit(3):.2%}")
print(f"Top-1 全部颜色命中率: {topk_all_hit(1):.2%}")
print(f"Top-3 全部颜色命中率: {topk_all_hit(3):.2%}")
