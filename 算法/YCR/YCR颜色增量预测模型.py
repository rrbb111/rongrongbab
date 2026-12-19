"""YCR 颜色增量模型训练：只读 YCR 工作表，输出到 YCR 已知颜色模型目录。"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from 应用服务.model_layout import ModelSet, write_manifest

ROOT = Path(__file__).resolve().parent
MODEL_SET = ModelSet("YCR")
DATA_PATH = MODEL_SET.delta_data
OUTPUT_DIR = MODEL_SET.folder
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_TRIALS = 30

COLOR_COLUMN = "颜色"
NUMERIC_FEATURES = [
    "膜厚", "L", "a", "b", "红", "黄", "蓝", "绿", "黑", "白", "棕",
    "紫", "银", "PG2黄", "温度平均值", "湿度平均值",
]
FEATURES = [COLOR_COLUMN, *NUMERIC_FEATURES]
TARGETS = ["ΔL", "Δa", "Δb"]
PIGMENT_COLUMNS = [
    "红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄",
]


def load_data(path):
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    data = pd.read_excel(path, sheet_name="YCR")
    supplier = "具体的油漆供货商"
    if supplier not in data or not data[supplier].astype(str).str.strip().eq("YCR").all():
        raise ValueError("YCR 增量训练数据混入其他供应商，拒绝训练。")
    required = FEATURES + TARGETS
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("Excel 缺少必需字段：" + "、".join(missing))

    data = data[required].copy()
    data[COLOR_COLUMN] = data[COLOR_COLUMN].astype("string").str.strip()
    data.loc[data[COLOR_COLUMN].eq(""), COLOR_COLUMN] = pd.NA
    for column in NUMERIC_FEATURES + TARGETS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # 色浆空白表示未投入，按 0 处理；其他字段缺失的记录不参与建模。
    data[PIGMENT_COLUMNS] = data[PIGMENT_COLUMNS].fillna(0)
    data = data.dropna(subset=[COLOR_COLUMN, *FEATURES, *TARGETS]).reset_index(drop=True)
    if data.empty:
        raise ValueError("清理缺失值后没有可用于建模的数据。")
    return data


def make_groups(data):
    """
    提取色浆组合标签：
    仅当色浆用量 > 0 时计入组合，多个色浆用 '+' 连接，未投入记为 '无色浆'。
    """
    return data[PIGMENT_COLUMNS].gt(0).apply(
        lambda row: "+".join(row.index[row].tolist()) or "无色浆",
        axis=1,
    )


def make_stratification_labels(data, recipes):
    """
    构建联合分层标签：目标颜色_色浆组合。
    例如：蓝色_白、蓝色_白+黄、蓝色_白+黄+蓝、红色_白。
    """
    return (data[COLOR_COLUMN].astype(str).str.strip() + "_" + recipes.astype(str)).rename("颜色_色浆组合")


def split_test_by_stratification(data, stratification_labels, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    基于‘目标颜色_色浆组合’联合标签的分层划分规则：
    1. 【核心机制】仅有 1 条数据的孤立配方（n == 1）：100% 完全保留在训练集，不参与测试集抽样，
       确保测试集中的每一种配方在训练集里都有底稿（至少学习过 1 次以上），避免外推失真；
    2. 对于样本数 >= 2 的配方：按约 20%（test_size）比例分层随机抽取到测试集，
       同时保证训练集至少保留 1 条；
    3. 全量数据（452条）充分利用，无任何数据浪费。
    """
    rng = np.random.default_rng(random_state)
    group_indices = {}
    for idx, label in enumerate(stratification_labels):
        group_indices.setdefault(label, []).append(idx)

    train_indices = []
    test_indices = []

    for label, indices in group_indices.items():
        n = len(indices)
        if n == 1:
            # 仅有 1 条数据的配方：100% 完全保留在训练集
            train_indices.extend(indices)
        else:
            # 样本数 >= 2 的配方：按比例随机抽取到测试集
            shuffled = rng.permutation(indices)
            n_test = max(1, int(round(n * test_size)))
            n_test = min(n_test, n - 1)  # 确保训练集至少保留 1 条

            test_indices.extend(shuffled[:n_test].tolist())
            train_indices.extend(shuffled[n_test:].tolist())

    return np.array(train_indices), np.array(test_indices)


def make_adaptive_stratified_kfold_splits(stratification_labels, n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """
    在训练集内部进行自适应五折分层交叉验证：
    按‘目标颜色_色浆组合’在组内洗牌后轮流发牌（Round-Robin），
    确保每折验证集大小高度均衡（~20%），且各类颜色和配方在各折均匀覆盖。
    """
    rng = np.random.default_rng(random_state)
    group_positions = {}
    for pos, label in enumerate(stratification_labels):
        group_positions.setdefault(label, []).append(pos)

    fold_assignments = [0] * len(stratification_labels)
    for label, positions in group_positions.items():
        shuffled = rng.permutation(positions)
        start_fold = rng.integers(0, n_splits)
        for rank, pos in enumerate(shuffled):
            fold_assignments[pos] = int((start_fold + rank) % n_splits)

    fold_splits = []
    for fold_id in range(n_splits):
        val_idx = [pos for pos, f in enumerate(fold_assignments) if f == fold_id]
        fit_idx = [pos for pos, f in enumerate(fold_assignments) if f != fold_id]
        fold_splits.append((np.array(fit_idx), np.array(val_idx)))

    return fold_splits


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "颜色独热编码",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [COLOR_COLUMN],
            ),
            ("数值特征", "passthrough", NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def make_model(model_name, params=None):
    params = params or {}
    if model_name == "随机森林":
        return RandomForestRegressor(
            n_estimators=params.get("n_estimators", 600),
            max_depth=params.get("max_depth"),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            max_features=params.get("max_features", 1.0),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "XGBoost":
        return XGBRegressor(
            n_estimators=params.get("n_estimators", 500),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("learning_rate", 0.03),
            objective="reg:squarederror",
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_lambda=params.get("reg_lambda", 1.0),
            min_child_weight=params.get("min_child_weight", 1.0),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "LightGBM":
        return LGBMRegressor(
            n_estimators=params.get("n_estimators", 500),
            max_depth=params.get("max_depth", 4),
            num_leaves=params.get("num_leaves", 15),
            learning_rate=params.get("learning_rate", 0.03),
            subsample=params.get("subsample", 0.8),
            subsample_freq=1,
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_lambda=params.get("reg_lambda", 1.0),
            min_child_samples=params.get("min_child_samples", 5),
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"未知模型名称：{model_name}")


def make_pipeline(model_name, params=None):
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("model", make_model(model_name, params)),
        ]
    )


def suggest_parameters(trial, model_name):
    if model_name == "随机森林":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [None, 6, 8, 12, 16, 24]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.001, 10.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10.0, log=True),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.001, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 3, 20),
        }
    raise ValueError(f"未知模型名称：{model_name}")


def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R²": r2_score(actual, predicted),
    }


def main():
    """仅按训练集内部交叉验证 R² 调参及选模型，冠军重训后评估测试集。"""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = load_data(DATA_PATH)
    recipes = make_groups(data)
    strata = make_stratification_labels(data, recipes)

    # 实施全量数据分层划分：单条样本 100% 强制保留在训练集中，>=2 条的样本按约 20% 分层抽取至测试集
    train_indices, test_indices = split_test_by_stratification(data, strata)
    development = data.iloc[train_indices].copy().reset_index(drop=True)
    test = data.iloc[test_indices].copy().reset_index(drop=True)
    development_strata = strata.iloc[train_indices].reset_index(drop=True)
    if len(test) < 2:
        raise ValueError("测试集至少需要 2 条样本，才能计算 R² 指标。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_splits = make_adaptive_stratified_kfold_splits(
        development_strata,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    )
    if any(len(fit_indices) == 0 or len(validation_indices) < 2
           for fit_indices, validation_indices in fold_splits):
        raise ValueError("交叉验证每折需要非空训练集和至少 2 条验证样本，才能计算 R²。")
    x_development = development[FEATURES]
    x_test = test[FEATURES]

    for target in TARGETS:
        best_score = -np.inf
        best_model_name = None
        best_params = None
        for model_name in ["随机森林", "XGBoost", "LightGBM"]:
            def objective(trial):
                params = suggest_parameters(trial, model_name)
                fold_metrics = []
                for fit_indices, validation_indices in fold_splits:
                    pipeline = make_pipeline(model_name, params)
                    x_fit = x_development.iloc[fit_indices]
                    y_fit = development[target].iloc[fit_indices]
                    x_validation = x_development.iloc[validation_indices]
                    y_validation = development[target].iloc[validation_indices]
                    pipeline.fit(x_fit, y_fit)
                    prediction = pipeline.predict(x_validation)
                    fold_metrics.append(calculate_metrics(y_validation, prediction))

                mean_metrics = {
                    metric: float(np.mean([fold[metric] for fold in fold_metrics]))
                    for metric in ("MAE", "MSE", "RMSE", "R²")
                }
                if not np.isfinite(mean_metrics["R²"]):
                    raise ValueError(f"{model_name} | {target} 的交叉验证 R² 无效，无法调参。")
                trial.set_user_attr("cv_metrics", mean_metrics)
                return mean_metrics["R²"]

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
            )
            study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

            score = study.best_value
            if best_model_name is None or score > best_score:
                best_score = score
                best_model_name = model_name
                best_params = study.best_params

        best_pipeline = make_pipeline(best_model_name, best_params)
        best_pipeline.fit(x_development, development[target])
        test_metrics = calculate_metrics(test[target], best_pipeline.predict(x_test))

        model_path = MODEL_SET.paths[target[1:]]
        joblib.dump(best_pipeline, model_path)
        print(f"{target} | 最优模型：{best_model_name}")
        print(f"最优参数：{best_params}")
        print(f"训练集五折交叉验证平均 R²：{best_score:.6f}")
        print("测试集指标：")
        print(pd.Series(test_metrics).to_string(float_format=lambda value: f"{value:.6f}"))
    write_manifest(MODEL_SET)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"建模失败：{error}") from error
