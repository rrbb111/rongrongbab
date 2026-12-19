"""Supplier-scoped paths and verified model identities shared by training and inference."""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "算法" / "公共"
sys.path.insert(0, str(COMMON_DIR))
PIGMENTS = ["红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄"]
CLASS_NUMERIC = ["L", "a", "b", "dL", "da", "db", "温度平均值", "湿度平均值"]
DELTA_NUMERIC = ["膜厚", "L", "a", "b", *PIGMENTS, "温度平均值", "湿度平均值"]
SUPPLIERS = ("YCR",)


class ModelUnavailable(ValueError):
    pass


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class ModelSet:
    supplier: str
    generic: bool = False

    def __post_init__(self):
        if self.supplier not in SUPPLIERS:
            raise ModelUnavailable("本项目只允许YCR，不允许调用其他供应商或跨供应商回退。")

    @property
    def kind(self):
        return "通用" if self.generic else "已知颜色"

    @property
    def folder(self):
        return ROOT / "模型" / self.supplier / self.kind

    @property
    def report_dir(self):
        return ROOT / "评估结果" / self.supplier / self.kind

    @property
    def data_dir(self):
        return ROOT / "数据" / "网页模型" / self.supplier

    @property
    def delta_data(self):
        return self.data_dir / f"{self.supplier}颜色增量数据.xlsx"

    @property
    def paths(self):
        prefix = f"{self.supplier}_通用_" if self.generic else f"{self.supplier}_"
        return {
            "pigments": self.folder / f"{prefix}pigment_models.pkl",
            **{axis: self.folder / f"{prefix}Δ{axis}_best_model.pkl" for axis in ("L", "a", "b")},
        }

    @property
    def manifest_path(self):
        return self.folder / f"{self.supplier}_{self.kind}_模型清单.json"

    @property
    def class_features(self):
        return CLASS_NUMERIC if self.generic else ["颜色", *CLASS_NUMERIC]

    @property
    def delta_features(self):
        return DELTA_NUMERIC if self.generic else ["颜色", *DELTA_NUMERIC]


def write_manifest(model_set):
    manifest = {
        "schemaVersion": 1, "supplier": model_set.supplier, "kind": model_set.kind,
        "colorFeatureUsed": not model_set.generic,
        "classifierFeatures": model_set.class_features, "deltaFeatures": model_set.delta_features,
        "stepData": str(model_set.delta_data.relative_to(ROOT)),
        "stepSheet": model_set.supplier, "stepDataSHA256": sha256(model_set.delta_data),
        "models": {key: {"file": path.name, "sha256": sha256(path)}
                   for key, path in model_set.paths.items() if path.is_file()},
    }
    model_set.folder.mkdir(parents=True, exist_ok=True)
    model_set.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )


def load_models(model_set):
    if not model_set.manifest_path.is_file():
        raise ModelUnavailable(f"缺少 {model_set.supplier} {model_set.kind}模型清单，请训练对应模型或使用技术员方案。")
    try:
        manifest = json.loads(model_set.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelUnavailable(f"{model_set.supplier} 模型清单无法读取：{error}") from error
    expected = {
        "schemaVersion": 1, "supplier": model_set.supplier, "kind": model_set.kind,
        "colorFeatureUsed": not model_set.generic,
        "classifierFeatures": model_set.class_features, "deltaFeatures": model_set.delta_features,
        "stepSheet": model_set.supplier,
    }
    expected_step_data = str(model_set.delta_data.relative_to(ROOT)).replace("\\", "/")
    actual_step_data = str(manifest.get("stepData", "")).replace("\\", "/") if isinstance(manifest, dict) else ""
    if (
        not isinstance(manifest, dict)
        or any(manifest.get(key) != value for key, value in expected.items())
        or actual_step_data != expected_step_data
    ):
        raise ModelUnavailable(f"{model_set.supplier} {model_set.kind}模型标识不匹配，拒绝加载。")
    identities = manifest.get("models")
    if not isinstance(identities, dict) or set(identities) != set(model_set.paths):
        raise ModelUnavailable(f"{model_set.supplier} {model_set.kind}模型清单不完整。")
    if not model_set.delta_data.is_file() or sha256(model_set.delta_data) != manifest.get("stepDataSHA256"):
        raise ModelUnavailable(f"{model_set.supplier} 步长数据与模型清单不一致，请核实数据并重新训练对应模型。")
    for key, path in model_set.paths.items():
        identity = identities[key]
        if not isinstance(identity, dict) or identity.get("file") != path.name:
            raise ModelUnavailable(f"{model_set.supplier} 模型文件名不匹配，拒绝跨供应商或跨类型加载。")
        if not path.is_file() or sha256(path) != identity.get("sha256"):
            raise ModelUnavailable(f"{model_set.supplier} 模型缺失或 SHA256 不匹配：{path.name}")
    classifiers = joblib.load(model_set.paths["pigments"])
    regressors = {axis: joblib.load(model_set.paths[axis]) for axis in ("L", "a", "b")}
    if not isinstance(classifiers, dict) or set(classifiers) != set(PIGMENTS):
        raise ModelUnavailable(f"{model_set.supplier} 色浆模型必须包含全部十种色浆。")
    for models, features in ((classifiers, model_set.class_features), (regressors, model_set.delta_features)):
        for model in models.values():
            if list(getattr(model, "feature_names_in_", [])) != features:
                raise ModelUnavailable(f"{model_set.supplier} {model_set.kind}模型特征不匹配。")
    return classifiers, regressors


def known_colors(classifiers, regressors):
    supported = None
    for model in [*classifiers.values(), *regressors.values()]:
        colors = None
        for step in model.named_steps.values():
            for _, transformer, columns in getattr(step, "transformers_", []):
                if "颜色" in columns and hasattr(transformer, "categories_"):
                    colors = set(map(str, transformer.categories_[list(columns).index("颜色")]))
        if colors is None:
            raise ModelUnavailable("已知颜色模型缺少颜色编码，无法核实适用范围。")
        supported = colors if supported is None else supported & colors
    if not supported:
        raise ModelUnavailable("分类与增量模型没有共同适用颜色。")
    return supported


def validate_step_data(model_set):
    data = pd.read_excel(model_set.delta_data, sheet_name=model_set.supplier, usecols=["具体的油漆供货商"])
    if data.empty or not data.iloc[:, 0].astype(str).str.strip().eq(model_set.supplier).all():
        raise ModelUnavailable(f"{model_set.supplier} 步长工作表混入其他供应商，拒绝生成建议。")
