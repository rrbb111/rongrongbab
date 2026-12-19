"""Single physical adjustment using the existing closed-loop modelling helpers."""

import json
import logging
import math
import threading

from .model_layout import ROOT, ModelSet, ModelUnavailable, load_models, known_colors, validate_step_data
import 闭环算法 as closed_loop

PIGMENTS = closed_loop.PIGMENTS
LOGGER = logging.getLogger("color-workbench")
SUPPLIER_COLORS = {
    "YCR": ["A9", "BK2", "DG", "DG5", "LG", "MB", "MG", "MS", "SL", "SL2", "SS", "SZ", "WG", "WG2"],
}


class NoImprovement(ValueError):
    pass


def cmc(measurement, standard):
    return closed_loop.calculate_cmc_value(
        tuple(measurement[axis] for axis in ("L", "a", "b")),
        tuple(standard[axis] for axis in ("L", "a", "b")),
    )


def within_tolerance(measurement, standard):
    return closed_loop.has_converged(
        cmc(measurement, standard),
        measurement,
        tuple(standard[axis] for axis in ("L", "a", "b")),
    )


class QuantitativeEngine:
    def __init__(self):
        self._resources = {}
        self._generic_resources = {}
        self._identities = {}
        self._lock = threading.Lock()

    def _load(self, model_set):
        models = load_models(model_set)
        manifest = json.loads(model_set.manifest_path.read_text(encoding="utf-8"))
        self._identities[(model_set.supplier, model_set.generic)] = {
            "supplier": model_set.supplier, "kind": model_set.kind,
            "manifest": str(model_set.manifest_path.relative_to(ROOT)), "models": manifest["models"],
        }
        return models

    def resources(self, supplier="YCR"):
        model_set = ModelSet(supplier)
        if supplier not in self._resources:
            classifiers, regressors = self._load(model_set)
            validate_step_data(model_set)
            steps = closed_loop.estimate_pigment_steps(model_set.delta_data, sheet_name=supplier)
            self._resources[supplier] = classifiers, regressors, steps, known_colors(classifiers, regressors)
        return self._resources[supplier]

    def generic_resources(self, supplier="YCR"):
        model_set = ModelSet(supplier, True)
        if supplier not in self._generic_resources:
            self._generic_resources[supplier] = self._load(model_set)
        return self._generic_resources[supplier]

    def recommend(self, task):
        with self._lock:
            job = task["job"]
            supplier = job["supplier"]
            classifiers, regressors, steps, supported = self.resources(supplier)
            generic = job["color"] not in supported
            if generic:
                classifiers, regressors = self.generic_resources(supplier)
            model_mode = f"{supplier} · " + ("通用模型（未知颜色，未经专项验证）" if generic else "已知颜色模型")
            identity = self._identities[(supplier, generic)]
            current = task["current"]
            standard = task["standard"]
            standard_lab = tuple(standard[axis] for axis in ("L", "a", "b"))
            model_state = {
                "颜色": job["color"],
                "膜厚": current["film"],
                **{axis: current[axis] for axis in ("L", "a", "b")},
                **task["cumulative"],
            }
            current_cmc = cmc(current, standard)
            if within_tolerance(current, standard):
                return {
                    "amounts": dict.fromkeys(PIGMENTS, 0.0),
                    "currentCMC": current_cmc,
                    "predictedCMC": current_cmc,
                    "predictedLab": {axis: current[axis] for axis in ("L", "a", "b")},
                    "candidates": [],
                    "modelMode": model_mode,
                    "modelIdentity": identity,
                    "reason": "当前仪器 Lab 已满足原算法色差条件，建议不再加料。仍须复核目视、光泽和膜厚，并录入实测结果。",
                    "risk": "不加料建议不等于生产放行；人工 CMC 与目视仍需技术员确认。",
                }
            recommendation = closed_loop.make_recommendation_features(model_state, standard_lab)
            recommendation["温度平均值"] = job["temperature"]
            recommendation["湿度平均值"] = job["humidity"]
            if generic:
                recommendation = recommendation.drop(columns="颜色")
            ranked = sorted(
                [(pigment, closed_loop.classifier_probability(classifiers[pigment], recommendation))
                 for pigment in PIGMENTS],
                key=lambda pair: pair[1],
                reverse=True,
            )[:closed_loop.TOP_K]
            selected = None
            evaluated = []
            prior_stalls = 0
            for record in reversed(task["history"]):
                if record["computedCMC"] < record["beforeComputedCMC"] - 1e-12:
                    break
                prior_stalls += 1
            for retry in range(closed_loop.MAX_NO_IMPROVEMENT_ROUNDS):
                evaluated = []
                for rank, (pigment, probability) in enumerate(ranked, 1):
                    amount = round(closed_loop.adaptive_step_size(
                        steps[pigment], current_cmc, model_state, standard_lab, prior_stalls + retry,
                    ), 6)
                    if not math.isfinite(amount) or amount <= 0 or not math.isfinite(probability):
                        LOGGER.warning("第 %s 次候选评估：%s 用量或概率无效，跳过。", retry + 1, pigment)
                        continue
                    candidate_state = model_state.copy()
                    candidate_state[pigment] += amount
                    features = closed_loop.make_delta_features(candidate_state)
                    features["温度平均值"] = job["temperature"]
                    features["湿度平均值"] = job["humidity"]
                    if generic:
                        features = features.drop(columns="颜色")
                    delta = {axis: float(regressors[axis].predict(features)[0]) for axis in ("L", "a", "b")}
                    predicted_lab = {axis: current[axis] + delta[axis] for axis in ("L", "a", "b")}
                    if not all(math.isfinite(value) for value in predicted_lab.values()):
                        LOGGER.warning("第 %s 次候选评估：%s 预测 Lab 非有限，跳过。", retry + 1, pigment)
                        continue
                    predicted_cmc = closed_loop.calculate_cmc_value(
                        tuple(predicted_lab[axis] for axis in ("L", "a", "b")), standard_lab,
                    )
                    if not math.isfinite(predicted_cmc) or not 0 <= predicted_lab["L"] <= 100:
                        LOGGER.warning("第 %s 次候选评估：%s 预测 CMC 或 L 无效，跳过。", retry + 1, pigment)
                        continue
                    evaluated.append({
                        "rank": rank, "pigment": pigment, "probability": probability,
                        "amount": amount, "cmc": predicted_cmc, "lab": predicted_lab,
                        "converged": closed_loop.has_converged(predicted_cmc, predicted_lab, standard_lab),
                    })
                if evaluated:
                    best = closed_loop.select_best_candidate(evaluated)
                    if best["cmc"] < current_cmc - 1e-12 or best["converged"]:
                        selected = best
                        break
            if selected is None:
                LOGGER.warning("达到 %s 次候选循环限制，未找到有效且改善色差的用量：失败。", closed_loop.MAX_NO_IMPROVEMENT_ROUNDS)
                raise NoImprovement("失败")
            amounts = dict.fromkeys(PIGMENTS, 0.0)
            amounts[selected["pigment"]] = round(selected["amount"], 6)
            return {
                "amounts": amounts,
                "currentCMC": current_cmc,
                "predictedCMC": selected["cmc"],
                "predictedLab": selected["lab"],
                "candidates": evaluated,
                "modelMode": model_mode,
                "modelIdentity": identity,
                "reason": (
                    f"使用{model_mode}。"
                    f"色浆指导模型筛选 Top3，颜色增量模型比较预测 CMC，使用历史正向加料中位数及自适应步长。"
                    f"本轮建议 {selected['pigment']} +{amounts[selected['pigment']]:g} g；"
                    f"计算 CMC {current_cmc:.4f} → 预测 {selected['cmc']:.4f}。"
                    "只执行这一轮，下一轮必须使用现场复测值，不能把模拟值当作实测。"
                ),
                "risk": (f"未知颜色使用不含颜色特征的 {supplier} 通用模型，属于未经该颜色专项验证的预测，请谨慎小步复测。"
                         if generic else f"建议为现有 {supplier} 模型预测，不是实测保证；只适用于与训练数据一致的用量单位和工艺。须由技术员确认后小步加料。"),
            }
