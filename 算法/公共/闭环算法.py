import numpy as np
import pandas as pd
import time
from cmc计算测试 import calculate_cmc


PIGMENTS = ["红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄"]
LAB_AXES = ("L", "a", "b")
STANDARD_COLUMNS = {"L": "L标准颜色", "a": "a标准颜色", "b": "b标准颜色"}
TEMPERATURE = 21.0
HUMIDITY = 55.0
CMC_THRESHOLD = 0.4
LAB_TOLERANCE = 0.2
TIME_LIMIT_SECONDS = 300
MAX_STEPS = 10
MAX_NO_IMPROVEMENT_ROUNDS = 3
TOP_K = 3


def estimate_pigment_steps(training_path, sheet_name="YCR"):
    """Use same-day, same-color, same-batch consecutive records for step sizes."""
    if not training_path.is_file():
        raise FileNotFoundError(f"找不到训练数据：{training_path}")

    training = pd.read_excel(training_path, sheet_name=sheet_name)
    training.columns = training.columns.astype(str).str.strip()
    required = ["日期", "次数", "颜色", "油漆批次号", *PIGMENTS]
    missing = [column for column in required if column not in training.columns]
    if missing:
        raise ValueError("训练表缺少步长估算字段：" + "、".join(missing))

    training["次数"] = pd.to_numeric(training["次数"], errors="coerce")
    training["颜色"] = training["颜色"].astype("string").str.strip()
    for pigment in PIGMENTS:
        training[pigment] = pd.to_numeric(training[pigment], errors="coerce").fillna(0)

    key_columns = ["日期", "颜色", "油漆批次号"]
    usable = training.dropna(subset=[*key_columns, "次数"])
    positive_increments = {pigment: [] for pigment in PIGMENTS}

    for _, group in usable.groupby(key_columns, sort=False, dropna=False):
        count_positions = group.groupby("次数", sort=False).indices
        for count, positions in count_positions.items():
            next_positions = count_positions.get(count + 1, [])
            if len(positions) != 1 or len(next_positions) != 1:
                continue
            previous = group.iloc[positions[0]]
            following = group.iloc[next_positions[0]]
            for pigment in PIGMENTS:
                increment = float(following[pigment] - previous[pigment])
                if increment > 0:
                    positive_increments[pigment].append(increment)

    steps = {}
    for pigment, increments in positive_increments.items():
        if increments:
            steps[pigment] = round(float(np.median(increments)), 6)
        elif pigment == "棕":
            steps[pigment] = 1.0
        else:
            raise ValueError(f"训练记录中没有 {pigment} 的正向加料量，无法估算步长。")
    return steps


def load_test_table(path, sheet_name):
    data = pd.read_excel(path, sheet_name=sheet_name)
    data.columns = data.columns.astype(str).str.strip()
    required = [
        "颜色", "膜厚", "L", "a", "b", *STANDARD_COLUMNS.values(), *PIGMENTS,
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("测试数据缺少必需字段：" + "、".join(missing))

    data["颜色"] = data["颜色"].astype("string").str.strip()
    numeric_columns = [
        "膜厚", "L", "a", "b", *STANDARD_COLUMNS.values(), *PIGMENTS,
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[PIGMENTS] = data[PIGMENTS].fillna(0)

    invalid = data["颜色"].isna() | data[numeric_columns].isna().any(axis=1)
    if invalid.any():
        excel_rows = (data.index[invalid] + 2).tolist()
        raise ValueError("测试表以下行存在空颜色或非数值输入：" + "、".join(map(str, excel_rows)))
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("测试数据包含无穷大数值，无法进行模拟。")
    return data


def classifier_probability(model, features):
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if 1 not in classes:
        return 0.0
    return float(probabilities[classes.index(1)])


def make_recommendation_features(state, standard_lab):
    return pd.DataFrame([{
        "颜色": state["颜色"],
        "L": state["L"],
        "a": state["a"],
        "b": state["b"],
        "dL": state["L"] - standard_lab[0],
        "da": state["a"] - standard_lab[1],
        "db": state["b"] - standard_lab[2],
        "温度平均值": TEMPERATURE,
        "湿度平均值": HUMIDITY,
    }], columns=["颜色", "L", "a", "b", "dL", "da", "db", "温度平均值", "湿度平均值"])


def make_delta_features(state):
    values = {
        "颜色": state["颜色"],
        "膜厚": state["膜厚"],
        "L": state["L"],
        "a": state["a"],
        "b": state["b"],
        **{pigment: state[pigment] for pigment in PIGMENTS},
        "温度平均值": TEMPERATURE,
        "湿度平均值": HUMIDITY,
    }
    columns = ["颜色", "膜厚", "L", "a", "b", *PIGMENTS, "温度平均值", "湿度平均值"]
    return pd.DataFrame([values], columns=columns)


def calculate_cmc_value(current_lab, standard_lab):
    return float(calculate_cmc(current_lab, standard_lab)["CMC"])


def calculate_state_cmc(state, standard_lab):
    current_lab = tuple(state[axis] for axis in LAB_AXES)
    return calculate_cmc_value(current_lab, standard_lab)


def has_converged(cmc_value, state, standard_lab):
    lab_deviations = [
        abs(state[axis] - standard_value)
        for axis, standard_value in zip(LAB_AXES, standard_lab)
    ]
    lab_within_tolerance = all(
        deviation < LAB_TOLERANCE
        and not np.isclose(deviation, LAB_TOLERANCE, rtol=0.0, atol=1e-12)
        for deviation in lab_deviations
    )
    return cmc_value < CMC_THRESHOLD and lab_within_tolerance


def adaptive_step_size(base_step, current_cmc, state, standard_lab, no_improvement_rounds):
    cmc_scale = min(1.0, max(0.1, current_cmc))
    lab_scale = max(
        abs(state[axis] - standard_value) / LAB_TOLERANCE
        for axis, standard_value in zip(LAB_AXES, standard_lab)
    )
    proximity_scale = min(1.0, max(cmc_scale, lab_scale))
    retry_scale = 0.5 ** no_improvement_rounds
    return base_step * max(0.05, proximity_scale * retry_scale)


def select_best_candidate(candidates):
    return min(
        candidates,
        key=lambda item: (
            not item["converged"],
            item["cmc"],
            -item["probability"],
            item["rank"],
        ),
    )


def simulate_row(
    row, excel_row, pigment_models, delta_models, steps, *,
    numeric_only=False, temperature=TEMPERATURE, humidity=HUMIDITY, strict_predictions=False,
):
    started_at = time.monotonic()
    deadline = started_at + TIME_LIMIT_SECONDS
    state = {
        "颜色": str(row["颜色"]).strip(),
        "膜厚": float(row["膜厚"]),
        "L": float(row["L"]),
        "a": float(row["a"]),
        "b": float(row["b"]),
        **{pigment: float(row[pigment]) for pigment in PIGMENTS},
    }
    standard_lab = tuple(float(row[STANDARD_COLUMNS[axis]]) for axis in LAB_AXES)
    initial_cmc = calculate_state_cmc(state, standard_lab)
    initial_deviations = {
        axis: state[axis] - standard_lab[index]
        for index, axis in enumerate(LAB_AXES)
    }
    cumulative = {pigment: 0.0 for pigment in PIGMENTS}
    details = []
    candidate_details = []
    stop_reason = "达到最大循环次数"
    no_improvement_rounds = 0

    if has_converged(initial_cmc, state, standard_lab):
        stop_reason = "初始CMC和三轴Lab偏差均达标"
    else:
        step_number = 0
        while step_number < MAX_STEPS and time.monotonic() < deadline:
            step_number += 1
            recommendation_features = make_recommendation_features(state, standard_lab)
            recommendation_features["温度平均值"] = temperature
            recommendation_features["湿度平均值"] = humidity
            if numeric_only:
                recommendation_features = recommendation_features.drop(columns="颜色")
            probabilities = [
                (pigment, classifier_probability(pigment_models[pigment], recommendation_features))
                for pigment in PIGMENTS
            ]
            if strict_predictions and any(not np.isfinite(probability) or not 0 <= probability <= 1
                                          for _, probability in probabilities):
                raise ValueError("YCR色浆分类预测包含无效概率。")
            ranked = sorted(probabilities, key=lambda item: (-item[1], PIGMENTS.index(item[0])))[:TOP_K]

            current_cmc = calculate_state_cmc(state, standard_lab)
            evaluated = []
            for rank, (pigment, probability) in enumerate(ranked, start=1):
                step_size = adaptive_step_size(
                    steps[pigment],
                    current_cmc,
                    state,
                    standard_lab,
                    no_improvement_rounds,
                )
                candidate_state = state.copy()
                candidate_state[pigment] += step_size
                delta_features = make_delta_features(candidate_state)
                delta_features["温度平均值"] = temperature
                delta_features["湿度平均值"] = humidity
                if numeric_only:
                    delta_features = delta_features.drop(columns="颜色")
                predicted_delta = {
                    axis: float(delta_models[axis].predict(delta_features)[0])
                    for axis in LAB_AXES
                }
                if strict_predictions and not all(np.isfinite(value) for value in predicted_delta.values()):
                    raise ValueError("YCR增量模型预测包含非有限值，不能进行闭环模拟。")
                predicted_lab = {
                    axis: state[axis] + predicted_delta[axis]
                    for axis in LAB_AXES
                }
                predicted_cmc = calculate_cmc_value(
                    tuple(predicted_lab[axis] for axis in LAB_AXES),
                    standard_lab,
                )
                if strict_predictions and (
                    not np.isfinite(predicted_cmc) or not all(np.isfinite(value) for value in predicted_lab.values())
                ):
                    raise ValueError("YCR模拟的预测Lab或CMC非有限。")
                candidate = {
                    "rank": rank,
                    "pigment": pigment,
                    "probability": probability,
                    "step_size": step_size,
                    "state": candidate_state,
                    "delta": predicted_delta,
                    "lab": predicted_lab,
                    "cmc": predicted_cmc,
                    "converged": has_converged(predicted_cmc, predicted_lab, standard_lab),
                }
                evaluated.append(candidate)

            if time.monotonic() >= deadline:
                stop_reason = "达到单条样本5分钟时间限制"
                break
            selected = select_best_candidate(evaluated)
            cmc_improved = selected["cmc"] < current_cmc - 1e-12
            apply_candidate = cmc_improved or selected["converged"]
            if cmc_improved:
                no_improvement_rounds = 0
            else:
                no_improvement_rounds += 1
            for candidate in evaluated:
                candidate_details.append({
                    "测试表行号": excel_row,
                    "颜色": state["颜色"],
                    "轮次": step_number,
                    "推荐排序": candidate["rank"],
                    "候选色浆": candidate["pigment"],
                    "选择概率": candidate["probability"],
                    "本次增加量": candidate["step_size"],
                    "预测ΔL": candidate["delta"]["L"],
                    "预测Δa": candidate["delta"]["a"],
                    "预测Δb": candidate["delta"]["b"],
                    "预测后CMC": candidate["cmc"],
                    "是否达到双条件": candidate["converged"],
                    "是否入选": candidate is selected,
                    "是否实际推进": candidate is selected and apply_candidate,
                    "连续CMC未改善轮数": no_improvement_rounds,
                })

            before = {axis: state[axis] for axis in LAB_AXES}
            before_cmc = current_cmc
            pigment = selected["pigment"]
            if apply_candidate:
                state = selected["state"]
                for axis in LAB_AXES:
                    state[axis] = selected["lab"][axis]
                cumulative[pigment] += selected["step_size"]
                after_cmc = selected["cmc"]
            else:
                after_cmc = current_cmc
            details.append({
                "测试表行号": excel_row,
                "颜色": state["颜色"],
                "轮次": step_number,
                "入选色浆": pigment,
                "色浆推荐概率": selected["probability"],
                "本次增加量": selected["step_size"] if apply_candidate else 0.0,
                "候选步长": selected["step_size"],
                "是否推进": apply_candidate,
                "连续CMC未改善轮数": no_improvement_rounds,
                "模拟后累计新增色浆量": sum(cumulative.values()),
                "模拟前L": before["L"],
                "模拟前a": before["a"],
                "模拟前b": before["b"],
                "预测ΔL": selected["delta"]["L"],
                "预测Δa": selected["delta"]["a"],
                "预测Δb": selected["delta"]["b"],
                "模拟后L": state["L"],
                "模拟后a": state["a"],
                "模拟后b": state["b"],
                "模拟前CMC": before_cmc,
                "模拟后CMC": after_cmc,
                "CMC是否变好": after_cmc < before_cmc - 1e-12,
                **{f"累计新增{item}": cumulative[item] for item in PIGMENTS},
            })

            if time.monotonic() >= deadline:
                stop_reason = "达到单条样本5分钟时间限制"
                break
            if selected["converged"]:
                stop_reason = "CMC和三轴Lab偏差均达标"
                break
            if no_improvement_rounds >= MAX_NO_IMPROVEMENT_ROUNDS:
                stop_reason = "连续3轮CMC未改善"
                break

        if (
            stop_reason == "达到最大循环次数"
            and step_number < MAX_STEPS
            and time.monotonic() >= deadline
        ):
            stop_reason = "达到单条样本5分钟时间限制"

    final_cmc = calculate_state_cmc(state, standard_lab)
    final_deviations = {
        axis: state[axis] - standard_lab[index]
        for index, axis in enumerate(LAB_AXES)
    }
    converged = has_converged(final_cmc, state, standard_lab)
    summary = {
        "测试表行号": excel_row,
        "颜色": state["颜色"],
        "是否收敛": converged,
        "结束原因": stop_reason,
        "循环次数": len(details),
        "初始CMC": initial_cmc,
        "最终CMC": final_cmc,
        "CMC是否变好": final_cmc < initial_cmc - 1e-12,
        "CMC停止阈值": CMC_THRESHOLD,
        "初始dL": initial_deviations["L"],
        "初始da": initial_deviations["a"],
        "初始db": initial_deviations["b"],
        "最终dL": final_deviations["L"],
        "最终da": final_deviations["a"],
        "最终db": final_deviations["b"],
        "最终L偏差绝对值": abs(final_deviations["L"]),
        "最终a偏差绝对值": abs(final_deviations["a"]),
        "最终b偏差绝对值": abs(final_deviations["b"]),
        "运行秒数": time.monotonic() - started_at,
        "Lab单轴偏差阈值": LAB_TOLERANCE,
        "每条样本时间上限秒": TIME_LIMIT_SECONDS,
        "累计新增色浆量": sum(cumulative.values()),
        **{f"累计新增{pigment}": cumulative[pigment] for pigment in PIGMENTS},
    }
    return summary, details, candidate_details


def format_workbook(writer):
    for worksheet in writer.sheets.values():
        worksheet.freeze_panes = "A2"
        if worksheet.max_row > 1 and worksheet.max_column > 0:
            worksheet.auto_filter.ref = worksheet.dimensions
        worksheet.sheet_view.showGridLines = False
        for column_cells in worksheet.columns:
            width = min(max(max(len(str(cell.value or "")) for cell in column_cells) + 2, 10), 30)
            worksheet.column_dimensions[column_cells[0].column_letter].width = width

