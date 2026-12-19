"""YCR离线闭环模拟；只读取YCR模型。"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from 应用服务.model_layout import ModelSet, load_models, validate_step_data, known_colors
import 闭环算法 as shared


MODEL_SET = ModelSet("YCR")
TEST_DATA_PATH = MODEL_SET.data_dir / "YCR闭环测试数据.xlsx"
OUTPUT_PATH = MODEL_SET.report_dir / "YCR闭环模拟测试结果.xlsx"


def main():
    classifiers, regressors = load_models(MODEL_SET)
    validate_step_data(MODEL_SET)
    steps = shared.estimate_pigment_steps(MODEL_SET.delta_data, sheet_name="YCR")
    data = shared.load_test_table(TEST_DATA_PATH, "Sheet1")
    if "具体的油漆供货商" in data and not data["具体的油漆供货商"].astype(str).str.strip().eq("YCR").all():
        raise ValueError("YCR 模拟输入混入其他供应商。")
    if not data["颜色"].isin(known_colors(classifiers, regressors)).all():
        raise ValueError("YCR 离线已知模型测试含未覆盖的颜色，请使用网页中明确标识的 YCR 通用模型。")
    summaries, details, candidates = [], [], []
    for index, row in data.iterrows():
        summary, row_details, row_candidates = shared.simulate_row(row, index + 2, classifiers, regressors, steps)
        metadata = {"供应商": "YCR", "模型来源": "YCR已知颜色模型", "性质": "模型模拟，非实测"}
        summaries.append({**metadata, **summary, "结果": "模拟收敛" if summary["是否收敛"] else "失败"})
        details.extend({**metadata, **item} for item in row_details)
        candidates.extend({**metadata, **item} for item in row_candidates)
        print(f"YCR {index + 1}/{len(data)}：{summary['颜色']}，{summary['结束原因']}", flush=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        pd.DataFrame(summaries).to_excel(writer, sheet_name="模拟汇总", index=False)
        pd.DataFrame(details).to_excel(writer, sheet_name="逐轮明细", index=False)
        pd.DataFrame(candidates).to_excel(writer, sheet_name="Top3候选对比", index=False)
        shared.format_workbook(writer)
    print(f"YCR 模拟结果：{OUTPUT_PATH}；模拟收敛不是生产成功率。", flush=True)


if __name__ == "__main__":
    main()
