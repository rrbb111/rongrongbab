from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到Agent日志：{path}")
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"日志第{number}行不是有效JSON") from error
    return pd.json_normalize(records)


def export_report(log_path: Path, output_path: Path) -> None:
    events = load_events(log_path)
    runs = events[events["event"] == "run_finished"].copy()
    calls = events[events["event"] == "llm_call"].copy()
    tools = events[events["event"] == "tool_call"].copy()

    summary = pd.DataFrame([{
        "问答次数": len(runs),
        "完成次数": int((runs.get("status", pd.Series(dtype=str)) == "completed").sum()),
        "超限停止次数": int(runs.get("status", pd.Series(dtype=str)).astype(str).str.contains("limit").sum()),
        "LLM调用次数": len(calls),
        "工具调用次数": len(tools),
        "工具成功率": round(float(tools.get("ok", pd.Series(dtype=bool)).mean()), 4) if len(tools) else None,
        "平均问答耗时秒": round(float(runs.get("latency_seconds", pd.Series(dtype=float)).mean()), 4) if len(runs) else None,
        "P95问答耗时秒": round(float(runs.get("latency_seconds", pd.Series(dtype=float)).quantile(.95)), 4) if len(runs) else None,
        "输入Token": int(calls.get("input_tokens", pd.Series(dtype=float)).fillna(0).sum()),
        "输出Token": int(calls.get("output_tokens", pd.Series(dtype=float)).fillna(0).sum()),
        "估算费用": round(float(calls.get("estimated_cost", pd.Series(dtype=float)).fillna(0).sum()), 6),
    }])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="评测汇总", index=False)
        runs.to_excel(writer, sheet_name="每次问答", index=False)
        calls.to_excel(writer, sheet_name="LLM调用", index=False)
        tools.to_excel(writer, sheet_name="工具调用", index=False)
        events.to_excel(writer, sheet_name="全部事件", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="导出技术员主Agent监控评测报告")
    parser.add_argument("--log", default="输出/智能体日志/events.jsonl")
    parser.add_argument("--output", default="输出/技术员主Agent监控评测.xlsx")
    args = parser.parse_args()
    export_report(Path(args.log), Path(args.output))
    print(f"已输出：{Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
