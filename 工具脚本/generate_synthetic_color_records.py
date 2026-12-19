from __future__ import annotations

import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from 算法.反馈闭环.cmc import calculate_cmc


SOURCE = ROOT / "数据" / "智能体闭环" / "YCR训练集1106.xlsx"
OUTPUT_DIR = ROOT / "输出" / "知识库PDF" / "LLM_Wiki_脱敏合成调色记录_40份"
PIGMENTS = ["红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄"]
TARGET = {"L": "L标准颜色", "a": "a标准颜色", "b": "b标准颜色"}
AXES = ("L", "a", "b")
CMC_LIMIT = 0.4
AXIS_LIMIT = 0.2


def cmc_value(row: dict[str, float], target: dict[str, float]) -> float:
    return float(calculate_cmc(tuple(row[k] for k in AXES), tuple(target[k] for k in AXES))["CMC"])


def deviations(row: dict[str, float], target: dict[str, float]) -> dict[str, float]:
    return {axis: row[axis] - target[axis] for axis in AXES}


def passed(cmc: float, dev: dict[str, float]) -> bool:
    return cmc < CMC_LIMIT and all(abs(value) < AXIS_LIMIT for value in dev.values())


def color_family(target: dict[str, float]) -> str:
    lightness = "高明度" if target["L"] >= 70 else "中明度" if target["L"] >= 45 else "低明度"
    if abs(target["a"]) < 1.2 and abs(target["b"]) < 1.2:
        hue = "中性灰"
    elif abs(target["a"]) >= abs(target["b"]):
        hue = "暖红向" if target["a"] > 0 else "冷绿向"
    else:
        hue = "暖黄向" if target["b"] > 0 else "冷蓝向"
    return lightness + hue


def bias_text(dev: dict[str, float]) -> str:
    phrases = []
    phrases.append(f"L轴{'偏高，样板偏亮' if dev['L'] > 0 else '偏低，样板偏暗'} {abs(dev['L']):.2f}")
    phrases.append(f"a轴{'偏红' if dev['a'] > 0 else '偏绿'} {abs(dev['a']):.2f}")
    phrases.append(f"b轴{'偏黄' if dev['b'] > 0 else '偏蓝'} {abs(dev['b']):.2f}")
    largest = max(AXES, key=lambda axis: abs(dev[axis]))
    return "；".join(phrases) + f"。当前最大问题是{largest}轴。"


def expected_reason(pigment: str, dev: dict[str, float]) -> str:
    reasons = {
        "红": "红色浆通常用于把a轴向红方向拉回",
        "绿": "绿色浆通常用于压低偏红，使a轴向绿方向移动",
        "黄": "黄色浆通常用于把b轴向黄方向拉回",
        "PG2黄": "PG2黄色浆用于补充黄向，同时需要观察其对明度的联动影响",
        "蓝": "蓝色浆通常用于压低偏黄，使b轴向蓝方向移动",
        "黑": "黑色浆主要用于压低明度，并可能同时降低综合色彩强度",
        "白": "白色浆主要用于提高明度，并稀释综合色彩强度",
        "银": "银色浆会影响明度和综合色相，需要用小步试加确认",
        "棕": "棕色浆可能同时影响明度、红黄方向，适合小步验证复合偏差",
        "紫": "紫色浆可能同时影响红蓝方向，适合用于修正复合色相偏差",
    }
    goal_axis = max(AXES, key=lambda axis: abs(dev[axis]))
    return f"{reasons[pigment]}。本轮以修正{goal_axis}轴最大偏差为主，并同步观察另外两轴。"


def observed_effect(before: dict[str, float], after: dict[str, float]) -> str:
    improved = [axis for axis in AXES if abs(after[axis]) < abs(before[axis]) - 1e-9]
    worsened = [axis for axis in AXES if abs(after[axis]) > abs(before[axis]) + 1e-9]
    parts = []
    if improved:
        parts.append("改善轴：" + "、".join(improved))
    if worsened:
        parts.append("需继续关注：" + "、".join(worsened))
    if not parts:
        return "三轴绝对偏差变化很小，需要结合CMC继续判断。"
    return "；".join(parts) + "。"


def build_cases() -> list[dict]:
    data = pd.read_excel(SOURCE, sheet_name="YCR")
    data.columns = data.columns.astype(str).str.strip()
    numeric = ["次数", *TARGET.values(), *AXES, *PIGMENTS]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[PIGMENTS] = data[PIGMENTS].fillna(0)
    data = data.dropna(subset=["日期", "颜色", "油漆批次号", "次数", *TARGET.values(), *AXES])

    eligible: dict[str, list[dict]] = defaultdict(list)
    for _, group in data.groupby(["日期", "颜色", "油漆批次号"], sort=False):
        group = group.sort_values("次数").reset_index(drop=True)
        transitions = []
        for idx in range(1, len(group)):
            before = group.iloc[idx - 1]
            after = group.iloc[idx]
            if int(after["次数"]) != int(before["次数"]) + 1:
                continue
            additions = {
                pigment: float(after[pigment] - before[pigment])
                for pigment in PIGMENTS
                if float(after[pigment] - before[pigment]) > 1e-9
            }
            if additions:
                transitions.append((idx - 1, idx, additions))
        if transitions:
            eligible[str(group.iloc[0]["颜色"])].append({"rows": group, "transitions": transitions})

    # Round-robin selection keeps the synthetic wiki from being dominated by WG/MG.
    selected = []
    colors_order = sorted(eligible, key=lambda c: (-len(eligible[c]), c))
    position = defaultdict(int)
    while len(selected) < 40:
        progressed = False
        for color in colors_order:
            if position[color] < len(eligible[color]):
                selected.append(eligible[color][position[color]])
                position[color] += 1
                progressed = True
                if len(selected) == 40:
                    break
        if not progressed:
            raise RuntimeError("可用脱敏案例不足40组")

    cases = []
    for case_no, item in enumerate(selected, start=1):
        rows = item["rows"]
        transitions = item["transitions"][:3]
        first_index = transitions[0][0]
        used_indices = [first_index] + [transition[1] for transition in transitions]
        # Apply a small deterministic joint shift so the case is not a verbatim copy.
        shift = {
            "L": ((case_no % 5) - 2) * 0.07,
            "a": ((case_no % 3) - 1) * 0.03,
            "b": ((case_no % 7) - 3) * 0.025,
        }
        source_target = {axis: float(rows.iloc[first_index][TARGET[axis]]) for axis in AXES}
        target = {axis: source_target[axis] + shift[axis] for axis in AXES}
        states = []
        for index in used_indices:
            state = {axis: float(rows.iloc[index][axis]) + shift[axis] for axis in AXES}
            dev = deviations(state, target)
            states.append({"lab": state, "dev": dev, "cmc": cmc_value(state, target)})

        steps = []
        for step_no, transition in enumerate(transitions, start=1):
            additions = {
                pigment: round(amount * (0.9 + (case_no % 5) * 0.05), 3)
                for pigment, amount in transition[2].items()
            }
            before_state = states[step_no - 1]
            after_state = states[step_no]
            main_pigment = max(additions, key=additions.get)
            steps.append({
                "number": step_no,
                "additions": additions,
                "reason": expected_reason(main_pigment, before_state["dev"]),
                "before": before_state,
                "after": after_state,
                "effect": observed_effect(before_state["dev"], after_state["dev"]),
            })
        cases.append({
            "id": f"SYN-{case_no:03d}",
            "family": color_family(target),
            "target": target,
            "initial": states[0],
            "steps": steps,
            "final": states[-1],
        })
    return cases


def styles():
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title_cn", parent=base["Title"], fontName="STSong-Light", fontSize=18,
                                leading=23, textColor=colors.HexColor("#17365D"), alignment=TA_CENTER),
        "subtitle": ParagraphStyle("subtitle_cn", parent=base["Normal"], fontName="STSong-Light", fontSize=8.5,
                                   leading=12, textColor=colors.HexColor("#666666"), alignment=TA_CENTER),
        "h2": ParagraphStyle("h2_cn", parent=base["Heading2"], fontName="STSong-Light", fontSize=11.5,
                             leading=15, textColor=colors.HexColor("#17365D"), spaceBefore=5, spaceAfter=4),
        "body": ParagraphStyle("body_cn", parent=base["BodyText"], fontName="STSong-Light", fontSize=9,
                               leading=14, textColor=colors.HexColor("#222222"), alignment=TA_LEFT),
        "small": ParagraphStyle("small_cn", parent=base["BodyText"], fontName="STSong-Light", fontSize=7.5,
                                leading=10.5, textColor=colors.HexColor("#555555")),
        "cell": ParagraphStyle("cell_cn", parent=base["BodyText"], fontName="STSong-Light", fontSize=8,
                               leading=10.5, textColor=colors.HexColor("#222222")),
    }


def lab_table(label: str, state: dict, st: dict) -> Table:
    dev = state["dev"]
    data = [
        [Paragraph(label, st["cell"]), "L", "a", "b", "CMC", "双条件"],
        ["数值", f"{state['lab']['L']:.2f}", f"{state['lab']['a']:.2f}", f"{state['lab']['b']:.2f}",
         f"{state['cmc']:.3f}", "达标" if passed(state["cmc"], dev) else "未达标"],
        ["目标偏差", f"{dev['L']:+.2f}", f"{dev['a']:+.2f}", f"{dev['b']:+.2f}", "阈值<0.4", "各轴|偏差|<0.2"],
    ]
    table = Table(data, colWidths=[30 * mm, 19 * mm, 19 * mm, 19 * mm, 22 * mm, 31 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F3F6F8")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AA7B0")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("STSong-Light", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(18 * mm, 11 * mm, "LLM Wiki - 脱敏合成案例，不代表真实生产指令")
    canvas.drawRightString(192 * mm, 11 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def generate_pdf(case: dict, output_path: Path, st: dict):
    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
        topMargin=15 * mm, bottomMargin=17 * mm,
        title=f"{case['id']} 脱敏合成调色记录",
        author="Synthetic Color Adjustment Wiki",
    )
    story = [
        Paragraph("喷油调色员工决策记录", st["title"]),
        Paragraph(f"案例编号：{case['id']} ｜ 色彩特征：{case['family']} ｜ 数据性质：脱敏合成", st["subtitle"]),
        Spacer(1, 5 * mm),
        Paragraph("一、目标与初始状态", st["h2"]),
        Paragraph(
            f"目标 Lab：L={case['target']['L']:.2f}，a={case['target']['a']:.2f}，b={case['target']['b']:.2f}。"
            f"判定标准为 CMC&lt;{CMC_LIMIT}，且 |dL|、|da|、|db| 均小于 {AXIS_LIMIT}。",
            st["body"],
        ),
        Spacer(1, 2 * mm),
        lab_table("加料前", case["initial"], st),
        Spacer(1, 2.5 * mm),
        Paragraph("员工判断：" + bias_text(case["initial"]["dev"]), st["body"]),
        Paragraph("处理原则：先围绕最大偏差轴小步调整，每次加料后重新测量Lab和CMC，达标即停止。", st["body"]),
    ]

    for step in case["steps"]:
        additions_text = "、".join(f"{pigment}+{amount:g} g" for pigment, amount in step["additions"].items())
        before = step["before"]
        after = step["after"]
        story.extend([
            Spacer(1, 2.5 * mm),
            Paragraph(f"二-{step['number']}、第{step['number']}次调整：{additions_text}", st["h2"]),
            Paragraph("决策原因：" + step["reason"], st["body"]),
            Spacer(1, 1.5 * mm),
            lab_table("调整后", after, st),
            Spacer(1, 1.5 * mm),
            Paragraph(
                f"结果复盘：CMC由 {before['cmc']:.3f} 变为 {after['cmc']:.3f}；"
                f"dL {before['dev']['L']:+.2f}→{after['dev']['L']:+.2f}，"
                f"da {before['dev']['a']:+.2f}→{after['dev']['a']:+.2f}，"
                f"db {before['dev']['b']:+.2f}→{after['dev']['b']:+.2f}。{step['effect']}",
                st["body"],
            ),
            Paragraph(
                "本轮结论：" + ("已达到双条件，停止继续加料。" if passed(after["cmc"], after["dev"])
                               else "尚未达到双条件，下一轮仍需依据最大剩余偏差小步调整。"),
                st["body"],
            ),
        ])

    final = case["final"]
    story.extend([
        Spacer(1, 3 * mm),
        Paragraph("三、案例总结", st["h2"]),
        Paragraph(
            f"最终 CMC={final['cmc']:.3f}，dL={final['dev']['L']:+.2f}，"
            f"da={final['dev']['a']:+.2f}，db={final['dev']['b']:+.2f}。"
            + ("案例达到双条件。" if passed(final["cmc"], final["dev"])
               else "案例未完全达标，保留为失败或未完成案例，用于训练Agent解释停止原因和下一步方向。"),
            st["body"],
        ),
    ])
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT_DIR.glob("*.pdf"):
        old.unlink()
    cases = build_cases()
    st = styles()
    for case in cases:
        path = OUTPUT_DIR / f"{case['id']}_脱敏合成调色记录.pdf"
        generate_pdf(case, path, st)
    print(f"generated={len(cases)}")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
