from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from 算法.反馈闭环 import closed_loop, workflow
from .wiki_retriever import WikiRetriever


PIGMENTS = closed_loop.PIGMENTS
LAB_AXES = closed_loop.LAB_AXES
CMC_THRESHOLD = closed_loop.CMC_THRESHOLD
LAB_TOLERANCE = closed_loop.LAB_TOLERANCE


FORMULA_SCHEMA = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "description": "颜色代码，例如DG或A9"},
        "film_thickness": {"type": "number", "exclusiveMinimum": 0},
        "current_lab": {
            "type": "object",
            "properties": {axis: {"type": "number"} for axis in LAB_AXES},
            "required": list(LAB_AXES),
            "additionalProperties": False,
        },
        "target_lab": {
            "type": "object",
            "properties": {axis: {"type": "number"} for axis in LAB_AXES},
            "required": list(LAB_AXES),
            "additionalProperties": False,
        },
        "pigment_amounts": {
            "type": "object",
            "properties": {pigment: {"type": "number", "minimum": 0} for pigment in PIGMENTS},
            "additionalProperties": False,
            "description": "当前10种色浆用量；没使用的色浆可省略，程序按0处理",
        },
    },
    "required": ["color", "film_thickness", "current_lab", "target_lab"],
    "additionalProperties": False,
}


ADJUSTMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "pigment": {"type": "string", "enum": PIGMENTS},
        "amount": {"type": "number", "exclusiveMinimum": 0},
    },
    "required": ["pigment", "amount"],
    "additionalProperties": False,
}


def _finite_number(value: Any, field: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field}必须是有限数值")
    return number


def _normalize_formula(formula: dict[str, Any]) -> tuple[dict[str, Any], tuple[float, float, float]]:
    if not isinstance(formula, dict):
        raise ValueError("formula必须是对象")
    current_lab = formula.get("current_lab") or {}
    target_lab = formula.get("target_lab") or {}
    color = str(formula.get("color", "")).strip()
    if not color:
        raise ValueError("缺少颜色代码")
    film_thickness = _finite_number(formula.get("film_thickness"), "film_thickness")
    if film_thickness <= 0:
        raise ValueError("film_thickness必须大于0")
    pigment_amounts = formula.get("pigment_amounts") or {}
    unknown = sorted(set(pigment_amounts) - set(PIGMENTS))
    if unknown:
        raise ValueError("存在非法色浆：" + "、".join(unknown))
    state = {
        "颜色": color,
        "膜厚": film_thickness,
        **{axis: _finite_number(current_lab.get(axis), f"current_lab.{axis}") for axis in LAB_AXES},
        **{
            pigment: _finite_number(pigment_amounts.get(pigment, 0.0), f"pigment_amounts.{pigment}")
            for pigment in PIGMENTS
        },
    }
    if any(state[pigment] < 0 for pigment in PIGMENTS):
        raise ValueError("当前色浆用量不能为负数")
    standard_lab = tuple(
        _finite_number(target_lab.get(axis), f"target_lab.{axis}")
        for axis in LAB_AXES
    )
    return state, standard_lab


def _public_formula(state: dict[str, Any], standard_lab: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "color": state["颜色"],
        "film_thickness": state["膜厚"],
        "current_lab": {axis: state[axis] for axis in LAB_AXES},
        "target_lab": dict(zip(LAB_AXES, standard_lab)),
        "pigment_amounts": {pigment: state[pigment] for pigment in PIGMENTS},
    }


def _diagnosis(state: dict[str, Any], standard_lab: tuple[float, float, float]) -> dict[str, Any]:
    cmc = closed_loop.calculate_state_cmc(state, standard_lab)
    deviations = {
        f"d{axis}": state[axis] - target
        for axis, target in zip(LAB_AXES, standard_lab)
    }
    bias = [
        "偏亮" if deviations["dL"] > 0 else "偏暗" if deviations["dL"] < 0 else "明度一致",
        "偏红" if deviations["da"] > 0 else "偏绿" if deviations["da"] < 0 else "红绿轴一致",
        "偏黄" if deviations["db"] > 0 else "偏蓝" if deviations["db"] < 0 else "黄蓝轴一致",
    ]
    largest_axis = max(LAB_AXES, key=lambda axis: abs(deviations[f"d{axis}"]))
    failed_conditions = []
    if not cmc < CMC_THRESHOLD:
        failed_conditions.append(f"CMC={cmc:.4f}不小于{CMC_THRESHOLD}")
    for axis in LAB_AXES:
        value = abs(deviations[f"d{axis}"])
        if not value < LAB_TOLERANCE:
            failed_conditions.append(f"|d{axis}|={value:.4f}不小于{LAB_TOLERANCE}")
    return {
        "cmc": cmc,
        "deviations": deviations,
        "bias": bias,
        "largest_deviation_axis": largest_axis,
        "passed": not failed_conditions,
        "failed_conditions": failed_conditions,
        "thresholds": {"cmc": CMC_THRESHOLD, "single_axis_absolute_deviation": LAB_TOLERANCE},
    }


class ColorAgentTools:
    def __init__(
        self,
        *,
        client: Any,
        model_name: str,
        skill_text: str,
        training: Any,
        pigment_steps: dict[str, float],
        delta_models: dict[str, Any],
        wiki_retriever: WikiRetriever,
        wiki_top_k: int = 5,
    ):
        self.client = client
        self.model_name = model_name
        self.skill_text = skill_text
        self.training = training
        self.pigment_steps = pigment_steps
        self.delta_models = delta_models
        self.wiki_retriever = wiki_retriever
        self.wiki_top_k = wiki_top_k
        self.max_step_multiplier = float(os.getenv("AGENT_MAX_STEP_MULTIPLIER", "4"))
        if self.max_step_multiplier <= 0:
            raise ValueError("AGENT_MAX_STEP_MULTIPLIER必须大于0")
        self.closed_loop_graph = workflow.build_graph(
            client,
            model_name,
            skill_text,
            training,
            pigment_steps,
            delta_models,
            wiki_retriever,
            wiki_top_k=wiki_top_k,
            feedback_enabled=True,
        )

    @classmethod
    def from_project(cls, client: Any, model_name: str, root: Path) -> "ColorAgentTools":
        training_path = workflow.configured_path("TRAINING_DATA_PATH", "./数据/智能体闭环/YCR训练集1106.xlsx")
        model_dir = workflow.configured_path("DELTA_MODEL_DIR", "./模型/智能体增量")
        skill_path = workflow.configured_path("SKILL_PATH", "./智能体/设计/喷油调色skill.md")
        wiki_dir = workflow.configured_path(
            "WIKI_DIR",
            "./输出/知识库PDF/LLM_Wiki_脱敏合成调色记录_40份",
        )
        training = workflow.load_training_data(training_path)
        return cls(
            client=client,
            model_name=model_name,
            skill_text=skill_path.read_text(encoding="utf-8") if skill_path.is_file() else "",
            training=training,
            pigment_steps=workflow.estimate_pigment_steps(training_path),
            delta_models=workflow.load_delta_models(model_dir),
            wiki_retriever=WikiRetriever.from_directory(wiki_dir),
            wiki_top_k=int(__import__("os").getenv("WIKI_TOP_K", "5")),
        )

    def check_formula(self, formula: dict[str, Any]) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        return {
            "tool": "check_formula",
            "formula": _public_formula(state, standard_lab),
            "diagnosis": _diagnosis(state, standard_lab),
        }

    def query_history(self, formula: dict[str, Any], limit: int = 5) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        limit = int(limit)
        if not 1 <= limit <= 12:
            raise ValueError("历史查询数量必须在1至12之间")
        cases = workflow.select_history(self.training, state)[:limit]
        wiki_cases = self.wiki_retriever.retrieve(
            state,
            standard_lab,
            closed_loop.calculate_state_cmc(state, standard_lab),
            top_k=min(limit, self.wiki_top_k),
        )
        return {
            "tool": "query_history",
            "diagnosis": _diagnosis(state, standard_lab),
            "excel_cases": cases,
            "wiki_cases": [
                {
                    "case_id": item.get("case_id"),
                    "similarity": item.get("similarity"),
                    "content": item.get("content", "")[:1200],
                }
                for item in wiki_cases
            ],
            "source_note": "Excel是企业历史；Wiki是脱敏合成案例，只能作为辅助经验。",
        }

    def _simulate(
        self,
        formula: dict[str, Any],
        adjustments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        if not adjustments:
            raise ValueError("至少需要一种色浆调整")
        if len(adjustments) > 3:
            raise ValueError("第一版最多同时调整3种色浆")
        normalized: dict[str, float] = {}
        for item in adjustments:
            pigment = str(item.get("pigment", "")).strip()
            if pigment not in PIGMENTS:
                raise ValueError(f"非法色浆：{pigment}")
            amount = _finite_number(item.get("amount"), f"{pigment}.amount")
            if amount <= 0:
                raise ValueError("增加量必须大于0")
            max_amount = self.pigment_steps[pigment] * self.max_step_multiplier
            if amount > max_amount + 1e-12:
                raise ValueError(
                    f"{pigment}单次增加量{amount:g}超过试算保护上限{max_amount:g}；"
                    "请缩小加量或由负责人调整AGENT_MAX_STEP_MULTIPLIER"
                )
            normalized[pigment] = normalized.get(pigment, 0.0) + amount

        before = _diagnosis(state, standard_lab)
        candidate = state.copy()
        for pigment, amount in normalized.items():
            candidate[pigment] += amount
        features = closed_loop.make_delta_features(candidate)
        predicted_delta = {
            axis: float(self.delta_models[axis].predict(features)[0])
            for axis in LAB_AXES
        }
        if not all(math.isfinite(value) for value in predicted_delta.values()):
            raise ValueError("增量模型返回非有限数值")
        for axis in LAB_AXES:
            candidate[axis] += predicted_delta[axis]
        after = _diagnosis(candidate, standard_lab)
        return {
            "tool": "simulate_adjustment",
            "mode": "simultaneous",
            "adjustments": [
                {"pigment": pigment, "amount": amount}
                for pigment, amount in normalized.items()
            ],
            "before": before,
            "predicted_delta": predicted_delta,
            "after": after,
            "cmc_change": after["cmc"] - before["cmc"],
            "improved": after["cmc"] < before["cmc"] - 1e-12,
            "next_formula": _public_formula(candidate, standard_lab),
            "warning": (
                "多色浆同时调整属于组合预测；若训练数据中多色同步变化较少，结果属于外推，不能归因给单一色浆。"
                if len(normalized) > 1 else
                "这是本地增量模型预测，不代表已经实际加料。"
            ),
            "safety_limit": {
                pigment: self.pigment_steps[pigment] * self.max_step_multiplier
                for pigment in normalized
            },
        }

    def simulate_adjustment(
        self,
        formula: dict[str, Any],
        adjustments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._simulate(formula, adjustments)

    def simulate_sequence(
        self,
        formula: dict[str, Any],
        steps: list[dict[str, Any]],
        stop_when_passed: bool = True,
    ) -> dict[str, Any]:
        if not steps:
            raise ValueError("顺序试算至少需要一步")
        if len(steps) > 3:
            raise ValueError("第一版顺序试算最多3步")
        current_formula = formula
        results = []
        stopped_early = False
        for index, step in enumerate(steps, start=1):
            result = self._simulate(current_formula, [step])
            results.append({
                "step": index,
                "pigment": step["pigment"],
                "amount": step["amount"],
                "before": result["before"],
                "predicted_delta": result["predicted_delta"],
                "after": result["after"],
                "improved": result["improved"],
            })
            current_formula = result["next_formula"]
            if stop_when_passed and result["after"]["passed"]:
                stopped_early = index < len(steps)
                break
        return {
            "tool": "simulate_sequence",
            "steps_executed": results,
            "stopped_early": stopped_early,
            "stop_reason": "达到双条件" if results[-1]["after"]["passed"] else "完成全部指定步骤",
            "unused_steps": steps[len(results):],
            "final_formula": current_formula,
            "final_diagnosis": results[-1]["after"],
            "warning": "顺序试算中的后一步建立在前一步预测Lab之上，误差可能逐步累积。",
        }

    def recommend_top3(self, formula: dict[str, Any]) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        current_cmc = closed_loop.calculate_state_cmc(state, standard_lab)
        history = workflow.select_history(self.training, state)
        wiki_cases = self.wiki_retriever.retrieve(
            state,
            standard_lab,
            current_cmc,
            top_k=self.wiki_top_k,
        )
        allowed_case_ids = {case["case_id"] for case in wiki_cases}
        payload = {
            "spray_painting_skill": self.skill_text[:12000],
            "current_state": {
                "color": state["颜色"],
                "film_thickness": state["膜厚"],
                "current_lab": {axis: state[axis] for axis in LAB_AXES},
                "target_lab": dict(zip(LAB_AXES, standard_lab)),
                "current_cmc": current_cmc,
                "pigment_amounts": {pigment: state[pigment] for pigment in PIGMENTS},
            },
            "allowed_pigments": PIGMENTS,
            "similar_ycr_history": history,
            "similar_wiki_cases": wiki_cases,
        }
        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是喷油调色Top3候选排序器。Skill是规则，YCR是内部数据，Wiki是脱敏合成经验。"
                        "Wiki只能辅助排序，不能照抄加量或视为真实生产事实。只从allowed_pigments选3种。"
                        '返回JSON：{"top3_pigments":["色浆1","色浆2","色浆3"],'
                        '"referenced_wiki_cases":["SYN-001"],"summary":"依据"}。'
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
            ],
        )
        pigments, summary, case_ids = workflow.parse_top3(
            response.choices[0].message.content or "",
            allowed_case_ids,
        )
        return {
            "tool": "recommend_top3",
            "diagnosis": _diagnosis(state, standard_lab),
            "top3_pigments": pigments,
            "summary": summary,
            "referenced_wiki_cases": case_ids,
            "retrieved_wiki_cases": [
                {"case_id": case["case_id"], "similarity": case["similarity"]}
                for case in wiki_cases
            ],
            "warning": "Top3只是待试算候选，不是现场加料方案。",
        }

    def explain_recommendation(
        self,
        formula: dict[str, Any],
        pigments: list[str],
    ) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        if not pigments or len(pigments) > 3:
            raise ValueError("需要提供1至3种待解释色浆")
        diagnosis = _diagnosis(state, standard_lab)
        wiki_cases = self.wiki_retriever.retrieve(
            state,
            standard_lab,
            diagnosis["cmc"],
            top_k=self.wiki_top_k,
        )
        evidence = []
        for pigment in pigments:
            if pigment not in PIGMENTS:
                raise ValueError(f"非法色浆：{pigment}")
            step = closed_loop.adaptive_step_size(
                self.pigment_steps[pigment],
                diagnosis["cmc"],
                state,
                standard_lab,
                0,
            )
            trial = self._simulate(formula, [{"pigment": pigment, "amount": step}])
            evidence.append({
                "pigment": pigment,
                "trial_amount": step,
                "predicted_cmc": trial["after"]["cmc"],
                "cmc_change": trial["cmc_change"],
                "predicted_deviations": trial["after"]["deviations"],
                "improved": trial["improved"],
                "passed": trial["after"]["passed"],
            })
        return {
            "tool": "explain_recommendation",
            "current_diagnosis": diagnosis,
            "model_trial_evidence": evidence,
            "wiki_case_ids": [case["case_id"] for case in wiki_cases],
            "evidence_priority": ["本次本地模型试算", "企业Excel历史", "脱敏合成Wiki"],
            "warning": "说明应基于试算事实，不得仅凭互补色常识，也不得把Wiki案例说成真实员工记录。",
        }

    def run_closed_loop(self, formula: dict[str, Any]) -> dict[str, Any]:
        state, standard_lab = _normalize_formula(formula)
        initial = {
            "current": state,
            "standard_lab": standard_lab,
            "current_cmc": closed_loop.calculate_state_cmc(state, standard_lab),
            "iteration": 0,
            "no_improvement_rounds": 0,
            "status": "running",
            "trace": [],
        }
        result = self.closed_loop_graph.invoke(
            initial,
            config={"recursion_limit": workflow.GRAPH_RECURSION_LIMIT},
        )
        current = result["current"]
        trace = []
        for entry in result.get("trace", []):
            candidates = json.loads(entry.get("候选对比", "[]"))
            trace.append({
                "iteration": entry["轮次"],
                "top3_pigments": str(entry.get("Top3色浆", "")).split("、"),
                "referenced_wiki_cases": str(entry.get("引用Wiki案例", "")).split("、") if entry.get("引用Wiki案例") else [],
                "summary": entry.get("LLM依据", ""),
                "base_cmc": entry.get("当前CMC"),
                "candidates": candidates,
                "applied": bool(entry.get("是否推进")),
                "selected_pigment": entry.get("入选色浆") or None,
                "no_improvement_rounds": entry.get("连续CMC未改善轮数", 0),
            })
        return {
            "tool": "run_closed_loop",
            "status": result.get("status"),
            "iterations": result.get("iteration", 0),
            "initial_cmc": initial["current_cmc"],
            "final_diagnosis": _diagnosis(current, standard_lab),
            "final_formula": _public_formula(current, standard_lab),
            "trace": trace,
            "warning": "这是模型闭环试算结果，不代表现场已经执行加料。",
        }

    def explain_failure(self, closed_loop_result: dict[str, Any]) -> dict[str, Any]:
        status = str(closed_loop_result.get("status", ""))
        trace = closed_loop_result.get("trace") or []
        if status == "success":
            return {
                "tool": "explain_failure",
                "is_failure": False,
                "explanation": "该闭环结果已经成功，不属于失败案例。",
            }
        if not trace:
            raise ValueError("缺少闭环trace，无法解释失败")
        last = trace[-1]
        candidates = last.get("candidates") or []
        non_improving = [
            item.get("pigment")
            for item in candidates
            if float(item.get("cmc_change", 0.0)) >= 0
        ]
        final_diagnosis = closed_loop_result.get("final_diagnosis") or {}
        return {
            "tool": "explain_failure",
            "is_failure": True,
            "status": status,
            "iterations": closed_loop_result.get("iterations"),
            "last_top3": last.get("top3_pigments", []),
            "non_improving_candidates": non_improving,
            "consecutive_no_improvement_rounds": last.get("no_improvement_rounds", 0),
            "remaining_failed_conditions": final_diagnosis.get("failed_conditions", []),
            "remaining_largest_axis": final_diagnosis.get("largest_deviation_axis"),
            "stop_explanation": (
                "连续无改善达到停止上限，程序为避免无效循环而停止。"
                if status == "no_improvement" else
                "达到最大循环次数仍未同时满足CMC和三轴条件。"
                if status == "max_iterations" else
                "闭环因系统或模型错误停止。"
            ),
            "last_round": last,
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "check_formula": self.check_formula,
            "recommend_top3": self.recommend_top3,
            "simulate_adjustment": self.simulate_adjustment,
            "simulate_sequence": self.simulate_sequence,
            "explain_recommendation": self.explain_recommendation,
            "run_closed_loop": self.run_closed_loop,
            "explain_failure": self.explain_failure,
            "query_history": self.query_history,
        }
        if name not in handlers:
            raise ValueError(f"未知工具：{name}")
        return handlers[name](**arguments)


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "query_history",
            "description": "查询与当前颜色和Lab最相似的企业Excel历史及脱敏Wiki案例。用于回答以前怎么调、有没有相似记录、历史依据是什么。",
            "parameters": {
                "type": "object",
                "properties": {
                    "formula": FORMULA_SCHEMA,
                    "limit": {"type": "integer", "minimum": 1, "maximum": 12, "default": 5},
                },
                "required": ["formula"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_formula",
            "description": "计算当前CMC、dL/da/db、偏色方向、最大偏差轴及双条件是否达标。凡是询问当前偏什么、是否达标、哪里有问题，应先调用。",
            "parameters": {"type": "object", "properties": {"formula": FORMULA_SCHEMA}, "required": ["formula"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_top3",
            "description": "结合Skill、Excel历史和LLM Wiki推荐恰好3种待试算色浆。只推荐候选，不给加量。",
            "parameters": {"type": "object", "properties": {"formula": FORMULA_SCHEMA}, "required": ["formula"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_adjustment",
            "description": "试算明确指定的1至3种色浆及加量。可处理单色或多色同时加入。用户未给每种加量时不要调用，应先询问。",
            "parameters": {
                "type": "object",
                "properties": {
                    "formula": FORMULA_SCHEMA,
                    "adjustments": {"type": "array", "items": ADJUSTMENT_SCHEMA, "minItems": 1, "maxItems": 3},
                },
                "required": ["formula", "adjustments"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_sequence",
            "description": "按指定顺序逐步试算最多3次加料；每步重新预测，默认达到双条件后提前停止。用户没给顺序或加量时先询问。",
            "parameters": {
                "type": "object",
                "properties": {
                    "formula": FORMULA_SCHEMA,
                    "steps": {"type": "array", "items": ADJUSTMENT_SCHEMA, "minItems": 1, "maxItems": 3},
                    "stop_when_passed": {"type": "boolean", "default": True},
                },
                "required": ["formula", "steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_recommendation",
            "description": "解释为什么推荐1至3种色浆；用当前偏差、本地模型标准步长试算和Wiki案例提供证据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "formula": FORMULA_SCHEMA,
                    "pigments": {"type": "array", "items": {"type": "string", "enum": PIGMENTS}, "minItems": 1, "maxItems": 3},
                },
                "required": ["formula", "pigments"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_closed_loop",
            "description": "运行现有反馈式完整闭环，最多10轮、连续3轮无改善停止。仅在用户明确要求自动完整调色时调用。",
            "parameters": {"type": "object", "properties": {"formula": FORMULA_SCHEMA}, "required": ["formula"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_failure",
            "description": "读取run_closed_loop返回的结构化结果，解释失败候选、剩余不合格条件及停止原因。",
            "parameters": {
                "type": "object",
                "properties": {"closed_loop_result": {"type": "object"}},
                "required": ["closed_loop_result"],
            },
        },
    },
]
