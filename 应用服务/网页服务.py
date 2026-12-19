"""Local-only HTTP application with persistent closed-loop tasks and XLSX exports."""

import argparse
import copy
import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .engine import PIGMENTS, ROOT, SUPPLIER_COLORS, NoImprovement, QuantitativeEngine, closed_loop, cmc, within_tolerance


LOGGER = logging.getLogger("color-workbench")
MAX_BODY = 1_000_000
TOTAL_EXCEL_NAME = "调色累计总记录.xlsx"
HISTORY_HEADERS = [
    "次数", "日期", "供应商", "颜色", "油漆批次", "温度", "湿度",
    "标准值L", "标准值a", "标准值b", "本轮实测L", "本轮实测a", "本轮实测b",
    "技术员CMC", "光泽", "膜厚μm", "目视", "方案来源",
    *[f"实际新增{p}(g)" for p in PIGMENTS], "结果", "时间",
]


def numeric(value, label, minimum=None, maximum=None):
    if isinstance(value, bool) or value is None or value == "":
        raise ValueError(f"请填写{label}。")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}必须是有效数值。") from error
    if not math.isfinite(result):
        raise ValueError(f"{label}必须是有限数值。")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label}不能小于 {minimum}。")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label}不能大于 {maximum}。")
    return result


def text(value, label, maximum=100):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请填写{label}。")
    value = value.strip()
    if len(value) > maximum:
        raise ValueError(f"{label}过长。")
    return value


def measurement(payload, label, actual=True):
    if not isinstance(payload, dict):
        raise ValueError(f"请填写{label}。")
    result = {
        "L": numeric(payload.get("L"), f"{label} L", 0, 100),
        "a": numeric(payload.get("a"), f"{label} a", -200, 200),
        "b": numeric(payload.get("b"), f"{label} b", -200, 200),
        "gloss": numeric(payload.get("gloss"), f"{label}光泽", 0),
        "film": numeric(payload.get("film"), f"{label}膜厚", 0.000001),
    }
    if actual:
        result["cmc"] = numeric(payload.get("cmc"), f"{label}人工 CMC", 0)
        visual = payload.get("visual")
        if visual not in ("OK", "NG"):
            raise ValueError(f"请选择{label}目视 OK 或 NG。")
        result["visual"] = visual
    return result


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def production_fields(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("job"), dict):
        raise ValueError("请填写基础生产信息。")
    raw_job = payload["job"]
    supplier = text(raw_job.get("supplier"), "供应商").upper()
    if supplier != "YCR":
        raise ValueError("当前项目只允许YCR。")
    color = text(raw_job.get("color"), "颜色代码").upper()
    job_date = text(raw_job.get("date"), "日期")
    try:
        date.fromisoformat(job_date)
    except ValueError as error:
        raise ValueError("日期格式应为 YYYY-MM-DD。") from error
    job = {
        "date": job_date, "supplier": supplier, "color": color,
        "batch": text(raw_job.get("batch"), "油漆批次"),
        "temperature": numeric(raw_job.get("temperature"), "温度", -50, 100),
        "humidity": numeric(raw_job.get("humidity"), "湿度", 0, 100),
    }
    return {
        "job": job,
        "standard": measurement(payload.get("standard"), "标准样品", actual=False),
        "initial": measurement(payload.get("initial"), "首件"),
    }


def inputs_editable(task):
    return not task.get("inputsLocked", False) and task["round"] == 1 and not task["history"] and task["status"] in (
        "awaiting_plan", "planned", "algorithm_failed",
    )


def history_rows(task):
    job = task["job"]
    for record in task["history"]:
        after = record["measurement"]
        yield [
            record["round"], *[job[key] for key in ("date", "supplier", "color", "batch", "temperature", "humidity")],
            *[task["standard"][axis] for axis in ("L", "a", "b")],
            *[after[axis] for axis in ("L", "a", "b")],
            after["cmc"], after["gloss"], after["film"], after["visual"],
            record["source"], *[record["amounts"][pigment] for pigment in PIGMENTS],
            record["result"], record["time"],
        ]


def workbook_bytes(task):
    workbook = Workbook()
    summary = workbook.active
    summary.title = "任务与最终方案"
    summary.append(["字段", "值"])
    job = task["job"]
    labels = {"date": "日期", "supplier": "供应商", "color": "颜色代码", "batch": "油漆批次",
              "temperature": "温度 °C", "humidity": "湿度 %RH"}
    for key, label in labels.items():
        summary.append([label, job[key]])
    summary.append(["任务编号", task["id"]])
    summary.append(["状态", {"awaiting_plan": "等待方案", "planned": "待确认方案", "technician_edit": "技术员编辑",
                           "ready": "待复测", "algorithm_failed": "失败", "success": "调色成功待确认", "finished": "已确认结束"}[task["status"]]])
    summary.append(["当前/最终调整次数", task["round"]])
    summary.append(["创建时间", task["createdAt"]])
    summary.append(["确认时间", task.get("finishedAt", "")])
    if "saveExcel" in task:
        summary.append(["归档保存本机Excel", "是" if task["saveExcel"] else "否（仅数据库，可手动导出）"])
    for name, values in [("标准", task["standard"]), ("首件", task["initial"]), ("最新实测", task["current"])]:
        for key, value in values.items():
            label = f"标准值{key}" if name == "标准" and key in ("L", "a", "b") else (
                f"{name} 技术员CMC" if key == "cmc" else f"{name} {key}"
            )
            summary.append([label, value])
    if task["history"]:
        summary.append(["最终方案来源", task["history"][-1]["source"]])
        summary.append(["最终判定", task["history"][-1]["result"]])
    for pigment in PIGMENTS:
        summary.append([f"累计新增{pigment} (g)", task["cumulative"][pigment]])
    for index, correction in enumerate(task.get("initialCorrections", []), 1):
        summary.append([f"首件更正{index} 时间", correction["time"]])
        summary.append([f"首件更正{index} 修改前", json.dumps(correction["before"], ensure_ascii=False)])
        summary.append([f"首件更正{index} 修改后", json.dumps(correction["after"], ensure_ascii=False)])
    for index, correction in enumerate(task.get("inputCorrections", []), 1):
        summary.append([f"录入更正{index} 时间", correction["time"]])
        summary.append([f"录入更正{index} 修改前", json.dumps(correction["before"], ensure_ascii=False)])
        summary.append([f"录入更正{index} 修改后", json.dumps(correction["after"], ensure_ascii=False)])
    history = workbook.create_sheet("调色过程记录")
    history.append(HISTORY_HEADERS)
    recommendations = workbook.create_sheet("AI方案审计")
    recommendations.append(["次数", "生成时间", "采纳状态", *[f"AI建议{p}(g)" for p in PIGMENTS], "模型说明",
                            "模型供应商", "模型类型", "模型文件与SHA256"])
    for row in history_rows(task):
        history.append(row)
    for plan in task["plans"]:
        identity = plan.get("modelIdentity", {})
        recommendations.append([
            plan["round"], plan["time"], plan["decision"],
            *[plan["amounts"][pigment] for pigment in PIGMENTS], plan.get("modelMode", ""),
            identity.get("supplier", ""), identity.get("kind", ""),
            json.dumps(identity.get("models", {}), ensure_ascii=False),
        ])
    for failure in task.get("algorithmFailures", []):
        recommendations.append([
            failure["round"], failure["time"], "失败",
            *[None for _ in PIGMENTS], f"限定 {failure['attempts']} 次候选循环内未找到有效改善用量。",
        ])
    summary.column_dimensions["B"].width = 55
    return serialize_workbook(workbook)


def total_workbook_bytes(tasks):
    workbook = Workbook()
    history = workbook.active
    history.title = "全部调色记录"
    history.append(["任务编号", *HISTORY_HEADERS])
    for task in tasks:
        if task.get("saveExcel") is False:
            continue
        for row in history_rows(task):
            history.append([task["id"], *row])
    return serialize_workbook(workbook)


def serialize_workbook(workbook):
    for sheet in workbook:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="087F68")
        for row in sheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, str):
                    # Treat technician input as literal text, never an Excel formula.
                    cell.data_type = "s"
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for column in sheet.columns:
            if sheet.column_dimensions[column[0].column_letter].width != 55:
                sheet.column_dimensions[column[0].column_letter].width = 20
    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


class TaskService:
    def __init__(self, data_dir, engine=None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "Excel记录").mkdir(exist_ok=True)
        self.db_path = self.data_dir / "tasks.sqlite3"
        self.lock = threading.RLock()
        self.engine = engine if engine is not None else QuantitativeEngine()
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def _load(self, connection, task_id):
        row = connection.execute("SELECT payload FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise LookupError("任务不存在，请重新创建任务。")
        return json.loads(row[0])

    def get(self, task_id):
        with self.lock, closing(sqlite3.connect(self.db_path)) as connection, connection:
            return self._load(connection, task_id)

    def _write_bytes(self, target, content):
        temporary = target.with_suffix(".tmp")
        try:
            temporary.write_bytes(content)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_excel(self, task):
        self._write_bytes(self.data_dir / "Excel记录" / f"{task['id']}.xlsx", workbook_bytes(task))

    def _all_tasks(self, connection):
        return [json.loads(row[0]) for row in connection.execute("SELECT payload FROM tasks ORDER BY id")]

    def _persist(self, connection, task):
        self._save(connection, task)
        total = total_workbook_bytes(self._all_tasks(connection))
        target = self.data_dir / "Excel记录" / f"{task['id']}.xlsx"
        total_target = self.data_dir / "Excel记录" / TOTAL_EXCEL_NAME
        previous = {path: path.read_bytes() if path.exists() else None for path in (target, total_target)}
        changed = []
        try:
            if task.get("saveExcel") is False:
                target.unlink(missing_ok=True)
            else:
                self._write_excel(task)
            changed.append(target)
            self._write_bytes(total_target, total)
            changed.append(total_target)
            connection.commit()
        except (OSError, sqlite3.Error):
            connection.rollback()
            for path in reversed(changed):
                if previous[path] is None:
                    path.unlink(missing_ok=True)
                else:
                    self._write_bytes(path, previous[path])
            raise

    def _save(self, connection, task):
        task["updatedAt"] = timestamp()
        connection.execute(
            "INSERT OR REPLACE INTO tasks(id,payload) VALUES (?,?)",
            (task["id"], json.dumps(task, ensure_ascii=False, allow_nan=False)),
        )

    def create(self, payload):
        fields = production_fields(payload)
        task = {
            "id": f"COLOR-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:12].upper()}",
            **fields, "current": copy.deepcopy(fields["initial"]),
            "round": 1, "status": "awaiting_plan", "history": [], "plans": [], "plan": None, "algorithmFailures": [],
            "actual": None, "source": "", "cumulative": dict.fromkeys(PIGMENTS, 0.0),
            "createdAt": timestamp(),
        }
        with self.lock, closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            self._persist(connection, task)
        return task

    def mutate(self, task_id, action, payload):
        if not isinstance(payload, dict):
            raise ValueError("请求内容必须是对象。")
        with self.lock, closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            task = self._load(connection, task_id)
            if task["status"] == "finished":
                raise ValueError("任务已确认结束，不能重复修改；可导出或新建任务。")
            if payload.get("round") != task["round"]:
                raise ValueError("页面轮次已过期，请刷新后操作。")
            if action == "inputs":
                if not inputs_editable(task):
                    raise ValueError("首次接受 AI 或选择技术员方案后，基础信息、标准和首件不可修改。")
                fields = production_fields(payload)
                before = {key: copy.deepcopy(task[key]) for key in fields}
                if fields == before:
                    return task
                if fields != before:
                    task.setdefault("inputCorrections", []).append({
                        "time": timestamp(), "before": before, "after": copy.deepcopy(fields),
                    })
                    if task["plan"]:
                        task["plans"][-1]["decision"] = "录入数据已更正，原建议作废"
                    task.update(**fields, current=copy.deepcopy(fields["initial"]),
                                status="awaiting_plan", plan=None, actual=None, source="")
            elif action == "initial":
                if not inputs_editable(task):
                    raise ValueError("首次接受 AI 或选择技术员方案后，首件不可修改。")
                initial = measurement(payload.get("measurement"), "首件")
                if initial == task["initial"]:
                    return task
                if initial != task["initial"]:
                    task.setdefault("initialCorrections", []).append({
                        "time": timestamp(), "before": copy.deepcopy(task["initial"]),
                        "after": copy.deepcopy(initial),
                    })
                    if task["plan"]:
                        task["plans"][-1]["decision"] = "首件已更正，原建议作废"
                    task.update(initial=initial, current=copy.deepcopy(initial),
                                status="awaiting_plan", plan=None, actual=None, source="")
            elif action == "plan":
                if task["status"] == "technician_edit":
                    task["inputsLocked"] = True
                if task["status"] == "success":
                    raise ValueError("已记录成功结果，请确认结果或新建任务。")
                if task["status"] == "ready":
                    raise ValueError("本轮执行方案已确认，请先完成复测，不能覆盖执行中的方案。")
                try:
                    plan = self.engine.recommend(task)
                except NoImprovement:
                    if task["plan"]:
                        task["plans"][-1]["decision"] = "后续计算失败，原建议不再执行"
                    task.setdefault("algorithmFailures", []).append({
                        "round": task["round"], "time": timestamp(),
                        "attempts": closed_loop.MAX_NO_IMPROVEMENT_ROUNDS, "result": "失败",
                    })
                    task.update(status="algorithm_failed", plan=None, actual=None, source="")
                    self._persist(connection, task)
                    return task
                if task["plan"]:
                    task["plans"][-1]["decision"] = "已被重新生成的方案替换"
                plan.update({"round": task["round"], "time": timestamp(), "decision": "待确认"})
                task["plan"] = plan
                task["plans"].append(copy.deepcopy(plan))
                task.update(status="planned", actual=None, source="")
            elif action == "reject":
                if task["status"] not in ("awaiting_plan", "planned", "technician_edit", "algorithm_failed"):
                    raise ValueError("当前轮次不可切换方案。")
                if task["plan"]:
                    task["plans"][-1]["decision"] = "不接受，改用技术员方案"
                task.update(status="technician_edit", actual=None, source="", inputsLocked=True)
            elif action == "decision":
                if task["status"] not in ("planned", "technician_edit", "awaiting_plan", "algorithm_failed"):
                    raise ValueError("当前轮次不可重复确认方案。")
                source = payload.get("source")
                if source == "AI":
                    if task["status"] != "planned" or not task["plan"]:
                        raise ValueError("请先生成并检查 AI 方案。")
                    amounts = task["plan"]["amounts"].copy()
                    task["plans"][-1]["decision"] = "接受 AI 方案"
                elif source == "技术员":
                    raw_amounts = payload.get("amounts")
                    if not isinstance(raw_amounts, dict) or set(raw_amounts) != set(PIGMENTS):
                        raise ValueError("请填写全部十种色浆的本轮新增量。")
                    amounts = {p: round(numeric(raw_amounts[p], f"{p}色浆用量", 0), 6) for p in PIGMENTS}
                    if task["plan"]:
                        task["plans"][-1]["decision"] = "技术员方案"
                else:
                    raise ValueError("方案来源必须为 AI 或技术员。")
                task.update(status="ready", actual=amounts, source=source, inputsLocked=True)
            elif action == "result":
                if task["status"] != "ready":
                    raise ValueError("请先确认本轮执行方案；已记录的轮次不能重复提交。")
                result = measurement(payload.get("measurement"), "本轮测量")
                success = payload.get("success")
                if not isinstance(success, bool):
                    raise ValueError("请选择成功或失败。")
                computed_cmc = cmc(result, task["standard"])
                if success and (
                    not within_tolerance(result, task["standard"])
                    or result["cmc"] >= 0.4 or result["visual"] != "OK"
                ):
                    raise ValueError(
                        f"成功需计算 CMC < 0.4、人工 CMC < 0.4、三轴绝对偏差均 < 0.2 且目视 OK；"
                        f"当前计算 CMC 为 {computed_cmc:.4f}。光泽和膜厚仍需技术员复核。"
                    )
                record = {
                    "round": task["round"], "before": task["current"].copy(), "measurement": result,
                    "beforeComputedCMC": cmc(task["current"], task["standard"]),
                    "computedCMC": computed_cmc, "amounts": task["actual"].copy(),
                    "source": task["source"], "aiPlan": copy.deepcopy(task["plan"]),
                    "result": "成功" if success else "失败", "time": timestamp(),
                }
                task["history"].append(record)
                for pigment in PIGMENTS:
                    total = task["cumulative"][pigment] + task["actual"][pigment]
                    if not math.isfinite(total):
                        raise ValueError("累计色浆量超出有效数值范围。")
                    task["cumulative"][pigment] = round(total, 6)
                task["current"] = result
                task.update(status="success" if success else "awaiting_plan", actual=None, source="", plan=None)
                if not success:
                    task["round"] += 1
            elif action == "finish":
                if task["status"] != "success":
                    raise ValueError("只有成功复测后才能确认结果。")
                save_excel = payload.get("saveExcel", True)
                if not isinstance(save_excel, bool):
                    raise ValueError("请选择是否保存本机 Excel。")
                task.update(status="finished", finishedAt=timestamp(), saveExcel=save_excel)
            else:
                raise LookupError("未知操作。")
            self._persist(connection, task)
            return task

    def export(self, task_id):
        with self.lock:
            return workbook_bytes(self.get(task_id))

    def export_total(self):
        with self.lock, closing(sqlite3.connect(self.db_path)) as connection:
            return total_workbook_bytes(self._all_tasks(connection))

    def refresh_excel_exports(self):
        with self.lock, closing(sqlite3.connect(self.db_path)) as connection:
            tasks = self._all_tasks(connection)
            for task in tasks:
                if task.get("saveExcel") is not False:
                    self._write_excel(task)
            self._write_bytes(self.data_dir / "Excel记录" / TOTAL_EXCEL_NAME, total_workbook_bytes(tasks))


class AgentChatService:
    """Lazy, session-scoped technician agents sharing one loaded YCR tool set."""

    def __init__(self):
        self._template = None
        self._agents = {}
        self._lock = threading.RLock()

    def _new_agent(self):
        from 智能体.调用.主智能体 import TechnicianAgent, create_agent
        if self._template is None:
            self._template = create_agent()
        base = self._template
        return TechnicianAgent(
            base.client, base.model_name, base.tools,
            max_llm_calls=base.max_llm_calls,
            max_tool_calls=base.max_tool_calls,
            monitor=base.monitor,
        )

    def ask(self, payload, task_service):
        if not isinstance(payload, dict):
            raise ValueError("Agent请求必须是对象。")
        question = text(payload.get("question"), "技术员问题", maximum=2000)
        session_id = str(payload.get("sessionId", "")).strip() or f"WEB-{uuid.uuid4().hex[:12].upper()}"
        if not re.fullmatch(r"[A-Za-z0-9_-]{4,80}", session_id):
            raise ValueError("Agent会话编号格式不正确。")
        with self._lock:
            agent = self._agents.get(session_id)
            if agent is None:
                if len(self._agents) >= 50:
                    self._agents.pop(next(iter(self._agents)))
                agent = self._agents[session_id] = self._new_agent()
            if payload.get("reset") is True:
                agent.reset()

            task_id = str(payload.get("taskId", "")).strip().upper()
            context = ""
            if task_id:
                task = task_service.get(task_id)
                formula = {
                    "color": task["job"]["color"],
                    "film_thickness": task["current"]["film"],
                    "current_lab": {axis: task["current"][axis] for axis in ("L", "a", "b")},
                    "target_lab": {axis: task["standard"][axis] for axis in ("L", "a", "b")},
                    "pigment_amounts": task["cumulative"],
                }
                context = "\n当前页面YCR任务上下文（以此作为formula参数）：" + json.dumps(formula, ensure_ascii=False)
            answer = agent.ask(question + context)
            return {"sessionId": session_id, "answer": answer, "trace": agent.last_run}


class Handler(BaseHTTPRequestHandler):
    service: TaskService
    agent_service: AgentChatService

    def log_message(self, fmt, *args):
        LOGGER.info("%s %s", self.address_string(), fmt % args)

    def send_bytes(self, status, data, content_type, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, value):
        self.send_bytes(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        try:
            path = urlsplit(self.path).path
            if path == "/api/config":
                self.send_json(200, {"supplierColors": SUPPLIER_COLORS, "pigments": PIGMENTS,
                                     "aiSuppliers": ["YCR"], "today": date.today().isoformat()})
                return
            if path == "/api/export-total":
                self.send_bytes(200, self.service.export_total(),
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                "color-history-total.xlsx")
                return
            match = re.fullmatch(r"/api/tasks/(COLOR-[A-Z0-9-]+)(/export)?", path)
            if match:
                task_id, export = match.groups()
                if export:
                    self.send_bytes(200, self.service.export(task_id),
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    f"{task_id}.xlsx")
                else:
                    self.send_json(200, self.service.get(task_id))
                return
            static_files = {"/": "index.html", "/index.html": "index.html", "/styles.css": "styles.css", "/app.js": "app.js"}
            if path not in static_files:
                raise LookupError("页面不存在。")
            filename = static_files[path]
            mime = {"html": "text/html", "css": "text/css", "js": "text/javascript"}[filename.split(".")[-1]]
            self.send_bytes(200, (ROOT / "网页界面" / filename).read_bytes(), mime + "; charset=utf-8")
        except LookupError as error:
            self.send_json(404, {"error": str(error)})
        except Exception:
            LOGGER.exception("读取请求失败")
            self.send_json(500, {"error": "读取失败，请查看启动窗口日志。"})

    def do_POST(self):
        try:
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("请求必须使用 application/json。")
            origin = self.headers.get("Origin")
            host = self.headers.get("Host")
            if origin and origin != f"http://{host}":
                raise ValueError("仅允许当前本机页面提交请求。")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("请求为空或超过 1 MB。")
            payload = json.loads(self.rfile.read(length))
            path = urlsplit(self.path).path
            if path == "/api/agent/chat":
                self.send_json(200, self.agent_service.ask(payload, self.service))
                return
            if path == "/api/tasks":
                self.send_json(201, self.service.create(payload))
                return
            match = re.fullmatch(r"/api/tasks/(COLOR-[A-Z0-9-]+)/(inputs|initial|plan|reject|decision|result|finish)", path)
            if not match:
                raise LookupError("接口不存在。")
            task_id, action = match.groups()
            task = self.service.mutate(task_id, action, payload)
            if action == "plan" and task["status"] == "algorithm_failed":
                self.send_json(422, {"error": "失败", "task": task})
            else:
                self.send_json(200, task)
        except (ValueError, TypeError, OverflowError) as error:
            LOGGER.warning("请求未通过验证：%s", error)
            self.send_json(422, {"error": str(error)})
        except LookupError as error:
            self.send_json(404, {"error": str(error)})
        except Exception:
            LOGGER.exception("提交请求失败")
            self.send_json(500, {"error": "操作失败，未报告成功。请检查启动窗口日志；若 Excel 正被打开，请关闭后重试。"})


def main():
    parser = argparse.ArgumentParser(description="AI 辅助调色本机工作台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "运行记录")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Handler.service = TaskService(args.data_dir)
    Handler.agent_service = AgentChatService()
    Handler.service.refresh_excel_exports()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    LOGGER.info("工作台：http://127.0.0.1:%s；数据库和 Excel：%s", args.port, args.data_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("已停止服务，任务保留在本地。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
