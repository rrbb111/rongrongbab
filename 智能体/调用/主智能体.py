from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .agent_tools import ColorAgentTools, TOOL_DEFINITIONS
from .agent_monitor import AgentMonitor, Timer


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)

MAX_LLM_CALLS = int(os.getenv("AGENT_MAX_LLM_CALLS", "5"))
MAX_TOOL_CALLS = int(os.getenv("AGENT_MAX_TOOL_CALLS", "10"))


SYSTEM_PROMPT = """你是面向喷油调色技术员的主Agent。你负责理解问题、澄清缺失参数、选择工具、读取工具结果并形成最终回答。

必须遵守：
1. 所有CMC、Lab偏差、预测Lab、是否达标和加量效果都必须来自工具，禁止心算或编造。
2. 用户只问当前偏色或是否达标时，先调用check_formula。
3. 用户问应该考虑哪些色浆时，调用recommend_top3；Top3只是候选，不是最终加料方案。
4. 用户明确给出色浆和加量时，调用simulate_adjustment。若给出多种色浆但没说加量，先询问每种加多少，不得猜测。
5. 用户明确说“先…再…”时调用simulate_sequence；没说顺序时，先确认同时加入还是依次加入。顺序试算默认达标后提前停止。
6. 用户询问为什么推荐某色浆时，调用explain_recommendation，用本地模型证据解释。
7. 只有用户明确要求自动完整调色时才调用run_closed_loop。闭环失败后可继续调用explain_failure。
8. 不使用网络搜索。Excel是真实内部历史，Wiki是脱敏合成案例，二者不得混称。
9. 所有试算均未真实执行。回答中应提醒现场技术员确认，不能描述成“已经加料”。
10. 如果颜色、膜厚、当前Lab、目标Lab缺失，先用一句清晰问题向用户索取；当前色浆用量未提供时可按0处理，但必须明确说明。
11. 当前工具只支持增加色浆，不支持减少、抽取或替换已有色浆。不得把“减某色浆”作为可执行建议；只能说明这是理论方向且当前系统无法试算。
12. 不能仅根据偏红、偏黄等方向自行推荐下一种色浆。凡是要给出新的具体色浆名称，必须先调用recommend_top3；凡是要给出具体克数，必须来自用户明确指定或试算工具结果。
13. 用户问以前怎么调、相似记录或历史依据时调用query_history，并明确区分企业Excel历史与脱敏合成Wiki。

最终回答尽量使用：当前判断、工具结果、建议、风险与下一步。不要展示隐藏推理过程。"""


class TechnicianAgent:
    def __init__(
        self,
        client: OpenAI,
        model_name: str,
        tools: ColorAgentTools,
        *,
        max_llm_calls: int = MAX_LLM_CALLS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        monitor: AgentMonitor | None = None,
    ):
        self.client = client
        self.model_name = model_name
        self.tools = tools
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.monitor = monitor
        self.session_id = AgentMonitor.new_id("session")
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.last_run: dict[str, Any] = {"llm_calls": 0, "tool_calls": []}

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_run = {"llm_calls": 0, "tool_calls": []}
        self.session_id = AgentMonitor.new_id("session")

    def ask(self, user_text: str) -> str:
        if not user_text.strip():
            raise ValueError("问题不能为空")
        question = user_text.strip()
        self.messages.append({"role": "user", "content": question})
        run_id = AgentMonitor.new_id("run")
        run_started = time.perf_counter()
        if self.monitor:
            self.monitor.write("run_started", session_id=self.session_id, run_id=run_id, question=question)
        llm_calls = 0
        tool_calls = 0
        self.last_run = {"llm_calls": 0, "tool_calls": []}

        while llm_calls < self.max_llm_calls:
            llm_calls += 1
            self.last_run["llm_calls"] = llm_calls
            try:
                with Timer() as llm_timer:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        temperature=0,
                        messages=self.messages,
                        tools=TOOL_DEFINITIONS,
                        tool_choice="auto",
                    )
            except Exception as error:
                if self.monitor:
                    self.monitor.write(
                        "llm_call", session_id=self.session_id, run_id=run_id,
                        call_index=llm_calls, model=self.model_name,
                        latency_seconds=round(time.perf_counter()-run_started, 4),
                        input_tokens=0, cached_input_tokens=0, output_tokens=0,
                        estimated_cost=None, status="error", error=str(error),
                    )
                    self.monitor.write(
                        "run_finished", session_id=self.session_id, run_id=run_id,
                        status="error", latency_seconds=round(time.perf_counter()-run_started, 4),
                        llm_calls=llm_calls, tool_calls=tool_calls, error=str(error),
                    )
                raise
            usage = getattr(response, "usage", None)
            input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            cached_tokens = 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
            if self.monitor:
                self.monitor.write(
                    "llm_call", session_id=self.session_id, run_id=run_id,
                    call_index=llm_calls, model=self.model_name,
                    latency_seconds=llm_timer.seconds, input_tokens=input_tokens,
                    cached_input_tokens=cached_tokens, output_tokens=output_tokens,
                    estimated_cost=self.monitor.estimated_cost(input_tokens, output_tokens),
                    status="success",
                )
            assistant = response.choices[0].message
            assistant_payload = assistant.model_dump(exclude_none=True)
            self.messages.append(assistant_payload)

            requested_tools = assistant.tool_calls or []
            if not requested_tools:
                answer = assistant.content or "当前没有生成可用回答。"
                if self.monitor:
                    self.monitor.write(
                        "run_finished", session_id=self.session_id, run_id=run_id,
                        status="completed", latency_seconds=round(time.perf_counter()-run_started, 4),
                        llm_calls=llm_calls, tool_calls=tool_calls, answer=answer,
                    )
                return answer

            if tool_calls + len(requested_tools) > self.max_tool_calls:
                answer = (
                    f"本次问题需要的工具调用超过安全上限{self.max_tool_calls}次，已停止。"
                    "请缩小问题范围或明确指定一种试算方案。"
                )
                if self.monitor:
                    self.monitor.write(
                        "run_finished", session_id=self.session_id, run_id=run_id,
                        status="tool_limit", latency_seconds=round(time.perf_counter()-run_started, 4),
                        llm_calls=llm_calls, tool_calls=tool_calls, answer=answer,
                    )
                return answer

            for call in requested_tools:
                tool_calls += 1
                name = call.function.name
                call_record = {"name": name, "ok": False}
                tool_started = time.perf_counter()
                arguments: dict[str, Any] = {}
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                    result = self.tools.execute(name, arguments)
                    tool_content = json.dumps(
                        {"ok": True, "result": result},
                        ensure_ascii=False,
                        default=str,
                    )
                    call_record["ok"] = True
                except Exception as error:
                    tool_content = json.dumps(
                        {
                            "ok": False,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        },
                        ensure_ascii=False,
                    )
                    call_record["error"] = str(error)
                if self.monitor:
                    self.monitor.write(
                        "tool_call", session_id=self.session_id, run_id=run_id,
                        call_index=tool_calls, tool=name, ok=call_record["ok"],
                        latency_seconds=round(time.perf_counter()-tool_started, 4),
                        arguments=arguments, error=call_record.get("error"),
                    )
                self.last_run["tool_calls"].append(call_record)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": tool_content,
                })

        answer = (
            f"达到单次问题最多{self.max_llm_calls}次DeepSeek调用的安全上限，已停止继续推理。"
            "已完成的工具结果仍保留在当前对话中，可以缩小问题后继续。"
        )
        if self.monitor:
            self.monitor.write(
                "run_finished", session_id=self.session_id, run_id=run_id,
                status="llm_limit", latency_seconds=round(time.perf_counter()-run_started, 4),
                llm_calls=llm_calls, tool_calls=tool_calls, answer=answer,
            )
        return answer


def create_agent() -> TechnicianAgent:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("OPENAI_MODEL", "").strip()
    if not api_key or not model_name:
        raise ValueError("请在.env中配置OPENAI_API_KEY和OPENAI_MODEL")
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "0"))
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        timeout=timeout,
        max_retries=max_retries,
    )
    tools = ColorAgentTools.from_project(client, model_name, ROOT)
    log_path = Path(os.getenv("AGENT_LOG_PATH", "./输出/智能体日志/events.jsonl"))
    if not log_path.is_absolute():
        log_path = (ROOT / log_path).resolve()
    monitor = AgentMonitor(log_path)
    return TechnicianAgent(client, model_name, tools, monitor=monitor)


def main() -> None:
    parser = argparse.ArgumentParser(description="喷油调色技术员问答主Agent")
    parser.add_argument("--once", help="只执行一个问题后退出")
    args = parser.parse_args()
    agent = create_agent()
    print("技术员问答主Agent已启动。输入 exit 退出，输入 reset 清空当前对话。", flush=True)
    if args.once:
        print(agent.ask(args.once))
        return
    while True:
        try:
            text = input("\n技术员> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return
        if text.lower() in {"exit", "quit", "退出"}:
            print("已退出。")
            return
        if text.lower() in {"reset", "重置"}:
            agent.reset()
            print("已清空当前对话。")
            continue
        if not text:
            continue
        try:
            print("\nAgent> " + agent.ask(text))
        except Exception as error:
            print(f"\nAgent错误：{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
