# 技术员问答主Agent说明

## 目标

技术员使用自然语言提问，DeepSeek主Agent负责识别意图、补问缺失参数、选择工具并解释工具结果。所有 Lab、CMC、预测和达标结论由 Python 与本地模型计算。

## 逻辑图

```mermaid
flowchart TD
    U[技术员自然语言问题] --> A[DeepSeek主Agent]
    A --> Q{参数是否完整}
    Q -- 否 --> C[追问颜色、膜厚、当前Lab、目标Lab、加量或顺序]
    C --> U
    Q -- 是 --> I{识别问题意图}

    I --> T1[check_formula<br/>当前偏色与达标检查]
    I --> T2[recommend_top3<br/>推荐3种候选色浆]
    I --> T3[simulate_adjustment<br/>单色或多色同时试算]
    I --> T4[simulate_sequence<br/>按顺序逐步试算]
    I --> T5[explain_recommendation<br/>解释推荐原因]
    I --> T6[run_closed_loop<br/>完整反馈闭环]
    I --> T7[explain_failure<br/>解释失败与停止原因]
    I --> T8[query_history<br/>查询企业历史与Wiki]

    T1 --> P[Python确定性计算]
    T3 --> M[本地Lab增量模型]
    T4 --> M
    T5 --> M
    T6 --> W[现有LangGraph闭环]
    T7 --> R[闭环trace]
    T8 --> E
    T8 --> K

    T2 --> S[喷油调色Skill]
    T2 --> E[Excel相似历史]
    T2 --> K[LLM Wiki Top5]
    W --> S
    W --> E
    W --> K
    W --> M

    P --> A
    M --> A
    R --> A
    S --> A
    E --> A
    K --> A
    A --> B[技术员回答<br/>当前判断、工具结果、建议、风险]
```

## 已实现工具

### 第一阶段

1. `check_formula`：计算CMC、dL、da、db、偏色方向、最大偏差轴和达标状态。
2. `recommend_top3`：结合Skill、Excel历史和LLM Wiki推荐Top3候选。
3. `simulate_adjustment`：试算1至3种色浆同时加入；必须由技术员给出每种加量。
4. `explain_recommendation`：以本地模型标准步长试算作为推荐解释证据。

### 第二阶段

5. `simulate_sequence`：最多3步顺序试算，每步重新预测，达到双条件时可提前停止。
6. `run_closed_loop`：调用当前反馈式LangGraph闭环，最多10轮、连续3轮无改善停止。
7. `explain_failure`：读取闭环trace，解释失败候选、剩余偏差和停止原因。

### 第三阶段：历史查询、监控与评测

8. `query_history`：查询最相似的企业Excel历史和脱敏合成Wiki，回答“以前怎么调、有没有相似记录”。
9. 每次问答生成 `session_id` 和 `run_id`，本地记录LLM调用、工具调用、Token、缓存Token、耗时、错误和停止原因。
10. `export_agent_report.py` 将JSONL日志导出为Excel，包含评测汇总、每次问答、LLM调用、工具调用和全部事件五张表。
11. 费用按 `.env` 中配置的供应商实际百万Token单价估算；价格为0时不猜测费用。

## 启动

```bash
python agent.py
```

只执行一个问题：

```bash
python agent.py --once "颜色DG，膜厚17，当前Lab为L52.3、a1.2、b2.1，目标Lab为L52.5、a0.9、b1.5。请问现在偏什么？"
```

## 技术员提问示例

- `现在偏什么颜色，是否达标？`
- `根据Skill和Wiki推荐Top3色浆。`
- `加0.2克蓝会怎么样？`
- `蓝0.2克和白0.5克同时加能否达标？`
- `先加蓝0.2克，再加白0.5克；达标就停止。`
- `为什么推荐蓝色浆？`
- `帮我运行完整闭环。`
- `为什么完整闭环停止了？`

## 安全边界

- 当前工具只支持增加色浆，不支持减少、抽取或替换已有色浆。
- 最多同时调整3种色浆，顺序试算最多3步。
- 单种色浆单次加量默认不得超过其历史基础步长的4倍；该限制是模型外推保护，不是现场工艺标准。
- 没有加量时主Agent必须先询问，不能猜测。
- 新的具体色浆推荐必须调用 `recommend_top3`，不能仅凭互补色常识回答。
- 所有试算均未真实执行，现场操作前必须由技术员确认。
- 网络搜索尚未接入。

## 监控报告

主Agent运行日志默认保存到：

```text
输出/智能体日志/events.jsonl
```

导出Excel监控报告：

```bash
python export_agent_report.py
```

输出：`输出/技术员主Agent监控评测.xlsx`。
