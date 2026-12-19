# YCR喷油调色主Agent与闭环工作台

本项目只保留YCR，将生产网页、DeepSeek主Agent、反馈式LangGraph闭环、本地预测模型、LLM Wiki、监控评测和Excel归档整合在一个项目中。

> 公开仓库说明：为保护工厂配方和内部数据，本仓库不包含真实 Excel、训练模型、运行数据库、API Key 与完整评测输出。代码展示了完整架构；运行预测功能前，需要在本地放入已获授权的数据与模型文件。

## 项目亮点

- 先将“DeepSeek 推荐 Top3 → 本地模型预测 → CMC/单轴校验 → 失败反馈”实现为可独立评测的反馈式 Workflow。
- 再把完整闭环封装为 Agent 工具，由主 Agent 通过意图识别与 Tool Calling 调用八类调色能力。
- LightGBM/XGBoost 负责可验证的数值预测，LLM 负责理解问题、候选推荐、工具选择与结果解释。
- 支持超时、调用预算、停止条件、轨迹日志与离线评测，避免无边界循环。
- 配套技术员双栏工作台：左侧执行调色闭环，右侧以自然语言问答和试算。

## 目录结构

```text
喷油调色LangGraph工作流-deepseek
├─ app.py                         网页兼容启动入口
├─ agent.py                       主Agent兼容启动入口
├─ 导出监控报告.py                 监控Excel导出入口
├─ 应用服务/
│  ├─ 网页服务.py                  HTTP、SQLite、Excel、Agent接口
│  ├─ engine.py                   网页YCR单轮量化推荐
│  └─ model_layout.py             YCR模型路径与SHA校验
├─ 智能体/
│  ├─ 调用/                       主Agent、8个工具、Wiki检索、监控
│  └─ 设计/                       Agent使用的喷油调色Skill
├─ 算法/
│  ├─ 反馈闭环/                   LangGraph工作流、CMC与闭环公共逻辑
│  ├─ YCR/                        YCR训练和离线模拟
│  └─ 公共/                       网页模型共享算法
├─ 网页界面/                      HTML、CSS、JavaScript
├─ 数据/
│  ├─ 智能体闭环/                 Agent训练历史、测试集、增量数据
│  └─ 网页模型/YCR/               网页模型训练、测试与步长数据
├─ 模型/
│  ├─ 智能体增量/                 Agent单次试算使用的ΔL/Δa/Δb模型
│  └─ YCR/                        网页已知颜色与通用模型、SHA清单
├─ 模型训练/                      Agent增量模型训练脚本
├─ 工具脚本/                      合成Wiki生成等辅助脚本
├─ 测试/                          Python与JavaScript测试
├─ 文档/                          Agent说明和项目规划文档
├─ 输出/                          闭环结果、知识库PDF、监控日志
├─ 运行记录/                      网页SQLite与Excel记录
└─ 临时文件/                      PDF生成缓存等非正式文件
```

根目录只保留经常使用的启动入口和配置文件。实现代码按照“应用服务、智能体调用、智能体设计、算法”分类。

## 启动网页

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中填写模型服务配置，并按目录结构放入本地数据与模型。

### 2. 启动服务

macOS双击 `启动.command`，或运行：

```bash
/opt/anaconda3/bin/python app.py --port 8765
```

Windows：

```powershell
powershell -ExecutionPolicy Bypass -File .\启动.ps1
```

然后打开 <http://127.0.0.1:8765>。

网页左侧是YCR调色方案和真实复测闭环，右侧是技术员主Agent问答窗口。页面任务的颜色、Lab、膜厚和累计加料会自动带入Agent。

## 单独启动主Agent

```bash
/opt/anaconda3/bin/python agent.py
```

单次问题：

```bash
/opt/anaconda3/bin/python agent.py --once "当前偏什么，是否达标？"
```

主Agent可选择8个工具：配方检查、Top3推荐、同时加量试算、顺序试算、推荐解释、完整反馈闭环、失败解释和历史查询。DeepSeek负责理解与选择工具；Lab、CMC、预测和停止条件由Python及本地模型确定。

## 监控报告

每次Agent调用记录到 `输出/智能体日志/events.jsonl`。导出Excel：

```bash
/opt/anaconda3/bin/python 导出监控报告.py
```

默认输出 `输出/技术员主Agent监控评测.xlsx`。

## 测试

```bash
/opt/anaconda3/bin/python -m unittest discover -s 测试 -p 'test_ycr_webapp.py' -v
node --test 测试/test_inputs.js
```

## 安全边界

- 当前项目只允许YCR，其他供应商请求会被拒绝。
- 所有试算均为模型预测，不代表已经现场加料。
- 当前工具只支持增加色浆，不支持抽取或减少已加入色浆。
- 网页量化模型与Agent增量模型布局不同，不应手工混放。
- `.env` 保存DeepSeek接口配置，不应提交或对外分享。
- 网络搜索尚未接入。
