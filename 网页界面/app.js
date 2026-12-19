"use strict";

const $ = (id) => document.getElementById(id);
const PIGMENTS = ["红", "黄", "蓝", "绿", "黑", "白", "棕", "紫", "银", "PG2黄"];
const COLORS = ["#e93a33", "#ffe03a", "#238de0", "#429c47", "#222", "#f0f0f0", "#704b3f", "#9228a5", "#bdbdbd", "#f8ac1d"];
const STORAGE = "color-closed-loop-v1";
const FIELD_NAMES = { L: "L", a: "A", b: "B", gloss: "Gloss", film: "Film", cmc: "Cmc", visual: "Visual" };
const BASE_IDS = ["jobDate", "supplier", "colorCode", "paintBatch", "temperature", "humidity"];
const INPUT_IDS = [
  ...BASE_IDS,
  ...Object.entries(FIELD_NAMES).filter(([key]) => !["cmc", "visual"].includes(key)).map(([, suffix]) => "standard" + suffix),
  ...Object.values(FIELD_NAMES).map((suffix) => "first" + suffix)
];
const DRAFT_STORAGE = STORAGE + "-input-draft";
const STATUS_LABELS = {
  awaiting_plan: "等待本轮方案", planned: "AI 方案待确认", technician_edit: "填写技术员方案",
  algorithm_failed: "失败",
  ready: "执行方案已确认，等待复测", success: "调色成功，待确认结果", finished: "结果已确认归档"
};
let config;
let task = null;
let busy = false;
let inputsDirty = false;
let autoSaveTimer;
let inputSavePromise = null;
let savedIds = [];
let agentSessionId = "";

function localToday() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
}

function showStatus(message, type = "") {
  $("flowStatus").textContent = message;
  $("flowStatus").className = `status ${type}`;
}

function saveReference() {
  if (!task) return;
  if (!savedIds.includes(task.id)) savedIds.unshift(task.id);
  try {
    localStorage.setItem(STORAGE, JSON.stringify({ current: task.id, ids: savedIds }));
  } catch (error) {
    console.error("浏览器任务索引保存失败", error);
    $("saveHint").textContent = "浏览器索引不可用；任务仍已存入本机数据库，请记下任务编号。";
  }
  renderSavedTasks();
}

function renderSavedTasks() {
  $("savedTasks").replaceChildren(new Option("选择本浏览器历史任务", ""));
  savedIds.forEach((id) => $("savedTasks").append(new Option(id, id)));
  $("savedTasks").value = task ? task.id : "";
}

async function request(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    if (result.task?.status === "algorithm_failed") {
      task = result.task;
      renderTask();
    }
    throw new Error(result.error || `请求失败（HTTP ${response.status}）`);
  }
  return result;
}

async function perform(action) {
  if (busy) return;
  const focusedInput = INPUT_IDS.includes(document.activeElement?.id) ? document.activeElement : null;
  busy = true;
  updateControls();
  try {
    await action();
  } catch (error) {
    console.error(error);
    showStatus(error.message || "操作失败，请检查启动窗口和网络连接。", "error");
  } finally {
    busy = false;
    updateControls();
    if (focusedInput && !focusedInput.disabled && document.activeElement === document.body) {
      focusedInput.focus({ preventScroll: true });
    }
  }
}

function updateColorOptions(selected = "") {
  const choices = config.supplierColors[$("supplier").value];
  $("colorOptions").replaceChildren(...choices.map((color) => new Option(color, color)));
  $("colorCode").value = selected;
  $("modelBadge").textContent = `${$("supplier").value} · 已知颜色 / 通用模型`;
}

function readMeasurement(prefix, actual = true) {
  return Object.fromEntries(Object.entries(FIELD_NAMES)
    .filter(([key]) => actual || !["cmc", "visual"].includes(key))
    .map(([key, suffix]) => [key, $(prefix + suffix).value]));
}

function writeMeasurement(prefix, values) {
  Object.entries(FIELD_NAMES).forEach(([key, suffix]) => {
    if ($(prefix + suffix)) $(prefix + suffix).value = values[key] ?? "";
  });
}

function canEditInputs() {
  return !task || (!task.inputsLocked && task.round === 1 && !task.history.length
    && ["awaiting_plan", "planned", "algorithm_failed"].includes(task.status));
}

function readInputs() {
  return {
    job: { date: $("jobDate").value, supplier: $("supplier").value, color: $("colorCode").value,
      batch: $("paintBatch").value, temperature: $("temperature").value, humidity: $("humidity").value },
    standard: readMeasurement("standard", false), initial: readMeasurement("first")
  };
}

function inputsComplete() {
  return INPUT_IDS.every((id) => $(id).value.trim() !== "" && $(id).checkValidity());
}

function storeDraft() {
  try {
    localStorage.setItem(DRAFT_STORAGE, JSON.stringify({
      taskId: task?.id || "", values: Object.fromEntries(INPUT_IDS.map((id) => [id, $(id).value]))
    }));
  } catch (error) {
    console.error("浏览器录入草稿保存失败", error);
    showStatus("浏览器草稿保存失败，刷新会丢失未完成输入；完整数据仍可自动保存到数据库。", "error");
  }
}

function clearDraft() {
  try {
    localStorage.removeItem(DRAFT_STORAGE);
  } catch (error) {
    console.error("浏览器录入草稿清理失败", error);
    showStatus("浏览器草稿清理失败，刷新后请核对输入与数据库记录。", "error");
  }
}

async function saveInputs(strict = false) {
  clearTimeout(autoSaveTimer);
  if (inputSavePromise) {
    await inputSavePromise;
    if (strict && inputsDirty) await saveInputs(true);
    return;
  }
  if (!canEditInputs()) {
    if (inputsDirty) throw new Error("基础信息、标准和首件已锁定，请刷新核对任务。");
    return;
  }
  if (!inputsDirty && task) return;
  if (!inputsComplete()) {
    $("inputSaveStatus").textContent = "未完成的输入已保留为浏览器草稿；请补齐有效数据后自动保存到数据库。";
    if (strict) throw new Error("请完整填写有效的基础信息、标准样品和首件，再生成或选择方案。");
    return;
  }
  $("inputSaveStatus").textContent = "正在自动保存基础信息、标准和首件……";
  const payload = readInputs();
  let saved = false;
  inputSavePromise = (async () => {
    try {
      task = task ? await request(`/api/tasks/${task.id}/inputs`, { round: task.round, ...payload })
        : await request("/api/tasks", payload);
      saved = true;
      inputsDirty = JSON.stringify(readInputs()) !== JSON.stringify(payload);
      if (inputsDirty) storeDraft();
      else clearDraft();
      // Saving must not rewrite a focused number input (for example "-1.").
      saveReference();
      renderRounds();
      renderPlan();
      renderFinal();
      $("inputSaveStatus").textContent = inputsDirty
        ? "有新的输入尚待保存；正在保留草稿，停止输入后继续自动保存。"
        : "基础信息、标准和首件已自动保存。修改后需重新生成方案。";
    } catch (error) {
      $("inputSaveStatus").textContent = "自动保存失败；输入仍保留为草稿，旧建议不可执行。请检查错误提示后重试。";
      throw error;
    } finally {
      inputSavePromise = null;
      updateControls();
      if (saved && inputsDirty) scheduleAutoSave();
    }
  })();
  updateControls();
  await inputSavePromise;
  if (strict && inputsDirty) await saveInputs(true);
}

function scheduleAutoSave() {
  clearTimeout(autoSaveTimer);
  autoSaveTimer = window.setTimeout(() => {
    if (busy) {
      scheduleAutoSave();
      return;
    }
    if (inputsDirty) saveInputs().catch((error) => {
      console.error(error);
      showStatus(error.message || "自动保存失败，请检查网络连接。", "error");
    });
  }, 600);
}

function inputChanged() {
  if (!canEditInputs()) return;
  inputsDirty = true;
  storeDraft();
  updateSwatches();
  renderPlan();
  updateControls();
  $("inputSaveStatus").textContent = "输入已修改，停止输入后自动保存；旧建议暂不可执行。";
  scheduleAutoSave();
}

function labHex(l, a, b) {
  const fy = (l + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const curve = (v) => v ** 3 > 0.008856 ? v ** 3 : (v - 16 / 116) / 7.787;
  const x = curve(fx) * 0.95047, y = curve(fy), z = curve(fz) * 1.08883;
  const gamma = (v) => v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055;
  const hex = (v) => Math.max(0, Math.min(255, Math.round(gamma(v) * 255))).toString(16).padStart(2, "0");
  return "#" + [
    3.2406 * x - 1.5372 * y - 0.4986 * z,
    -0.9689 * x + 1.8758 * y + 0.0415 * z,
    0.0557 * x - 0.204 * y + 1.057 * z
  ].map(hex).join("");
}

function updateSwatches() {
  ["standard", "first"].forEach((prefix) => {
    const raw = ["L", "A", "B"].map((suffix) => $(prefix + suffix).value);
    const lab = raw.map(Number);
    if (raw.some((value) => value === "") || lab.some((value) => !Number.isFinite(value)) || lab[0] < 0 || lab[0] > 100) {
      $(prefix + "Swatch").style.background = "";
      $(prefix + "Lab").textContent = "等待输入有效 Lab";
      return;
    }
    const color = labHex(...lab);
    $(prefix + "Swatch").style.background = color;
    $(prefix + "Lab").textContent = `L ${lab[0].toFixed(2)} / a ${lab[1].toFixed(2)} / b ${lab[2].toFixed(2)} · ${color.toUpperCase()}`;
  });
}

function formatAmount(value) {
  return Number(value).toFixed(6).replace(/\.?0+$/, "") || "0";
}

function planText(amounts) {
  if (!amounts) return "—";
  return PIGMENTS.filter((p) => amounts[p] > 0).map((p) => `${p} +${formatAmount(amounts[p])} g`).join("、") || "不加料（全部 0 g）";
}

function renderPigments() {
  const editing = task?.status === "technician_edit";
  const head = $("pigmentHead");
  const body = $("pigmentAmounts");
  head.replaceChildren();
  body.replaceChildren();
  PIGMENTS.forEach((pigment, index) => {
    const th = document.createElement("th");
    th.textContent = pigment;
    th.style.backgroundColor = COLORS[index];
    if ([1, 5, 8, 9].includes(index)) th.style.color = "#222";
    head.append(th);
    const td = document.createElement("td");
    if (editing) {
      const input = document.createElement("input");
      input.type = "number";
      input.min = "0";
      input.step = "any";
      input.value = "0";
      input.dataset.pigment = pigment;
      input.setAttribute("aria-label", `${pigment}本轮新增量（g）`);
      td.append(input);
    } else {
      const value = document.createElement("span");
      value.className = "pigment-value";
      const completed = ["success", "finished"].includes(task?.status) ? task.history.at(-1) : null;
      const amounts = task?.actual || task?.plan?.amounts || completed?.amounts;
      value.textContent = inputsDirty ? "待重新生成" : task?.status === "algorithm_failed" ? "—" : amounts ? formatAmount(amounts[pigment]) : "待输出";
      if (!inputsDirty && amounts?.[pigment] > 0) value.classList.add("positive");
      td.append(value);
    }
    const unit = document.createElement("span");
    unit.className = "unit";
    unit.textContent = "(g)";
    td.append(unit);
    body.append(td);
  });
}

function showHistory(record) {
  const after = record.measurement;
  $("historyDetail").hidden = false;
  $("historyDetail").textContent = `第 ${record.round} 次 · ${record.result} · 实测 L ${after.L} / a ${after.a} / b ${after.b} · 人工 CMC ${after.cmc} · 计算 CMC ${record.computedCMC.toFixed(4)} · 来源 ${record.source} · 实际：${planText(record.amounts)} · AI 原建议：${planText(record.aiPlan?.amounts)} · ${record.aiPlan?.reason || "本轮使用技术员方案"}`;
}

function renderRounds() {
  const round = task?.round || 1;
  $("roundCaption").textContent = `当前第 ${round} 次 · ${task ? STATUS_LABELS[task.status] : "尚未加料"}`;
  $("rounds").replaceChildren();
  for (let index = 1; index <= Math.max(10, round); index++) {
    const button = document.createElement("button");
    button.className = `round ${index === round ? "active" : ""}`;
    button.textContent = index;
    const record = task?.history.find((item) => item.round === index);
    if (record) button.classList.add("done");
    button.disabled = busy || (!record && index !== round);
    button.setAttribute("aria-label", `第 ${index} 次${record ? "记录" : "调整"}`);
    button.addEventListener("click", () => record ? showHistory(record) : showStatus(`当前工作轮次为第 ${round} 次。`));
    $("rounds").append(button);
  }
}

function renderHistory() {
  const body = $("historyBody");
  body.replaceChildren();
  const history = task?.history || [];
  $("historyCount").textContent = `${history.length} 条记录`;
  if (!history.length) {
    const row = body.insertRow();
    const cell = row.insertCell();
    cell.colSpan = 25;
    cell.className = "empty";
    cell.textContent = "暂无调整记录；首件不单独计入过程次数。";
    return;
  }
  history.forEach((record) => {
    const row = body.insertRow();
    const m = record.measurement;
    const values = [
      record.round, m.L, m.a, m.b,
      ...["L", "a", "b"].map((axis) => (m[axis] - task.standard[axis]).toFixed(3)),
      m.cmc, record.computedCMC.toFixed(4), m.gloss, m.film, m.visual, record.source,
      ...PIGMENTS.map((p) => formatAmount(record.amounts[p])),
      record.result, new Date(record.time).toLocaleString()
    ];
    values.forEach((value) => { row.insertCell().textContent = value; });
    row.addEventListener("click", () => showHistory(record));
  });
}

function renderFinal() {
  const last = task?.history.at(-1);
  const successful = last?.result === "成功";
  const m = last?.measurement;
  const fields = [
    ["供应商 / 颜色", task ? `${task.job.supplier} / ${task.job.color}` : "—"],
    ["最终测量", successful ? `L ${m.L} / a ${m.a} / b ${m.b}` : "等待成功复测"],
    ["最终人工 / 计算 CMC", successful ? `${m.cmc} / ${last.computedCMC.toFixed(4)}` : "—"],
    ["调色次数", successful ? `${last.round} 次` : "—"],
    ["最终方案来源", successful ? last.source : "—"],
    ["累计实际新增量", task ? planText(task.cumulative) : "—"]
  ];
  $("finalGrid").replaceChildren();
  fields.forEach(([label, value]) => {
    const div = document.createElement("div");
    div.className = "final-item";
    const span = document.createElement("span");
    span.textContent = label;
    const strong = document.createElement("strong");
    strong.textContent = value;
    div.append(span, strong);
    $("finalGrid").append(div);
  });
  $("finalStatus").textContent = task?.status === "algorithm_failed" ? "失败" : task?.status === "finished" ? "已确认归档" : successful ? "成功，待确认结果" : "尚未成功";
  $("saveHint").textContent = task?.status === "finished"
    ? task.saveExcel === false ? "已归档到数据库，未保留本机 Excel；可手动导出。"
      : "已归档到数据库和本机 Excel。"
    : "每轮自动保存本机 Excel；确认结果时可选择仅保留数据库。";
}

function renderPlan() {
  renderPigments();
  const completed = ["success", "finished"].includes(task?.status) ? task.history.at(-1) : null;
  const displayedPlan = task?.plan || completed?.aiPlan;
  if (!inputsDirty && displayedPlan?.modelMode) {
    const mode = displayedPlan.modelMode;
    $("modelBadge").textContent = mode.startsWith(task.job.supplier) ? mode : `${task.job.supplier} · ${mode}`;
  }
  const editing = task?.status === "technician_edit";
  $("planReason").textContent = inputsDirty ? "录入数据已修改，正在等待自动保存；旧建议不可执行，请保存后重新生成。"
    : task?.status === "algorithm_failed" ? "失败" : editing
    ? "已清空执行用量。请手动填写本轮实际新增量；原 AI 建议保留在审计记录中。"
    : completed ? `第 ${completed.round} 次已成功，以下为最终实际执行的${completed.source}用量。`
    : task?.plan?.reason || "录入首件后，按供应商调用对应真实模型生成本轮加料建议，也可改用技术员方案。";
  $("planRisk").textContent = displayedPlan?.risk || "实际用量单位为 g，不能按未验证的油漆总量缩放。每轮执行后必须复测。";
  $("decisionLabel").textContent = task?.status === "ready"
    ? `第 ${task.round} 次已确认 ${task.source} 方案：${planText(task.actual)}`
    : task ? STATUS_LABELS[task.status] : "尚未确认执行方案";
  const candidates = inputsDirty ? [] : task?.plan?.candidates || [];
  $("candidateDetails").hidden = !candidates.length;
  $("candidateList").replaceChildren();
  candidates.forEach((candidate) => {
    const line = document.createElement("div");
    line.textContent = `${candidate.rank}. ${candidate.pigment} +${formatAmount(candidate.amount)} g · 分类概率 ${(candidate.probability * 100).toFixed(1)}%（不是成功率） · 预测 CMC ${candidate.cmc.toFixed(4)} · 预测 Lab ${["L", "a", "b"].map((axis) => candidate.lab[axis].toFixed(3)).join(" / ")}`;
    $("candidateList").append(line);
  });
}

function updateControls() {
  const phase = task?.status;
  INPUT_IDS.forEach((id) => { $(id).disabled = busy || !canEditInputs(); });
  ["L", "A", "B", "Gloss", "Film", "Cmc", "Visual"].forEach((suffix) => {
    $("result" + suffix).disabled = busy || phase !== "ready";
  });
  $("newTask").disabled = busy || Boolean(inputSavePromise);
  $("restoreTask").disabled = busy || inputsDirty || Boolean(inputSavePromise);
  $("restoreId").disabled = busy || inputsDirty || Boolean(inputSavePromise);
  $("savedTasks").disabled = busy || inputsDirty || Boolean(inputSavePromise);
  $("generatePlan").disabled = busy || ["ready", "success", "finished"].includes(phase);
  $("acceptAI").disabled = busy || inputsDirty || phase !== "planned";
  $("rejectAI").disabled = busy || (Boolean(task) && !["awaiting_plan", "planned", "technician_edit", "algorithm_failed"].includes(phase));
  $("confirmTech").hidden = phase !== "technician_edit";
  $("confirmTech").disabled = busy || inputsDirty;
  $("markSuccess").disabled = busy || phase !== "ready";
  $("markFailure").disabled = busy || phase !== "ready";
  $("exportExcel").disabled = busy || inputsDirty || !task;
  $("exportTotalExcel").disabled = busy;
  $("confirmEnd").disabled = busy || phase !== "success";
  $("finishTask").disabled = busy;
  $("saveExcelOnFinish").disabled = busy;
  document.querySelectorAll("[data-pigment]").forEach((input) => { input.disabled = busy; });
  document.querySelectorAll(".round").forEach((button) => {
    const index = Number(button.textContent);
    button.disabled = busy || (index !== (task?.round || 1) && !task?.history.some((item) => item.round === index));
  });
}

function renderTask() {
  if (task) {
    const job = task.job;
    $("jobDate").value = job.date;
    $("supplier").value = job.supplier;
    updateColorOptions(job.color);
    $("paintBatch").value = job.batch;
    $("temperature").value = job.temperature;
    $("humidity").value = job.humidity;
    writeMeasurement("standard", task.standard);
    writeMeasurement("first", task.current);
    $("currentPreview").textContent = task.history.length ? "当前颜色预览" : "首件颜色预览";
    saveReference();
  }
  updateSwatches();
  renderRounds();
  renderPlan();
  renderHistory();
  renderFinal();
  if (!canEditInputs()) $("inputSaveStatus").textContent = "已接受 AI 或选择技术员方案，基础信息、标准和首件已锁定。";
  updateControls();
}

async function ensureTask() {
  await saveInputs(true);
  if (!task) throw new Error("请完整填写基础信息、标准和首件。");
}

async function mutate(action, payload = {}) {
  if (!task) throw new Error("请先完整填写基础信息和首件，等待自动保存。");
  task = await request(`/api/tasks/${task.id}/${action}`, { round: task.round, ...payload });
  renderTask();
}

async function generate() {
  await ensureTask();
  showStatus("正在调用真实模型评估 Top3 候选，请稍候……");
  await mutate("plan");
  showStatus("本轮建议已生成。请接受 AI 方案，或改用技术员方案。", "success");
}

function resetForm() {
  clearTimeout(autoSaveTimer);
  task = null;
  inputsDirty = false;
  BASE_IDS.filter((id) => !["supplier", "colorCode"].includes(id)).forEach((id) => { $(id).value = ""; });
  $("jobDate").value = localToday();
  $("supplier").value = "YCR";
  updateColorOptions();
  ["standard", "first", "result"].forEach((prefix) => writeMeasurement(prefix, {}));
  $("currentPreview").textContent = "首件颜色预览";
  $("historyDetail").textContent = "";
  $("historyDetail").hidden = true;
  $("savedTasks").value = "";
  renderTask();
  $("inputSaveStatus").textContent = "可直接填写；停止输入后自动保存。首次接受 AI 或选择技术员方案后锁定。";
  showStatus("请填写新任务的基础信息、标准与首件；日期为本机当日日期。");
}

async function submitResult(success) {
  await mutate("result", { measurement: readMeasurement("result"), success });
  writeMeasurement("result", {});
  if (success) {
    showStatus("本轮调色成功，实测与加料已保存到 Excel。请点击“确认结果”结束归档。", "success");
  } else {
    showStatus(`第 ${task.round - 1} 次失败记录已保存，当前实测已带入第 ${task.round} 次。正在重新评估模型……`);
    if (config.aiSuppliers.includes(task.job.supplier)) {
      await mutate("plan");
      showStatus(`已基于上一轮真实复测值生成第 ${task.round} 次建议；请重新确认执行方案。`, "success");
    } else {
      showStatus(`已进入第 ${task.round} 次。该供应商未启用 AI，请使用技术员方案。`);
    }
  }
}

async function downloadExcel(path, filename) {
  const response = await fetch(path);
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || "Excel 导出失败。");
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function bindEvents() {
  $("supplier").addEventListener("change", () => updateColorOptions());
  INPUT_IDS.forEach((id) => {
    $(id).required = true;
    $(id).addEventListener("input", inputChanged);
    $(id).addEventListener("change", inputChanged);
  });
  $("generatePlan").addEventListener("click", () => perform(generate));
  $("acceptAI").addEventListener("click", () => perform(async () => {
    await mutate("decision", { source: "AI" });
    showStatus("AI 方案已确认为本轮执行量，请实际加料后录入复测。", "success");
  }));
  $("rejectAI").addEventListener("click", () => perform(async () => {
    await ensureTask();
    await mutate("reject");
    showStatus("本轮执行量已清空，全部从 0 开始。请手动填写后确认技术员方案。");
  }));
  $("confirmTech").addEventListener("click", () => perform(async () => {
    const amounts = Object.fromEntries([...document.querySelectorAll("[data-pigment]")].map((input) => [input.dataset.pigment, input.value]));
    await mutate("decision", { source: "技术员", amounts });
    showStatus("技术员方案已确认为本轮实际新增量，请加料后复测。", "success");
  }));
  $("markSuccess").addEventListener("click", () => perform(() => submitResult(true)));
  $("markFailure").addEventListener("click", () => perform(() => submitResult(false)));
  $("exportExcel").addEventListener("click", () => perform(async () => {
    await downloadExcel(`/api/tasks/${task.id}/export`, `${task.id}.xlsx`);
    showStatus("已导出 .xlsx：任务与最终方案、每轮过程记录、AI 方案审计。", "success");
  }));
  $("exportTotalExcel").addEventListener("click", () => perform(async () => {
    await downloadExcel("/api/export-total", "调色累计总记录.xlsx");
    showStatus("已导出全部任务的已提交调色轮次；仅保留数据库的任务不纳入总表。", "success");
  }));
  $("confirmEnd").addEventListener("click", () => {
    $("saveExcelOnFinish").checked = true;
    $("confirmDialog").showModal();
  });
  $("cancelFinish").addEventListener("click", () => $("confirmDialog").close());
  $("finishTask").addEventListener("click", () => perform(async () => {
    await mutate("finish", { saveExcel: $("saveExcelOnFinish").checked });
    $("confirmDialog").close();
    showStatus(task.saveExcel === false
      ? "结果已确认，仅保留数据库记录，该任务本机 Excel 已移除并排除出总表。可单独手动导出或新建任务。"
      : "结果已确认，最终 Excel 已保存。可导出或新建任务；归档数据不会清空。", "success");
  }));
  $("newTask").addEventListener("click", () => {
    if (task && task.status !== "finished" && !window.confirm("当前任务尚未确认结束。新建不会删除它，可从历史任务恢复。继续新建？")) return;
    try {
      localStorage.setItem(STORAGE, JSON.stringify({ current: "", ids: savedIds }));
    } catch (error) {
      console.error(error);
      showStatus("浏览器索引更新失败，刷新后可能仍恢复原任务；数据库记录不会删除。", "error");
      return;
    }
    clearDraft();
    resetForm();
  });
  $("savedTasks").addEventListener("change", () => perform(async () => {
    const id = $("savedTasks").value;
    if (!id) return;
    if (task && task.id !== id && task.status !== "finished" && !window.confirm("切换任务会丢弃尚未提交的复测输入，已保存数据不会丢失。继续？")) {
      $("savedTasks").value = task.id;
      return;
    }
    task = await request(`/api/tasks/${id}`);
    writeMeasurement("result", {});
    renderTask();
    showStatus("已从本机数据库恢复任务。", "success");
  }));
  $("restoreTask").addEventListener("click", () => perform(async () => {
    const id = $("restoreId").value.trim().toUpperCase();
    if (!/^COLOR-[A-Z0-9-]+$/.test(id)) throw new Error("请输入完整的 COLOR- 开头任务编号。");
    if (task && task.id !== id && task.status !== "finished" && !window.confirm("切换会丢弃尚未提交的复测输入，已保存任务仍保留。继续？")) return;
    task = await request(`/api/tasks/${id}`);
    writeMeasurement("result", {});
    renderTask();
    showStatus("已按任务编号恢复本机数据库记录。", "success");
  }));
  $("askAgent").addEventListener("click", () => performAgentQuestion());
  $("resetAgent").addEventListener("click", () => resetAgentChat());
  $("agentQuestion").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) performAgentQuestion();
  });
}

function appendAgentMessage(kind, content) {
  const item = document.createElement("div");
  item.className = `agent-message ${kind}`;
  item.textContent = content;
  $("agentMessages").append(item);
  $("agentMessages").scrollTop = $("agentMessages").scrollHeight;
}

async function performAgentQuestion() {
  const question = $("agentQuestion").value.trim();
  if (!question) return;
  $("askAgent").disabled = true;
  $("agentQuestion").disabled = true;
  appendAgentMessage("user", question);
  $("agentQuestion").value = "";
  $("agentStatus").textContent = "主 Agent 正在选择工具并计算，请稍候……";
  try {
    const result = await request("/api/agent/chat", {
      question, sessionId: agentSessionId, taskId: task?.id || ""
    });
    agentSessionId = result.sessionId;
    appendAgentMessage("agent", result.answer);
    const tools = (result.trace?.tool_calls || []).map((item) => item.name).join("、") || "无";
    $("agentStatus").textContent = `本轮DeepSeek调用 ${result.trace?.llm_calls || 0} 次；工具：${tools}。`;
  } catch (error) {
    appendAgentMessage("system", `调用失败：${error.message}`);
    $("agentStatus").textContent = "调用失败，页面任务数据未被修改。";
  } finally {
    $("askAgent").disabled = false;
    $("agentQuestion").disabled = false;
    $("agentQuestion").focus();
  }
}

function resetAgentChat() {
  agentSessionId = "";
  $("agentMessages").replaceChildren();
  appendAgentMessage("system", "已开始新对话。当前YCR页面任务会在发送问题时自动带入。网络搜索未接入。");
  $("agentStatus").textContent = "新对话尚未调用DeepSeek。";
}

async function initialize() {
  await perform(async () => {
    config = await request("/api/config");
    resetForm();
    bindEvents();
    let saved;
    let draft;
    try {
      saved = JSON.parse(localStorage.getItem(STORAGE) || "null");
      draft = JSON.parse(localStorage.getItem(DRAFT_STORAGE) || "null");
    } catch (error) {
      console.error(error);
      showStatus("浏览器索引损坏或不可用。数据库记录仍保留，请使用原任务编号恢复。", "error");
      return;
    }
    if (saved && Array.isArray(saved.ids)) savedIds = saved.ids.filter((id) => typeof id === "string" && /^COLOR-[A-Z0-9-]+$/.test(id));
    renderSavedTasks();
    if (saved?.current) {
      task = await request(`/api/tasks/${saved.current}`);
      renderTask();
      showStatus(task.status === "algorithm_failed" ? "失败" : "已恢复上次任务，所有已提交轮次均从数据库读取。", task.status === "algorithm_failed" ? "error" : "success");
    }
    if (draft?.taskId === (task?.id || "") && canEditInputs()
      && INPUT_IDS.every((id) => typeof draft.values?.[id] === "string")) {
      INPUT_IDS.forEach((id) => { $(id).value = draft.values[id]; });
      updateColorOptions(draft.values.colorCode);
      inputChanged();
      showStatus("已恢复未完成的录入草稿；补齐后自动保存，旧建议不可执行。");
    }
  });
}

initialize();
