"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

function setup() {
  const elements = new Map();
  const timers = [];
  const storage = new Map();
  const context = vm.createContext({
    console, clearTimeout() {},
    window: { setTimeout(callback) { timers.push(callback); return timers.length; } },
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, { value: "1", disabled: false, textContent: "" });
        return elements.get(id);
      },
      querySelectorAll() { return []; }
    },
    localStorage: {
      setItem(key, value) { storage.set(key, value); },
      removeItem(key) { storage.delete(key); }
    }
  });
  const source = readFileSync(path.join(__dirname, "..", "网页界面", "app.js"), "utf8");
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, "\n"), context);
  vm.runInContext(`
    inputsDirty = true;
    task = { id: "COLOR-TEST", round: 1, status: "awaiting_plan", history: [] };
    inputsComplete = () => true;
    saveReference = renderRounds = renderPlan = renderFinal = () => {};
    request = () => new Promise((resolve, reject) => {
      globalThis.resolveSave = resolve;
      globalThis.rejectSave = reject;
    });
  `, context);
  return { context, elements, timers, storage, run: (code) => vm.runInContext(code, context) };
}

test("autosave never disables or rewrites decimal input while waiting or after saving", async () => {
  const { run } = setup();
  run('$("firstB").value = "-1.";');
  const pending = run("saveInputs()");
  assert.equal(run('$("firstB").disabled'), false);
  run('resolveSave({ ...task, current: { b: -1 } });');
  await pending;
  assert.equal(run('$("firstB").value'), "-1.");
  assert.equal(run('$("firstB").disabled'), false);
  run('$("firstB").value += "2";');
  assert.equal(run('$("firstB").value'), "-1.2");
});

test("new edits during a slow save keep their draft and force another save before generation", async () => {
  const { run, storage } = setup();
  run('$("firstB").value = "-1";');
  const first = run("saveInputs()");
  run('$("firstB").value = "-1.23"; inputsDirty = true;');
  const strict = run("saveInputs(true)");
  run("resolveSave(task)");
  await first;
  await Promise.resolve();
  assert.equal(run("inputsDirty"), true);
  assert.ok(storage.size > 0);
  assert.equal(run('$("firstB").value'), "-1.23");
  run("resolveSave(task)");
  await strict;
  assert.equal(run("inputsDirty"), false);
  assert.equal(storage.size, 0);
});

test("failed autosave retains edits and reports failure without an endless retry loop", async () => {
  const { run, timers } = setup();
  run('$("firstB").value = "-1.23"; storeDraft();');
  const pending = run("saveInputs()");
  run('rejectSave(new Error("network unavailable"))');
  await assert.rejects(pending, /network unavailable/);
  assert.equal(run("inputsDirty"), true);
  assert.equal(run('$("firstB").value'), "-1.23");
  assert.equal(run('$("firstB").disabled'), false);
  assert.equal(timers.length, 0);
  assert.match(run('$("inputSaveStatus").textContent'), /自动保存失败/);
});

test("timer runs autosave without foreground busy state", async () => {
  const { run, timers } = setup();
  run("scheduleAutoSave()");
  timers.at(-1)();
  assert.equal(run("busy"), false);
  assert.equal(run('$("firstB").disabled'), false);
  run("resolveSave(task)");
  await Promise.resolve();
});
