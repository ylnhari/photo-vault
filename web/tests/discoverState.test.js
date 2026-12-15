import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createRequestGate } from "../src/lib/requestGate.js";
import {
  applyCurrentResult, canApplyStatus, indexActionOutcome, isViewActive,
  nextStatusError, saveOutcome,
} from "../src/lib/discoverState.js";

const discoverTabSource = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), "../src/lib/DiscoverTab.svelte"),
  "utf8",
);

test("late evaluation response cannot replace state after a new search cancels it", async () => {
  const gate = createRequestGate();
  const request = gate.begin();
  let resolveResponse;
  const pending = new Promise((resolve) => { resolveResponse = resolve; });
  let evaluation = null;

  gate.cancel();
  resolveResponse({ id: "old-evaluation" });
  const response = await pending;

  const applied = applyCurrentResult(request, () => true, response, (value) => { evaluation = value; });
  assert.equal(applied, false);
  assert.equal(evaluation, null);
});

test("evaluation response is ignored when its tab is hidden", () => {
  const gate = createRequestGate();
  const request = gate.begin();
  let evaluation = null;

  const applied = applyCurrentResult(request, () => false, { id: "hidden-evaluation" }, (value) => { evaluation = value; });
  assert.equal(applied, false);
  assert.equal(evaluation, null);
});

test("in-flight status poll cannot overwrite status while start/stop is busy", () => {
  assert.equal(canApplyStatus({ serial: 2, currentSerial: 2, active: true, busy: true, force: false }), false);
  assert.equal(canApplyStatus({ serial: 1, currentSerial: 2, active: true, busy: false, force: false }), false);
  assert.equal(canApplyStatus({ serial: 2, currentSerial: 2, active: false, busy: false, force: false }), false);
  assert.equal(canApplyStatus({ serial: 2, currentSerial: 2, active: true, busy: true, force: true }), true);
  assert.equal(canApplyStatus({ serial: 2, currentSerial: 2, active: true, busy: false, force: false }), true);
});

test("fallback status refresh after start/stop failure preserves statusError", () => {
  assert.equal(nextStatusError({ currentError: "Conflict", preserveError: true }), "Conflict");
  assert.equal(nextStatusError({ currentError: "Conflict", preserveError: true, failedError: "Network" }), "Conflict");
  assert.equal(nextStatusError({ currentError: "Conflict", preserveError: false }), "");
  assert.equal(nextStatusError({ currentError: "", preserveError: false, failedError: "Network" }), "Network");
});

test("refreshStatus error is ignored when tab is hidden or destroyed", () => {
  assert.equal(canApplyStatus({ serial: 1, currentSerial: 1, active: false, busy: false, force: false }), false);
  assert.equal(canApplyStatus({ serial: 1, currentSerial: 1, active: false, busy: true, force: true }), false);
});

test("isViewActive requires visible, unhidden, and not destroyed", () => {
  assert.equal(isViewActive({ visible: true, hidden: false, destroyed: false }), true);
  assert.equal(isViewActive({ visible: false, hidden: false, destroyed: false }), false);
  assert.equal(isViewActive({ visible: true, hidden: true, destroyed: false }), false);
  assert.equal(isViewActive({ visible: true, hidden: false, destroyed: true }), false);
});

test("indexActionOutcome skips updates after destroy and triggers preserved refresh on error", () => {
  assert.deepEqual(
    indexActionOutcome({ destroyed: true, serial: 1, currentSerial: 1, nextStatus: { ready: true } }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: false },
  );
  assert.deepEqual(
    indexActionOutcome({ destroyed: true, serial: 1, currentSerial: 1, errorMessage: "Conflict" }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: false },
  );
  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 1, currentSerial: 2, nextStatus: { ready: true } }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: true },
  );
  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 2, currentSerial: 2, nextStatus: { ready: true } }),
    { applyStatus: true, nextStatus: { ready: true }, setError: false, error: "", refresh: false, clearBusy: true },
  );
  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 2, currentSerial: 2, errorMessage: "Conflict" }),
    { applyStatus: false, nextStatus: null, setError: true, error: "Conflict", refresh: true, clearBusy: true },
  );
});

test("saveOutcome does not apply updates after component destroy or saveSerial bump", () => {
  assert.deepEqual(
    saveOutcome({ destroyed: true, currentId: "eval-1", id: "eval-1", serial: 1, currentSerial: 1, updated: { id: "eval-1" } }),
    { applyEvaluation: false, evaluation: null, setError: false, saveError: "", clearBusy: false },
  );
  assert.deepEqual(
    saveOutcome({ destroyed: false, currentId: "eval-1", id: "eval-1", serial: 1, currentSerial: 2, updated: { id: "eval-1" } }),
    { applyEvaluation: false, evaluation: null, setError: false, saveError: "", clearBusy: false },
  );
  assert.deepEqual(
    saveOutcome({ destroyed: false, currentId: "eval-2", id: "eval-1", serial: 1, currentSerial: 1, updated: { id: "eval-1" } }),
    { applyEvaluation: false, evaluation: null, setError: false, saveError: "", clearBusy: false },
  );
  assert.deepEqual(
    saveOutcome({ destroyed: false, currentId: "eval-1", id: "eval-1", serial: 2, currentSerial: 2, updated: { id: "eval-1" } }),
    { applyEvaluation: true, evaluation: { id: "eval-1" }, setError: true, saveError: "", clearBusy: true },
  );
  assert.deepEqual(
    saveOutcome({ destroyed: false, currentId: "eval-1", id: "eval-1", serial: 2, currentSerial: 2, errorMessage: "Save failed" }),
    { applyEvaluation: false, evaluation: null, setError: true, saveError: "Save failed", clearBusy: true },
  );
});

test("DiscoverTab.svelte wires status, index action, evaluation, and save guards through discoverState helpers", () => {
  for (const helper of ["isViewActive", "canApplyStatus", "nextStatusError", "indexActionOutcome", "saveOutcome", "applyCurrentResult"]) {
    assert.match(discoverTabSource, new RegExp(`\\b${helper}\\b`));
  }
  assert.equal(discoverTabSource.includes("visible && !document.hidden && !destroyed"), false);
  assert.equal(discoverTabSource.includes("active: !destroyed"), false);
  assert.match(discoverTabSource, /onDestroy\(\(\)\s*=>\s*\{[\s\S]*saveSerial\+\+;/);
  assert.match(discoverTabSource, /catch \(error\)[\s\S]*active:\s*isActive\(\)/);
  assert.match(discoverTabSource, /applyCurrentResult\(request,\s*isActive,/);
  assert.match(discoverTabSource, /if \(outcome\.clearBusy && !destroyed\) jobBusy = false/);
});
