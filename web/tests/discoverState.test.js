import assert from "node:assert/strict";
import test from "node:test";
import { createRequestGate } from "../src/lib/requestGate.js";
import { applyCurrentResult, canApplySave, canApplyStatus, nextStatusError } from "../src/lib/discoverState.js";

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

test("queueSave does not apply updates after component destroy or saveSerial bump", () => {
  assert.equal(canApplySave({ destroyed: true, currentId: "eval-1", id: "eval-1", serial: 1, currentSerial: 1 }), false);
  assert.equal(canApplySave({ destroyed: false, currentId: "eval-1", id: "eval-1", serial: 1, currentSerial: 2 }), false);
  assert.equal(canApplySave({ destroyed: false, currentId: "eval-2", id: "eval-1", serial: 1, currentSerial: 1 }), false);
  assert.equal(canApplySave({ destroyed: false, currentId: "eval-1", id: "eval-1", serial: 2, currentSerial: 2 }), true);
});
