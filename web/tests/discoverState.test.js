import assert from "node:assert/strict";
import test from "node:test";
import { createRequestGate } from "../src/lib/requestGate.js";
import { applyCurrentResult } from "../src/lib/discoverState.js";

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
