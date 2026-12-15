import assert from "node:assert/strict";
import test from "node:test";
import { createDiscoverController } from "../src/lib/discoverController.js";
import { indexActionOutcome } from "../src/lib/discoverState.js";

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeHarness(overrides = {}) {
  const state = {
    visible: true,
    hidden: false,
    destroyed: false,
    status: null,
    statusError: "",
    jobBusy: false,
    evaluation: null,
    editingRatings: false,
    evaluationBusy: false,
    evaluationError: "",
    metricsFresh: true,
    saveBusy: false,
    saveError: "",
    searchBusy: false,
    searchError: "",
  };
  const calls = { status: [], start: 0, stop: 0, evaluation: [], save: [], intervals: [], cleared: [] };
  const api = {
    semanticStatus: (opts) => {
      calls.status.push(opts?.signal);
      return overrides.semanticStatus ? overrides.semanticStatus(opts) : Promise.resolve({ ready: true });
    },
    semanticStart: () => {
      calls.start += 1;
      return overrides.semanticStart ? overrides.semanticStart() : Promise.resolve({ ready: false, job: { running: true } });
    },
    semanticStop: () => {
      calls.stop += 1;
      return overrides.semanticStop ? overrides.semanticStop() : Promise.resolve({ ready: false, job: { running: false } });
    },
    semanticEvaluation: (payload, opts) => {
      calls.evaluation.push({ payload, signal: opts?.signal });
      return overrides.semanticEvaluation ? overrides.semanticEvaluation(payload, opts) : Promise.resolve({ id: "eval-1" });
    },
    saveSemanticEvaluation: (id, judgments) => {
      calls.save.push({ id, judgments });
      return overrides.saveSemanticEvaluation
        ? overrides.saveSemanticEvaluation(id, judgments)
        : Promise.resolve({ id, judgments, complete: false });
    },
  };
  let nextTimerId = 1;
  const controller = createDiscoverController({
    api,
    getState: () => state,
    setState: (patch) => Object.assign(state, patch),
    setIntervalFn: (fn, ms) => {
      const id = nextTimerId++;
      calls.intervals.push({ id, fn, ms });
      return id;
    },
    clearIntervalFn: (id) => {
      calls.cleared.push(id);
    },
  });
  return { state, calls, controller };
}

test("refreshStatus skips when inactive and ignores late status response or error after hide or destroy", async () => {
  const queue = [];
  const { state, calls, controller } = makeHarness({
    semanticStatus: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });

  state.hidden = true;
  assert.equal(await controller.refreshStatus(), false);
  assert.equal(calls.status.length, 0);

  state.hidden = false;
  const pHideOk = controller.refreshStatus();
  state.hidden = true;
  queue.shift().resolve({ ready: true });
  assert.equal(await pHideOk, false);
  assert.equal(state.status, null);

  state.hidden = false;
  const pHideErr = controller.refreshStatus();
  state.hidden = true;
  queue.shift().reject(new Error("Status failed while hidden"));
  assert.equal(await pHideErr, false);
  assert.equal(state.statusError, "");

  state.hidden = false;
  const pDestroy = controller.refreshStatus();
  controller.destroy();
  queue.shift().resolve({ ready: true });
  assert.equal(await pDestroy, false);
  assert.equal(state.status, null);
});

test("status poll is skipped and late in-flight poll cannot overwrite status while start/stop is busy", async () => {
  const dPoll = deferred();
  const dStart = deferred();
  const { state, calls, controller } = makeHarness({
    semanticStatus: () => dPoll.promise,
    semanticStart: () => dStart.promise,
  });

  const poll = controller.refreshStatus();
  const start = controller.startIndex();
  assert.equal(state.jobBusy, true);
  assert.equal(calls.status[0].aborted, true);

  assert.equal(await controller.refreshStatus(), false);
  assert.equal(calls.status.length, 1);

  dPoll.resolve({ ready: false, job: { running: false, state: "not_started" } });
  assert.equal(await poll, false);
  assert.equal(state.status, null);

  dStart.resolve({ ready: false, job: { running: true, state: "preparing" } });
  assert.equal(await start, true);
  assert.equal(state.status.job.state, "preparing");
  assert.equal(state.jobBusy, false);
});

test("stale status poll serial cannot overwrite newer status poll", async () => {
  const queue = [];
  const { state, controller } = makeHarness({
    semanticStatus: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });

  const first = controller.refreshStatus();
  const second = controller.refreshStatus();
  queue[1].resolve({ active_generation: "newer" });
  assert.equal(await second, true);
  assert.equal(state.status.active_generation, "newer");

  queue[0].resolve({ active_generation: "older" });
  assert.equal(await first, false);
  assert.equal(state.status.active_generation, "newer");
});

test("start/stop failure triggers fallback refresh that preserves statusError until next regular poll", async () => {
  let statusResult = Promise.resolve({ ready: false, job: { running: false, state: "stopped" } });
  const { state, calls, controller } = makeHarness({
    semanticStart: () => Promise.reject(new Error("409 Conflict")),
    semanticStop: () => Promise.reject(new Error("503 Worker unavailable")),
    semanticStatus: () => statusResult,
  });

  assert.equal(await controller.startIndex(), false);
  assert.equal(calls.status.length, 1);
  assert.equal(state.status.job.state, "stopped");
  assert.equal(state.statusError, "409 Conflict");
  assert.equal(state.jobBusy, false);

  statusResult = Promise.reject(new Error("Status unavailable"));
  assert.equal(await controller.stopIndex(), false);
  assert.equal(calls.status.length, 2);
  assert.equal(state.statusError, "503 Worker unavailable");
  assert.equal(state.jobBusy, false);

  statusResult = Promise.resolve({ ready: false, job: { running: false, state: "stopped" } });
  assert.equal(await controller.refreshStatus(), true);
  assert.equal(state.statusError, "");
});

test("startIndex ignores post-destroy resolve/reject and honors serial precedence over error", async () => {
  const d1 = deferred();
  const { state, calls, controller } = makeHarness({
    semanticStart: () => d1.promise,
    semanticStatus: () => Promise.resolve({ ready: true }),
  });

  const p1 = controller.startIndex();
  controller.destroy();
  d1.resolve({ ready: true });
  assert.equal(await p1, false);
  assert.equal(state.status, null);
  assert.equal(state.jobBusy, true);

  const d2 = deferred();
  const h2 = makeHarness({ semanticStart: () => d2.promise });
  const p2 = h2.controller.startIndex();
  h2.controller.destroy();
  d2.reject(new Error("503 failed"));
  assert.equal(await p2, false);
  assert.equal(h2.state.statusError, "");
  assert.equal(h2.calls.status.length, 0);
  assert.equal(h2.state.jobBusy, true);

  const d3 = deferred();
  const h3 = makeHarness({
    semanticStart: () => d3.promise,
    semanticStatus: () => Promise.resolve({ ready: false, job: { running: false } }),
  });
  const p3 = h3.controller.startIndex();
  await h3.controller.refreshStatus({ force: true });
  d3.reject(new Error("Stale start error"));
  assert.equal(await p3, false);
  assert.equal(h3.state.statusError, "");
  assert.equal(h3.calls.status.length, 1);
  assert.equal(h3.state.jobBusy, false);

  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 1, currentSerial: 2, errorMessage: "Conflict" }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: true },
  );
});

test("queueSave ignores response/error after destroy, saveSerial bump, or switching evaluation id", async () => {
  const dDestroy = deferred();
  const h1 = makeHarness({ saveSemanticEvaluation: () => dDestroy.promise });
  h1.state.evaluation = { id: "eval-1", judgments: {}, complete: false };
  const pDestroy = h1.controller.rate("p1", 2);
  assert.equal(h1.state.saveBusy, true);
  await Promise.resolve();
  assert.equal(h1.calls.save.length, 1);
  h1.controller.destroy();
  dDestroy.resolve({ id: "eval-1", judgments: { p1: 2 }, complete: true });
  assert.equal(await pDestroy, false);
  assert.equal(h1.state.evaluation.complete, false);
  assert.equal(h1.state.saveBusy, true);
  assert.equal(h1.state.metricsFresh, false);

  const queue = [];
  const h2 = makeHarness({
    saveSemanticEvaluation: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });
  h2.state.evaluation = { id: "eval-1", judgments: {}, complete: false };
  const pOldErr = h2.controller.rate("p1", 1);
  const pNewOk = h2.controller.rate("p1", 3);
  await Promise.resolve();
  queue[0].reject(new Error("Old failure"));
  await pOldErr;
  assert.equal(h2.state.saveError, "");
  assert.equal(h2.state.saveBusy, true);
  await Promise.resolve();
  queue[1].resolve({ id: "eval-1", judgments: { p1: 3 }, complete: true });
  assert.equal(await pNewOk, true);
  assert.equal(h2.state.evaluation.judgments.p1, 3);
  assert.equal(h2.state.saveError, "");
  assert.equal(h2.state.metricsFresh, true);
  assert.equal(h2.state.saveBusy, false);

  const dSwitch = deferred();
  const h3 = makeHarness({ saveSemanticEvaluation: () => dSwitch.promise });
  h3.state.evaluation = { id: "eval-1", judgments: {}, complete: false };
  const pSwitch = h3.controller.rate("p1", 2);
  h3.state.evaluation = { id: "eval-2", judgments: {}, complete: false };
  dSwitch.resolve({ id: "eval-1", judgments: { p1: 2 }, complete: true });
  assert.equal(await pSwitch, false);
  assert.equal(h3.state.evaluation.id, "eval-2");
});

test("createEvaluation ignores response/error when tab hidden or superseded by a new search", async () => {
  const queue = [];
  const { state, controller } = makeHarness({
    semanticEvaluation: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });
  const submitted = { q: "lake", filters: {}, person: null, preview: false };

  const pHideOk = controller.createEvaluation(submitted);
  state.hidden = true;
  controller.onVisibilityChange(true, true);
  queue.shift().resolve({ id: "hidden-eval" });
  assert.equal(await pHideOk, false);
  assert.equal(state.evaluation, null);
  assert.equal(state.evaluationBusy, false);

  state.hidden = false;
  const pHideErr = controller.createEvaluation(submitted);
  state.hidden = true;
  queue.shift().reject(new Error("500 while hidden"));
  assert.equal(await pHideErr, false);
  assert.equal(state.evaluationError, "");
  assert.equal(state.evaluationBusy, false);

  state.hidden = false;
  const pSearchOk = controller.createEvaluation(submitted);
  controller.resetEvaluation();
  queue.shift().resolve({ id: "superseded-eval" });
  assert.equal(await pSearchOk, false);
  assert.equal(state.evaluation, null);
  assert.equal(state.evaluationBusy, false);

  const pSearchErr = controller.createEvaluation(submitted);
  controller.resetEvaluation();
  queue.shift().reject(new Error("500 after search"));
  assert.equal(await pSearchErr, false);
  assert.equal(state.evaluationError, "");
  assert.equal(state.evaluationBusy, false);
});

test("syncPolling registers and clears interval timer cleanly on hide and destroy", () => {
  const { state, calls, controller } = makeHarness();
  controller.syncPolling();
  controller.syncPolling();
  assert.equal(calls.intervals.length, 1);
  assert.equal(calls.intervals[0].ms, 5000);

  state.hidden = true;
  controller.syncPolling();
  assert.deepEqual(calls.cleared, [1]);

  state.hidden = false;
  controller.syncPolling();
  assert.equal(calls.intervals.length, 2);

  controller.destroy();
  assert.deepEqual(calls.cleared, [1, 2]);
});
