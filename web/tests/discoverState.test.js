import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { CONTROLLER_STATE_KEYS, createDiscoverController } from "../src/lib/discoverController.js";
import { indexActionOutcome } from "../src/lib/discoverState.js";

const testDir = dirname(fileURLToPath(import.meta.url));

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
  const observedReads = new Set();
  const observedWrites = new Set();
  const stateProxy = new Proxy(state, {
    get(target, prop) {
      if (typeof prop === "string") observedReads.add(prop);
      return target[prop];
    },
  });
  let nextTimerId = 1;
  const controller = createDiscoverController({
    api,
    getState: () => stateProxy,
    setState: (patch) => {
      for (const key of Object.keys(patch)) observedWrites.add(key);
      Object.assign(state, patch);
    },
    setIntervalFn: (fn, ms) => {
      const id = nextTimerId++;
      calls.intervals.push({ id, fn, ms });
      return id;
    },
    clearIntervalFn: (id) => {
      calls.cleared.push(id);
    },
  });
  return { state, calls, controller, observedReads, observedWrites };
}

test("DiscoverTab.svelte wrapper provides every state key read or written by discoverController", async () => {
  const tabSource = readFileSync(resolve(testDir, "../src/lib/DiscoverTab.svelte"), "utf8");
  const getStateBlock = tabSource.match(/getState:\s*\(\)\s*=>\s*\(\{([\s\S]*?)\}\),/)?.[1] || "";
  const setStateBlock = tabSource.match(/setState:\s*\(patch\)\s*=>\s*\{([\s\S]*?)\n\s*\},/)?.[1] || "";

  for (const key of CONTROLLER_STATE_KEYS.read) {
    assert.match(getStateBlock, new RegExp(`\\b${key}\\b`), `getState missing ${key}`);
  }
  for (const key of CONTROLLER_STATE_KEYS.write) {
    assert.match(setStateBlock, new RegExp(`"${key}"\\s+in\\s+patch`), `setState missing ${key}`);
  }

  const { state, controller, observedReads, observedWrites } = makeHarness();
  await controller.refreshStatus();
  await controller.startIndex();
  await controller.createEvaluation({ q: "lake", filters: {}, person: null, preview: false });
  state.evaluation = { id: "eval-1", judgments: {}, complete: false };
  await controller.rate("p1", 2);
  state.evaluation = { id: "eval-1", judgments: { p1: 2 }, complete: true };
  state.editingRatings = true;
  await controller.rate("p1", 3);
  await controller.retrySaveRatings();
  controller.resetEvaluation();
  controller.onVisibilityChange(true, true);
  controller.destroy();

  assert.ok(observedReads.has("editingRatings"), "expected editingRatings to be observed");
  for (const key of observedReads) {
    assert.ok(CONTROLLER_STATE_KEYS.read.includes(key), `CONTROLLER_STATE_KEYS.read missing ${key}`);
  }
  for (const key of observedWrites) {
    assert.ok(CONTROLLER_STATE_KEYS.write.includes(key), `CONTROLLER_STATE_KEYS.write missing ${key}`);
  }
});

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
  assert.equal(calls.status[2].aborted, true);
  queue.shift().resolve({ ready: true });
  assert.equal(await pDestroy, false);
  assert.equal(state.status, null);
});

test("status poll is blocked when jobBusy becomes true mid-flight unless forced", async () => {
  const dPoll = deferred();
  const { state, controller } = makeHarness({
    semanticStatus: () => dPoll.promise,
  });

  const poll = controller.refreshStatus();
  state.jobBusy = true;
  dPoll.resolve({ ready: true });
  assert.equal(await poll, false);
  assert.equal(state.status, null);

  const dForced = deferred();
  const h2 = makeHarness({ semanticStatus: () => dForced.promise });
  h2.state.jobBusy = true;
  const forced = h2.controller.refreshStatus({ force: true });
  dForced.resolve({ ready: false, job: { running: false } });
  assert.equal(await forced, true);
  assert.deepEqual(h2.state.status, { ready: false, job: { running: false } });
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

test("stale status poll serial cannot overwrite status or show error, and AbortError is ignored", async () => {
  const queue = [];
  const { state, calls, controller } = makeHarness({
    semanticStatus: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });

  const first = controller.refreshStatus();
  const second = controller.refreshStatus();
  assert.equal(calls.status[0].aborted, true);
  queue[1].resolve({ active_generation: "newer" });
  assert.equal(await second, true);
  assert.equal(state.status.active_generation, "newer");

  queue[0].resolve({ active_generation: "older" });
  assert.equal(await first, false);
  assert.equal(state.status.active_generation, "newer");

  const staleErrPoll = controller.refreshStatus();
  const newerPoll = controller.refreshStatus();
  queue[3].resolve({ active_generation: "latest" });
  assert.equal(await newerPoll, true);
  queue[2].reject(new Error("Stale poll failure"));
  assert.equal(await staleErrPoll, false);
  assert.equal(state.statusError, "");

  const abortPoll = controller.refreshStatus();
  queue[4].reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
  assert.equal(await abortPoll, false);
  assert.equal(state.statusError, "");
});

test("start/stop failure triggers fallback refresh preserving statusError, and concurrent start/stop is ignored", async () => {
  const dStart = deferred();
  const hBusy = makeHarness({ semanticStart: () => dStart.promise });
  const pendingStart = hBusy.controller.startIndex();
  assert.equal(await hBusy.controller.startIndex(), false);
  assert.equal(await hBusy.controller.stopIndex(), false);
  assert.equal(hBusy.calls.start, 1);
  assert.equal(hBusy.calls.stop, 0);
  dStart.resolve({ ready: true });
  await pendingStart;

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

test("startIndex/stopIndex check destroy when jobBusy=false and honor serial check on late success", async () => {
  const hFresh = makeHarness();
  hFresh.controller.destroy();
  assert.equal(await hFresh.controller.startIndex(), false);
  assert.equal(await hFresh.controller.stopIndex(), false);
  assert.equal(hFresh.calls.start, 0);
  assert.equal(hFresh.calls.stop, 0);
  assert.equal(hFresh.state.jobBusy, false);

  const d1 = deferred();
  const { state, controller } = makeHarness({
    semanticStart: () => d1.promise,
    semanticStatus: () => Promise.resolve({ ready: true }),
  });

  const p1 = controller.startIndex();
  controller.destroy();
  assert.equal(await controller.startIndex(), false);
  assert.equal(await controller.stopIndex(), false);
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

  const d4 = deferred();
  const h4 = makeHarness({
    semanticStart: () => d4.promise,
    semanticStatus: () => Promise.resolve({ ready: true, job: { running: false, state: "complete" } }),
  });
  const p4 = h4.controller.startIndex();
  await h4.controller.refreshStatus({ force: true });
  d4.resolve({ ready: false, job: { running: true, state: "preparing" } });
  assert.equal(await p4, false);
  assert.deepEqual(h4.state.status, { ready: true, job: { running: false, state: "complete" } });
  assert.equal(h4.state.jobBusy, false);

  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 1, currentSerial: 2, nextStatus: { ready: true } }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: true },
  );
  assert.deepEqual(
    indexActionOutcome({ destroyed: false, serial: 1, currentSerial: 2, errorMessage: "Conflict" }),
    { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: true },
  );
});

test("queueSave and retrySaveRatings honor complete, saveBusy, destroy, saveSerial, and evaluation id", async () => {
  const dDestroy = deferred();
  const h1 = makeHarness({ saveSemanticEvaluation: () => dDestroy.promise });
  h1.state.evaluation = { id: "eval-1", judgments: { p1: 1 }, complete: true };
  assert.equal(h1.controller.rate("p1", 2), false);
  assert.equal(h1.calls.save.length, 0);

  h1.state.editingRatings = true;
  const pDestroy = h1.controller.rate("p1", 2);
  assert.equal(h1.state.saveBusy, true);
  assert.equal(h1.controller.retrySaveRatings(), false);
  await Promise.resolve();
  assert.equal(h1.calls.save.length, 1);
  h1.controller.destroy();
  assert.equal(h1.controller.rate("p1", 3), false);
  dDestroy.resolve({ id: "eval-1", judgments: { p1: 2 }, complete: true, serverUpdated: true });
  assert.equal(await pDestroy, false);
  assert.equal(h1.state.evaluation.serverUpdated, undefined);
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

  h2.state.evaluation = { id: "eval-1", judgments: { p1: 3 }, complete: false };
  const pRetry = h2.controller.retrySaveRatings();
  assert.equal(h2.state.saveBusy, true);
  await Promise.resolve();
  queue[2].resolve({ id: "eval-1", judgments: { p1: 3 }, complete: true });
  assert.equal(await pRetry, true);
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

  const hRetryDead = makeHarness();
  assert.equal(hRetryDead.controller.retrySaveRatings(), false);
  hRetryDead.state.evaluation = { id: "eval-1", judgments: { p1: 2 }, complete: false };
  hRetryDead.state.saveBusy = false;
  hRetryDead.controller.destroy();
  assert.equal(hRetryDead.controller.retrySaveRatings(), false);
  assert.equal(hRetryDead.calls.save.length, 0);
  assert.equal(hRetryDead.state.saveBusy, false);

  const dFirstSave = deferred();
  const hQueuedDestroy = makeHarness({ saveSemanticEvaluation: () => dFirstSave.promise });
  hQueuedDestroy.state.evaluation = { id: "eval-1", judgments: {}, complete: false };
  const pFirstQueued = hQueuedDestroy.controller.rate("p1", 1);
  const pSecondQueued = hQueuedDestroy.controller.rate("p1", 2);
  await Promise.resolve();
  assert.equal(hQueuedDestroy.calls.save.length, 1);
  hQueuedDestroy.controller.destroy();
  dFirstSave.resolve({ id: "eval-1", judgments: { p1: 1 }, complete: false });
  assert.equal(await pFirstQueued, false);
  assert.equal(await pSecondQueued, false);
  assert.equal(hQueuedDestroy.calls.save.length, 1);
});

test("createEvaluation enforces entry guards, double-submit, AbortError, hidden tab, visibility cancel, and superseded finally", async () => {
  const queue = [];
  const { state, calls, controller } = makeHarness({
    semanticEvaluation: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });
  const submitted = { q: "lake", filters: {}, person: null, preview: false };

  assert.equal(await controller.createEvaluation(null), false);
  state.searchBusy = true;
  assert.equal(await controller.createEvaluation(submitted), false);
  state.searchBusy = false;
  state.searchError = "Search failed";
  assert.equal(await controller.createEvaluation(submitted), false);
  state.searchError = "";
  assert.equal(calls.evaluation.length, 0);

  // Double-submit while evaluationBusy is true must be ignored without cancelling first request
  const pFirst = controller.createEvaluation(submitted);
  assert.equal(state.evaluationBusy, true);
  assert.equal(await controller.createEvaluation(submitted), false);
  assert.equal(calls.evaluation.length, 1);
  assert.equal(calls.evaluation[0].signal.aborted, false);
  queue.shift().resolve({ id: "eval-first" });
  assert.equal(await pFirst, true);
  assert.deepEqual(state.evaluation, { id: "eval-first" });
  assert.equal(state.evaluationBusy, false);

  // (a) Tab hidden via state.hidden=true ONLY (gate NOT cancelled) -> resolve still ignored via isActive
  state.evaluation = null;
  const pHiddenOnly = controller.createEvaluation(submitted);
  state.hidden = true;
  assert.equal(calls.evaluation[1].signal.aborted, false);
  queue.shift().resolve({ id: "hidden-only-eval" });
  assert.equal(await pHiddenOnly, false);
  assert.equal(state.evaluation, null);
  assert.equal(state.evaluationBusy, false);

  // (b) onVisibilityChange cancel path alone (switched away and back, tab active again) -> cancelled stale response ignored
  state.hidden = false;
  const pVisCancel = controller.createEvaluation(submitted);
  controller.onVisibilityChange(true, true);
  assert.equal(calls.evaluation[2].signal.aborted, true);
  controller.onVisibilityChange(true, false);
  queue.shift().resolve({ id: "stale-after-return" });
  assert.equal(await pVisCancel, false);
  assert.equal(state.evaluation, null);
  assert.equal(state.evaluationBusy, false);

  // Hidden-tab rejection (non-AbortError) must not show evaluationError
  const pHideErr = controller.createEvaluation(submitted);
  state.hidden = true;
  queue.shift().reject(new Error("500 while hidden"));
  assert.equal(await pHideErr, false);
  assert.equal(state.evaluationError, "");
  assert.equal(state.evaluationBusy, false);

  // AbortError rejection must not show evaluationError
  state.hidden = false;
  const pAbortErr = controller.createEvaluation(submitted);
  queue.shift().reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
  assert.equal(await pAbortErr, false);
  assert.equal(state.evaluationError, "");
  assert.equal(state.evaluationBusy, false);

  // Superseded request's finally must NOT clear evaluationBusy of a newer in-flight evaluation,
  // and superseded request's non-AbortError rejection must NOT show evaluationError on an active tab
  const pOld = controller.createEvaluation(submitted);
  controller.resetEvaluation();
  assert.equal(calls.evaluation[5].signal.aborted, true);
  const pNew = controller.createEvaluation(submitted);
  assert.equal(state.evaluationBusy, true);
  queue.shift().resolve({ id: "old-eval" });
  assert.equal(await pOld, false);
  assert.equal(state.evaluationBusy, true);
  queue.shift().resolve({ id: "new-eval" });
  assert.equal(await pNew, true);
  assert.deepEqual(state.evaluation, { id: "new-eval" });
  assert.equal(state.evaluationBusy, false);

  state.evaluation = null;
  const pSupersededErr = controller.createEvaluation(submitted);
  controller.resetEvaluation();
  const pNewerOk = controller.createEvaluation(submitted);
  assert.equal(state.evaluationBusy, true);
  queue.shift().reject(new Error("Old 500 error"));
  assert.equal(await pSupersededErr, false);
  assert.equal(state.evaluationError, "");
  assert.equal(state.evaluationBusy, true);
  queue.shift().resolve({ id: "newer-eval" });
  assert.equal(await pNewerOk, true);
  assert.deepEqual(state.evaluation, { id: "newer-eval" });
  assert.equal(state.evaluationBusy, false);

  // Destroy while createEvaluation is in flight aborts signal and skips post-destroy state writes
  const dDestroyEval = deferred();
  const hDestroyEval = makeHarness({ semanticEvaluation: () => dDestroyEval.promise });
  const pDestroyEval = hDestroyEval.controller.createEvaluation(submitted);
  assert.equal(hDestroyEval.state.evaluationBusy, true);
  assert.equal(hDestroyEval.calls.evaluation[0].signal.aborted, false);
  hDestroyEval.controller.destroy();
  assert.equal(hDestroyEval.calls.evaluation[0].signal.aborted, true);
  dDestroyEval.resolve({ id: "post-destroy-eval" });
  assert.equal(await pDestroyEval, false);
  assert.equal(hDestroyEval.state.evaluation, null);
  assert.equal(hDestroyEval.state.evaluationBusy, true);
  assert.equal(await hDestroyEval.controller.createEvaluation(submitted), false);
});

test("syncPolling registers, fires, aborts on hide, and clears interval on destroy", async () => {
  const queue = [];
  const { state, calls, controller } = makeHarness({
    semanticStatus: () => {
      const d = deferred();
      queue.push(d);
      return d.promise;
    },
  });

  controller.syncPolling();
  assert.equal(calls.intervals.length, 1);
  assert.equal(calls.intervals[0].ms, 5000);
  assert.equal(calls.status.length, 1);
  queue.shift().resolve({ ready: true });

  controller.syncPolling();
  assert.equal(calls.intervals.length, 1);
  assert.equal(calls.status.length, 2);
  queue.shift().resolve({ ready: true });

  calls.intervals[0].fn();
  assert.equal(calls.status.length, 3);

  state.hidden = true;
  controller.syncPolling();
  assert.deepEqual(calls.cleared, [1]);
  assert.equal(calls.status[2].aborted, true);
  queue.shift().resolve({ ready: false });

  state.hidden = false;
  controller.syncPolling();
  assert.equal(calls.intervals.length, 2);
  assert.equal(calls.status.length, 4);

  controller.destroy();
  assert.deepEqual(calls.cleared, [1, 2]);
  assert.equal(calls.status[3].aborted, true);
  queue.shift().resolve({ ready: false });
});
