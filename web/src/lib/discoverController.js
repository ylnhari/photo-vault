import { createRequestGate } from "./requestGate.js";
import {
  applyCurrentResult,
  canApplyStatus,
  indexActionOutcome,
  isViewActive,
  nextStatusError,
  saveOutcome,
} from "./discoverState.js";

export const CONTROLLER_STATE_KEYS = {
  read: [
    "visible",
    "hidden",
    "destroyed",
    "jobBusy",
    "statusError",
    "evaluation",
    "editingRatings",
    "saveBusy",
    "searchBusy",
    "searchError",
    "evaluationBusy",
  ],
  write: [
    "status",
    "statusError",
    "jobBusy",
    "evaluation",
    "evaluationBusy",
    "evaluationError",
    "editingRatings",
    "metricsFresh",
    "saveBusy",
    "saveError",
  ],
};

export function createDiscoverController({
  api,
  explain = (error) => error?.message || "The request could not be completed.",
  getState,
  setState,
  evaluationGate = createRequestGate(),
  setIntervalFn = setInterval,
  clearIntervalFn = clearInterval,
}) {
  let destroyed = false;
  let statusSerial = 0;
  let saveSerial = 0;
  let statusController = null;
  let pollTimer = null;
  let saving = Promise.resolve();

  const isDestroyed = () => destroyed || Boolean(getState().destroyed);
  const isActive = () => {
    const state = getState();
    return isViewActive({
      visible: state.visible,
      hidden: state.hidden,
      destroyed: isDestroyed(),
    });
  };

  async function refreshStatus({ force = false, preserveError = false } = {}) {
    const state = getState();
    if (!isActive() || (!force && state.jobBusy)) return false;
    const serial = ++statusSerial;
    statusController?.abort();
    statusController = new AbortController();
    try {
      const next = await api.semanticStatus({ signal: statusController.signal });
      const latest = getState();
      if (canApplyStatus({
        serial,
        currentSerial: statusSerial,
        active: isActive(),
        busy: latest.jobBusy,
        force,
      })) {
        setState({
          status: next,
          statusError: nextStatusError({ currentError: latest.statusError, preserveError }),
        });
        return true;
      }
      return false;
    } catch (error) {
      const latest = getState();
      if (canApplyStatus({
        serial,
        currentSerial: statusSerial,
        active: isActive(),
        busy: latest.jobBusy,
        force,
      }) && error?.name !== "AbortError") {
        setState({
          statusError: nextStatusError({
            currentError: latest.statusError,
            preserveError,
            failedError: explain(error),
          }),
        });
      }
      return false;
    }
  }

  function syncPolling() {
    if (isActive()) {
      void refreshStatus();
      if (!pollTimer) pollTimer = setIntervalFn(() => { void refreshStatus(); }, 5000);
    } else {
      if (pollTimer) clearIntervalFn(pollTimer);
      pollTimer = null;
      statusController?.abort();
    }
  }

  async function runIndexAction(action) {
    if (getState().jobBusy || isDestroyed()) return false;
    setState({ jobBusy: true, statusError: "" });
    const serial = ++statusSerial;
    statusController?.abort();
    let outcome;
    try {
      const next = await action();
      outcome = indexActionOutcome({
        destroyed: isDestroyed(),
        serial,
        currentSerial: statusSerial,
        nextStatus: next,
      });
    } catch (error) {
      outcome = indexActionOutcome({
        destroyed: isDestroyed(),
        serial,
        currentSerial: statusSerial,
        errorMessage: explain(error),
      });
    }
    if (outcome.applyStatus) setState({ status: outcome.nextStatus });
    if (outcome.setError) setState({ statusError: outcome.error });
    if (outcome.refresh) await refreshStatus({ force: true, preserveError: true });
    if (outcome.clearBusy && !isDestroyed()) setState({ jobBusy: false });
    return outcome.applyStatus;
  }

  const startIndex = () => runIndexAction(() => api.semanticStart());
  const stopIndex = () => runIndexAction(() => api.semanticStop());

  async function createEvaluation(submitted) {
    const state = getState();
    if (!submitted || state.evaluationBusy || state.searchBusy || state.searchError || isDestroyed()) {
      return false;
    }
    const request = evaluationGate.begin();
    saveSerial += 1;
    setState({
      evaluationBusy: true,
      evaluationError: "",
      saveBusy: false,
      saveError: "",
      evaluation: null,
      editingRatings: false,
      metricsFresh: true,
    });
    try {
      const payload = {
        q: submitted.q,
        filters: { ...submitted.filters },
        person: submitted.person,
        ...(submitted.generation ? { generation: submitted.generation } : {}),
        preview: submitted.preview,
      };
      const created = await api.semanticEvaluation(payload, { signal: request.signal });
      return applyCurrentResult(request, isActive, created, (value) => {
        setState({ evaluation: value, metricsFresh: true });
      });
    } catch (error) {
      if (request.isCurrent() && isActive() && error?.name !== "AbortError") {
        setState({ evaluationError: explain(error) });
      }
      return false;
    } finally {
      if (request.isCurrent() && !isDestroyed()) {
        setState({ evaluationBusy: false });
      }
    }
  }

  function queueSave(id, judgments, serial) {
    saving = saving.then(async () => {
      if (isDestroyed()) return false;
      let outcome;
      try {
        const updated = await api.saveSemanticEvaluation(id, judgments);
        outcome = saveOutcome({
          destroyed: isDestroyed(),
          currentId: getState().evaluation?.id,
          id,
          serial,
          currentSerial: saveSerial,
          updated,
        });
      } catch (error) {
        outcome = saveOutcome({
          destroyed: isDestroyed(),
          currentId: getState().evaluation?.id,
          id,
          serial,
          currentSerial: saveSerial,
          errorMessage: `Your rating could not be saved. ${explain(error)}`,
        });
      }
      const patch = {};
      if (outcome.applyEvaluation) {
        patch.evaluation = outcome.evaluation;
        patch.metricsFresh = true;
      }
      if (outcome.setError) patch.saveError = outcome.saveError;
      if (outcome.clearBusy) patch.saveBusy = false;
      if (Object.keys(patch).length > 0) setState(patch);
      return outcome.applyEvaluation;
    });
    return saving;
  }

  function rate(photoId, value) {
    const state = getState();
    const current = state.evaluation;
    if (!current || (current.complete && !state.editingRatings) || isDestroyed()) return false;
    const nextJudgments = { ...current.judgments, [photoId]: value };
    setState({
      evaluation: { ...current, judgments: nextJudgments },
      saveBusy: true,
      saveError: "",
      metricsFresh: false,
    });
    const serial = ++saveSerial;
    return queueSave(current.id, nextJudgments, serial);
  }

  function retrySaveRatings() {
    const state = getState();
    const current = state.evaluation;
    if (!current || state.saveBusy || isDestroyed()) return false;
    setState({ saveBusy: true, saveError: "" });
    const serial = ++saveSerial;
    return queueSave(current.id, { ...current.judgments }, serial);
  }

  function resetEvaluation() {
    evaluationGate.cancel();
    saveSerial += 1;
    if (isDestroyed()) return;
    setState({
      evaluationBusy: false,
      evaluationError: "",
      saveBusy: false,
      saveError: "",
      evaluation: null,
      editingRatings: false,
      metricsFresh: true,
    });
  }

  function onVisibilityChange(isVisible, isHidden) {
    if (!isVisible || isHidden) {
      evaluationGate.cancel();
      if (!isDestroyed()) setState({ evaluationBusy: false });
    }
    syncPolling();
  }

  function destroy() {
    destroyed = true;
    statusSerial += 1;
    saveSerial += 1;
    evaluationGate.cancel();
    statusController?.abort();
    if (pollTimer) clearIntervalFn(pollTimer);
    pollTimer = null;
  }

  return {
    refreshStatus,
    syncPolling,
    startIndex,
    stopIndex,
    createEvaluation,
    rate,
    retrySaveRatings,
    resetEvaluation,
    onVisibilityChange,
    destroy,
  };
}
