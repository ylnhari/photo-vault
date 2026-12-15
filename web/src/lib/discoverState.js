// Apply an async result only while its request remains current and the owning
// view is still active. This protects UI state when providers ignore aborts.
export function applyCurrentResult(request, isActive, value, apply) {
  if (!request.isCurrent() || !isActive()) return false;
  apply(value);
  return true;
}

export function isViewActive({ visible, hidden, destroyed }) {
  return Boolean(visible) && !hidden && !destroyed;
}

export function canApplyStatus({ serial, currentSerial, active, busy = false, force = false }) {
  return active && serial === currentSerial && (!busy || force);
}

export function nextStatusError({ currentError, preserveError = false, failedError = "" }) {
  if (failedError) return preserveError && currentError ? currentError : failedError;
  return preserveError ? currentError : "";
}

export function indexActionOutcome({ destroyed = false, serial = 0, currentSerial = 0, nextStatus = null, errorMessage = "" }) {
  if (destroyed) {
    return { applyStatus: false, nextStatus: null, setError: false, error: "", refresh: false, clearBusy: false };
  }
  const current = serial === currentSerial;
  if (errorMessage) {
    return {
      applyStatus: false,
      nextStatus: null,
      setError: current,
      error: current ? errorMessage : "",
      refresh: current,
      clearBusy: true,
    };
  }
  return {
    applyStatus: current,
    nextStatus: current ? nextStatus : null,
    setError: false,
    error: "",
    refresh: false,
    clearBusy: true,
  };
}

export function saveOutcome({ destroyed = false, currentId, id, serial, currentSerial, updated = null, errorMessage = "" }) {
  const current = !destroyed && currentId === id && serial === currentSerial;
  if (!current) {
    return { applyEvaluation: false, evaluation: null, setError: false, saveError: "", clearBusy: false };
  }
  if (errorMessage) {
    return { applyEvaluation: false, evaluation: null, setError: true, saveError: errorMessage, clearBusy: true };
  }
  return { applyEvaluation: true, evaluation: updated, setError: true, saveError: "", clearBusy: true };
}
