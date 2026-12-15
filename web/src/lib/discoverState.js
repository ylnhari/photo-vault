// Apply an async result only while its request remains current and the owning
// view is still active. This protects UI state when providers ignore aborts.
export function applyCurrentResult(request, isActive, value, apply) {
  if (!request.isCurrent() || !isActive()) return false;
  apply(value);
  return true;
}

export function canApplyStatus({ serial, currentSerial, active, busy = false, force = false }) {
  return active && serial === currentSerial && (!busy || force);
}

export function nextStatusError({ currentError, preserveError = false, failedError = "" }) {
  if (failedError) return preserveError && currentError ? currentError : failedError;
  return preserveError ? currentError : "";
}

export function canApplySave({ destroyed = false, currentId, id, serial, currentSerial }) {
  return !destroyed && currentId === id && serial === currentSerial;
}
