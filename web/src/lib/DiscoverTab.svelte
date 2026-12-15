<script>
  import { createEventDispatcher, onDestroy, onMount } from "svelte";
  import { api } from "./api.js";
  import PhotoGrid from "./PhotoGrid.svelte";
  import { createRequestGate } from "./requestGate.js";
  import {
    applyCurrentResult, canApplyStatus, indexActionOutcome, isViewActive,
    nextStatusError, saveOutcome,
  } from "./discoverState.js";

  export let visible = false;
  const dispatch = createEventDispatcher();
  const modes = [
    ["combined", "All clues"], ["image", "Visual details"], ["caption", "Descriptions"],
    ["joint", "Photo + description"], ["lexical", "Text matches"],
  ];
  const ratingLabels = ["Irrelevant", "Weak", "Relevant", "Exact"];

  let query = "";
  let mode = "combined";
  let year = "";
  let mediaType = "";
  let person = "";
  let preview = false;
  let submitted = null;
  let results = [];
  let searchMeta = null;
  let searchBusy = false;
  let searchError = "";
  let status = null;
  let statusError = "";
  let jobBusy = false;
  let evaluationBusy = false;
  let evaluationError = "";
  let evaluation = null;
  let editingRatings = false;
  let metricsFresh = true;
  let saveBusy = false;
  let saveError = "";
  let pollTimer = null;
  let searchController = null;
  let statusController = null;
  let requestSerial = 0;
  let statusSerial = 0;
  let saving = Promise.resolve();
  let saveSerial = 0;
  let destroyed = false;
  const evaluationGate = createRequestGate();

  $: filters = {
    ...(year.trim() ? { year: year.trim() } : {}),
    ...(mediaType ? { media_type: mediaType } : {}),
  };
  $: job = status?.job || {};
  $: jobOutcome = !job.running && /(fail|stop|incomplete|cancel|error)/i.test(`${job.state || ""} ${job.phase || ""}`);
  $: index = status?.index || {};
  $: coverage = searchMeta && Number(searchMeta.total) > 0
    ? Math.min(100, Math.round((Number(searchMeta.indexed) / Number(searchMeta.total)) * 100))
    : 0;
  $: canEvaluate = !!submitted && !evaluationBusy && !searchBusy && !searchError;

  function requestPayload() {
    return {
      q: query.trim(), mode, filters: { ...filters }, person: person.trim() || null,
      top_k: 60, preview,
    };
  }

  function methodLabel(method) {
    return modes.find(([value]) => value === method)?.[1] || "Search method";
  }

  async function runSearch() {
    const q = query.trim();
    if (!q) {
      searchError = "Enter a description to search your library.";
      return;
    }
    const serial = ++requestSerial;
    evaluationGate.cancel();
    evaluationBusy = false;
    searchController?.abort();
    searchController = new AbortController();
    searchBusy = true;
    searchError = "";
    evaluationError = "";
    saveSerial += 1;
    saveBusy = false;
    saveError = "";
    evaluation = null;
    editingRatings = false;
    metricsFresh = true;
    results = [];
    searchMeta = null;
    const payload = requestPayload();
    const context = { ...payload, q };
    submitted = context;
    try {
      const response = await api.semanticSearch(payload, { signal: searchController.signal });
      if (destroyed || serial !== requestSerial) return;
      results = Array.isArray(response.results) ? response.results : [];
      searchMeta = response;
      submitted = { ...context, generation: response.generation };
    } catch (error) {
      if (serial === requestSerial && error.name !== "AbortError") searchError = explain(error);
    } finally {
      if (serial === requestSerial) searchBusy = false;
    }
  }

  function explain(error) {
    const message = error?.message || "The request could not be completed.";
    if (/503|model|index|ready/i.test(message)) return `${message} Check indexing status below, then try again.`;
    if (/422|filter|unsupported/i.test(message)) return `${message} Review the year, media type, and person filters.`;
    return message;
  }

  const isActive = () => isViewActive({ visible, hidden: document.hidden, destroyed });

  async function refreshStatus({ force = false, preserveError = false } = {}) {
    if (!isActive() || (!force && jobBusy)) return;
    const serial = ++statusSerial;
    statusController?.abort();
    statusController = new AbortController();
    try {
      const next = await api.semanticStatus({ signal: statusController.signal });
      if (canApplyStatus({
        serial, currentSerial: statusSerial,
        active: isActive(), busy: jobBusy, force,
      })) {
        status = next;
        statusError = nextStatusError({ currentError: statusError, preserveError });
      }
    } catch (error) {
      if (canApplyStatus({
        serial, currentSerial: statusSerial,
        active: isActive(), busy: jobBusy, force,
      }) && error.name !== "AbortError") {
        statusError = nextStatusError({
          currentError: statusError, preserveError, failedError: explain(error),
        });
      }
    }
  }

  function syncPolling() {
    const shouldPoll = isActive();
    if (shouldPoll) {
      void refreshStatus();
      if (!pollTimer) pollTimer = setInterval(() => refreshStatus(), 5000);
    } else {
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = null;
      statusController?.abort();
    }
  }

  async function runIndexAction(action) {
    if (jobBusy || destroyed) return;
    jobBusy = true;
    statusError = "";
    const serial = ++statusSerial;
    statusController?.abort();
    let outcome;
    try {
      const next = await action();
      outcome = indexActionOutcome({ destroyed, serial, currentSerial: statusSerial, nextStatus: next });
    } catch (error) {
      outcome = indexActionOutcome({ destroyed, serial, currentSerial: statusSerial, errorMessage: explain(error) });
    }
    if (outcome.applyStatus) status = outcome.nextStatus;
    if (outcome.setError) statusError = outcome.error;
    if (outcome.refresh) await refreshStatus({ force: true, preserveError: true });
    if (outcome.clearBusy && !destroyed) jobBusy = false;
  }

  const startIndex = () => runIndexAction(() => api.semanticStart());
  const stopIndex = () => runIndexAction(() => api.semanticStop());

  async function createEvaluation() {
    if (!canEvaluate) return;
    const request = evaluationGate.begin();
    evaluationBusy = true;
    evaluationError = "";
    saveSerial += 1;
    saveBusy = false;
    saveError = "";
    evaluation = null;
    editingRatings = false;
    try {
      const payload = {
        q: submitted.q, filters: { ...submitted.filters }, person: submitted.person,
        ...(submitted.generation ? { generation: submitted.generation } : {}),
        preview: submitted.preview,
      };
      const created = await api.semanticEvaluation(payload, { signal: request.signal });
      applyCurrentResult(request, isActive, created, (value) => {
        evaluation = value;
        metricsFresh = true;
      });
    } catch (error) {
      if (request.isCurrent() && error.name !== "AbortError") evaluationError = explain(error);
    } finally {
      if (request.isCurrent()) evaluationBusy = false;
    }
  }

  function rate(photoId, value) {
    if (!evaluation || (evaluation.complete && !editingRatings)) return;
    const nextJudgments = { ...evaluation.judgments, [photoId]: value };
    evaluation = { ...evaluation, judgments: nextJudgments };
    saveBusy = true;
    saveError = "";
    metricsFresh = false;
    const id = evaluation.id;
    const serial = ++saveSerial;
    queueSave(id, nextJudgments, serial);
  }

  function queueSave(id, judgments, serial) {
    saving = saving.then(async () => {
      if (destroyed) return;
      let outcome;
      try {
        const updated = await api.saveSemanticEvaluation(id, judgments);
        outcome = saveOutcome({
          destroyed, currentId: evaluation?.id, id, serial, currentSerial: saveSerial, updated,
        });
      } catch (error) {
        outcome = saveOutcome({
          destroyed, currentId: evaluation?.id, id, serial, currentSerial: saveSerial,
          errorMessage: `Your rating could not be saved. ${explain(error)}`,
        });
      }
      if (outcome.applyEvaluation) {
        evaluation = outcome.evaluation;
        metricsFresh = true;
      }
      if (outcome.setError) saveError = outcome.saveError;
      if (outcome.clearBusy) saveBusy = false;
    });
  }

  function retrySaveRatings() {
    if (!evaluation || saveBusy) return;
    saveBusy = true;
    saveError = "";
    const serial = ++saveSerial;
    queueSave(evaluation.id, { ...evaluation.judgments }, serial);
  }

  function openPhoto(photo, pool) {
    dispatch("select", { id: photo.id, ids: pool.map((item) => item.id), photos: pool });
  }

  function onVisibilityChange() { syncPolling(); }

  onMount(() => {
    document.addEventListener("visibilitychange", onVisibilityChange);
    syncPolling();
  });
  onDestroy(() => {
    destroyed = true;
    requestSerial++;
    statusSerial++;
    saveSerial++;
    evaluationGate.cancel();
    searchController?.abort();
    statusController?.abort();
    if (pollTimer) clearInterval(pollTimer);
    document.removeEventListener("visibilitychange", onVisibilityChange);
  });

  $: if (typeof document !== "undefined") syncPollingOnVisibility(visible, document.hidden);
  let lastVisibility = "";
  function syncPollingOnVisibility(isVisible, isHidden) {
    const key = `${isVisible}:${isHidden}`;
    if (key === lastVisibility) return;
    lastVisibility = key;
    if (!isVisible || isHidden) {
      evaluationGate.cancel();
      evaluationBusy = false;
    }
    syncPolling();
  }
</script>

<div class="discover-page">
  <header class="page-heading">
    <div>
      <p class="eyebrow">Local search</p>
      <h1>Discover</h1>
      <p class="intro">Describe a moment and find it across your indexed photos and videos.</p>
    </div>
    <span class="local-badge"><i aria-hidden="true"></i> Stays on this device</span>
  </header>

  <section class="search-card" aria-label="Search your library">
    <form on:submit|preventDefault={runSearch}>
      <label class="query-label" for="discover-query">What are you looking for?</label>
      <div class="query-row">
        <input id="discover-query" bind:value={query} placeholder="e.g. evening lights at the beach" autocomplete="off" />
        <button class="primary" type="submit" disabled={searchBusy || !query.trim()}>{searchBusy ? "Searching…" : "Search"}</button>
      </div>
      <div class="options-row">
        <fieldset class="mode-picker">
          <legend>Search style</legend>
          {#each modes as [value, label]}
            <label class="mode-option" class:selected={mode === value}>
              <input type="radio" name="discover-mode" value={value} bind:group={mode} />{label}
            </label>
          {/each}
        </fieldset>
        <div class="filters">
          <label>Year <input class="small-input" inputmode="numeric" maxlength="4" bind:value={year} placeholder="Any" /></label>
          <label>Media
            <select bind:value={mediaType}>
              <option value="">All types</option><option value="image">Photos</option><option value="video">Videos</option>
            </select>
          </label>
          <label>Person <input class="person-input" bind:value={person} placeholder="Any person" /></label>
        </div>
      </div>
      <label class="preview-toggle"><input type="checkbox" bind:checked={preview} /><span>Search available items while indexing</span></label>
    </form>
  </section>

  {#if status || statusError}
    <section class="index-card" aria-label="Local search index">
      <div class="index-copy">
        <div class="index-topline"><span class:online={status?.ready} class="status-dot"></span>
          <b>{job.running ? (status?.ready ? "Refreshing search index" : "Indexing your library") : jobOutcome ? `Index update ${job.state || job.phase}` : status?.ready ? "Search index ready" : "Search index not ready"}</b>
        </div>
        <p>{#if job.running}{job.phase || job.state || "Working"} · {Number(job.done) || 0} of {Number(job.total) || 0} processed · {Number(job.failed) || 0} failed
          {:else if jobOutcome}{job.phase || job.state} · {Number(job.done) || 0} of {Number(job.total) || 0} processed · {Number(job.failed) || 0} failed
          {:else}{Number(index.total) || 0} items indexed ({Number(index.photos) || 0} photos · {Number(index.videos) || 0} videos){/if}</p>
        {#if jobOutcome && status?.ready}<p class="retained-index">Ready search index remains available: {Number(index.total) || 0} items ({Number(index.photos) || 0} photos · {Number(index.videos) || 0} videos).</p>{/if}
        {#if job.total > 0}<div class="progress-track"><span style={`width:${Math.min(100, Math.round((job.done / job.total) * 100))}%`}></span></div>{/if}
        {#if status?.stale}<p class="refresh-note">Your library changed since this index was built. Refresh the index to include the latest changes.</p>{/if}
      </div>
      <div class="index-actions">
        {#if job.running}<button class="quiet danger" on:click={stopIndex} disabled={jobBusy}>{jobBusy ? "Please wait…" : "Stop"}</button>
        {:else}<button class="quiet" on:click={startIndex} disabled={jobBusy}>{jobBusy ? "Starting…" : status?.ready ? "Update index" : "Start / resume"}</button>{/if}
      </div>
      {#if statusError}<p class="inline-error" role="alert">{statusError}</p>{/if}
    </section>
  {/if}

  {#if searchError}<p class="error-banner" role="alert">{searchError}</p>{/if}
  {#if submitted}
    <section class="results-section" aria-live="polite">
      <div class="results-heading">
        <div><p class="eyebrow">Search results</p><h2>“{submitted.q}”</h2></div>
        <span class="result-count">{results.length} found</span>
      </div>
      <div class="submitted-context">
        <span>{modes.find(([value]) => value === submitted.mode)?.[1]} search</span>
        {#if submitted.filters.year}<span>{submitted.filters.year}</span>{/if}
        {#if submitted.filters.media_type}<span>{submitted.filters.media_type === "video" ? "Videos" : "Photos"}</span>{/if}
        {#if submitted.person}<span>Person: {submitted.person}</span>{/if}
        {#if submitted.preview}<b>Partial index preview</b>{/if}
        <span class="coverage">Indexed coverage: {Number(searchMeta?.indexed) || 0} / {Number(searchMeta?.total) || 0} ({coverage}%)</span>
        {#if searchMeta?.latency_ms != null}<span>{Math.round(searchMeta.latency_ms)} ms</span>{/if}
      </div>
      {#if searchMeta?.stale || Number(searchMeta?.stale_skipped) > 0}
        <p class="refresh-note">Your library changed since this index was built{#if Number(searchMeta?.stale_skipped) > 0}; {searchMeta.stale_skipped} changed or removed items were skipped{/if}. Refresh the index for current results.</p>
      {/if}
      {#if searchMeta?.query_loading}
        <p class="search-preparing" role="status">Visual search is preparing in the background. Text matches and library browsing remain available.</p>
      {/if}
      {#if searchBusy}<div class="loading-line" role="status">Searching…</div>
      {:else if searchError}<div class="empty-state"><b>Search could not be completed</b><p>Review the message above and adjust the query or index.</p></div>
      {:else if results.length}<PhotoGrid photos={results} on:select={(event) => dispatch("select", event.detail)} />
      {:else}<div class="empty-state"><span aria-hidden="true">⌕</span><b>No matching memories</b><p>Try a broader description or adjust the filters.</p></div>{/if}
    </section>

    <section class="evaluation-card">
      <div class="evaluation-intro"><div><p class="eyebrow">Improve relevance</p><h2>Compare search quality</h2>
        <p>Rate a shuffled set of photos without seeing which search method found each one.</p></div>
        <button class="quiet" on:click={createEvaluation} disabled={!canEvaluate}>{evaluationBusy ? "Preparing pool…" : evaluation ? "New evaluation" : "Create evaluation"}</button>
      </div>
      {#if evaluationError}<p class="inline-error" role="alert">{evaluationError}</p>{/if}
      {#if evaluation}
        <div class="eval-meta">
          <span>{Object.keys(evaluation.judgments || {}).length} of {evaluation.pool?.length || 0} rated</span>
          {#if evaluation.preview}<b>Partial index preview</b>{/if}
          {#if saveBusy}<span>Saving ratings…</span>{/if}
          {#if evaluation.complete}<button class="text-button" type="button" on:click={() => editingRatings = !editingRatings}>{editingRatings ? "Done editing" : "Edit ratings"}</button>{/if}
        </div>
        {#if saveError}<div class="save-error" role="alert"><span>{saveError}</span><button class="quiet" type="button" on:click={retrySaveRatings} disabled={saveBusy}>{saveBusy ? "Saving…" : "Retry save"}</button></div>{/if}
        {#if evaluation.complete && metricsFresh && !saveBusy}
          <div class="metrics-note">Precision@10 counts missing result slots as misses. Pooled nDCG measures ranking quality within this judged pool; it does not measure full-library recall.</div>
          <div class="metrics-grid">
            {#each Object.entries(evaluation.metrics || {}) as [method, metric]}
              <article class="metric"><b>{methodLabel(method)}</b><span>Precision@10 <strong>{metric.precision_at_10 == null ? "—" : metric.precision_at_10.toFixed(2)}</strong></span><span>Pooled nDCG@10 <strong>{metric.pooled_ndcg_at_10 == null ? "—" : metric.pooled_ndcg_at_10.toFixed(2)}</strong></span><span>MRR@10 <strong>{metric.mrr_at_10 == null ? "—" : metric.mrr_at_10.toFixed(2)}</strong></span></article>
            {/each}
          </div>
        {:else if evaluation.complete && !metricsFresh}
          <p class="metrics-pending">Ratings have unsaved changes. Save them to refresh the metrics.</p>
        {/if}
        {#if evaluation.pool?.length && (!evaluation.complete || editingRatings)}
          <div class="rating-list">
            {#each evaluation.pool as photo, index (photo.id)}
              <article class="rating-card">
                <button class="rating-image" type="button" aria-label={`Open photo ${index + 1}`} on:click={() => openPhoto(photo, evaluation.pool)}>
                  <img src={api.thumbUrl(photo.id)} alt={`Photo ${index + 1}`} loading="lazy" decoding="async" />
                </button>
                <div class="rating-body">
                  <p>Photo {index + 1}</p>
                  <div class="rating-buttons" role="group" aria-label={`Rate photo ${index + 1}`}>
                    {#each ratingLabels as label, value}
                      <button type="button" class:chosen={evaluation.judgments?.[photo.id] === value} aria-pressed={evaluation.judgments?.[photo.id] === value} on:click={() => rate(photo.id, value)}>{value}<span>{label}</span></button>
                    {/each}
                  </div>
                </div>
              </article>
            {/each}
          </div>
        {:else if !evaluation.pool?.length}<p class="muted">This query did not produce a pool to rate.</p>{/if}
      {/if}
    </section>
  {/if}
</div>

<style>
  .discover-page { width: min(1480px, 100%); margin: 0 auto; padding: 36px clamp(18px, 4vw, 56px) 64px; color: var(--ink); }
  .page-heading { display: flex; justify-content: space-between; align-items: flex-end; gap: 20px; margin-bottom: 25px; }
  .eyebrow { margin: 0 0 7px; color: #598078; font-size: 10px; font-weight: 760; letter-spacing: .14em; text-transform: uppercase; }
  h1 { margin: 0; font-size: clamp(28px, 4vw, 39px); line-height: 1.08; letter-spacing: -.04em; }
  .intro { margin: 9px 0 0; color: var(--muted); font-size: 14px; }
  .local-badge { display: inline-flex; align-items: center; gap: 8px; color: #536b60; border: 1px solid var(--border); border-radius: 99px; padding: 8px 12px; font-size: 11px; white-space: nowrap; }
  .local-badge i, .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #9ba8a0; }
  .local-badge i { background: #58a17c; }
  .search-card, .index-card, .evaluation-card { border: 1px solid var(--border); border-radius: 16px; background: var(--surface); box-shadow: 0 5px 22px rgba(25,44,36,.035); }
  .search-card { padding: clamp(17px, 3vw, 27px); }
  .query-label { display: block; margin-bottom: 8px; font-size: 12px; font-weight: 700; }
  .query-row { display: flex; gap: 10px; }
  input, select { min-width: 0; border: 1px solid #d9e0da; border-radius: 9px; background: #fff; color: var(--ink); }
  .query-row input { flex: 1; height: 48px; padding: 0 14px; font-size: 15px; }
  input:focus, select:focus { outline: 3px solid rgba(58,133,119,.18); border-color: #57958a; }
  button.primary, button.quiet { border: 0; border-radius: 9px; font-weight: 700; }
  button.primary { padding: 0 24px; color: white; background: #236e67; }
  button.primary:hover:not(:disabled) { background: #185d57; }
  button.primary:disabled, button.quiet:disabled { opacity: .52; cursor: not-allowed; }
  .options-row { display: flex; justify-content: space-between; gap: 20px; margin-top: 18px; }
  .mode-picker { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 0; border: 0; margin: 0; }
  .mode-picker legend { width: 100%; margin-bottom: 7px; color: var(--muted); font-size: 10px; font-weight: 700; }
  .mode-option { display: flex; align-items: center; gap: 5px; padding: 7px 9px; color: #56645d; border: 1px solid #e0e6e1; border-radius: 8px; font-size: 11px; cursor: pointer; }
  .mode-option.selected { color: #145b59; background: #e8f3ef; border-color: #b7d7cc; }
  .mode-option input { accent-color: #25786d; }
  .filters { display: flex; align-items: flex-end; flex-wrap: wrap; gap: 9px; }
  .filters label { display: grid; gap: 5px; color: var(--muted); font-size: 10px; font-weight: 700; }
  .filters input, .filters select { height: 34px; padding: 0 9px; font-size: 11px; }
  .small-input { width: 72px; }
  .person-input { width: 130px; }
  .preview-toggle { display: inline-flex; align-items: center; gap: 7px; width: auto; max-width: 100%; margin-top: 15px; color: #636f69; font-size: 11px; }
  .preview-toggle input { width: auto; min-width: 0; flex: none; margin: 0; padding: 0; accent-color: #24776c; }
  .preview-toggle span { display: block; flex: none; width: auto; max-width: calc(100vw - 70px); white-space: normal; word-break: normal; line-height: 1.35; }
  .index-card { display: flex; align-items: center; gap: 24px; margin: 14px 0 30px; padding: 15px 18px; }
  .index-copy { flex: 1; min-width: 0; }
  .index-topline { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 12px; }
  .status-dot.online { background: #51a37a; box-shadow: 0 0 0 3px #e4f2e9; }
  .index-copy p { margin: 6px 0 0; color: var(--muted); font-size: 11px; }
  .index-copy p.refresh-note { color: #805e24; }
  .index-copy p.retained-index { color: #4f6c62; }
  .progress-track { height: 4px; margin-top: 10px; overflow: hidden; background: #e6ebe7; border-radius: 10px; }
  .progress-track span { display: block; height: 100%; background: #4c9983; transition: width .2s; }
  .quiet { padding: 10px 14px; color: #235f58; background: #eaf3ef; font-size: 11px; white-space: nowrap; }
  .quiet:hover:not(:disabled) { background: #dcece5; }
  .quiet.danger { color: #9e433c; background: #fff0ed; }
  .inline-error, .error-banner { color: #9a3e38; font-size: 12px; }
  .index-card .inline-error { margin: 0; }
  .error-banner { padding: 12px 14px; background: #fff1ee; border: 1px solid #f0c8c1; border-radius: 9px; }
  .results-section { margin-top: 27px; }
  .results-heading { display: flex; align-items: flex-end; justify-content: space-between; margin: 0 0 10px; }
  .results-heading h2, .evaluation-intro h2 { margin: 0; font-size: 21px; letter-spacing: -.025em; }
  .result-count { color: var(--muted); font-size: 11px; }
  .submitted-context { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
  .submitted-context span, .submitted-context b { padding: 5px 8px; color: #5c6a63; background: #f0f3f0; border-radius: 20px; font-size: 10px; font-weight: 550; }
  .submitted-context b { color: #8b5b1e; background: #fff4dd; }
  .submitted-context .coverage { color: #4e6d62; }
  .refresh-note, .search-preparing { margin: 0 0 12px; padding: 10px 12px; border-radius: 8px; font-size: 11px; }
  .refresh-note { color: #805e24; background: #fff7e6; }
  .search-preparing { color: #4f6c62; background: #edf5f0; }
  .loading-line, .muted { color: var(--muted); font-size: 12px; }
  .empty-state { display: grid; justify-items: center; padding: 55px 15px; color: #708078; text-align: center; }
  .empty-state > span { font-size: 30px; }
  .empty-state b { margin-top: 8px; color: var(--ink); font-size: 14px; }
  .empty-state p { margin: 6px 0 0; font-size: 12px; }
  .evaluation-card { margin-top: 35px; padding: clamp(17px, 3vw, 24px); }
  .evaluation-intro { display: flex; justify-content: space-between; align-items: center; gap: 20px; }
  .evaluation-intro p:last-child { max-width: 600px; margin: 8px 0 0; color: var(--muted); font-size: 12px; }
  .eval-meta { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0 10px; color: var(--muted); font-size: 11px; }
  .eval-meta b { color: #8b5b1e; }
  .text-button { padding: 0; color: #286f63; background: transparent; border: 0; font-size: 11px; text-decoration: underline; cursor: pointer; }
  .save-error { display: flex; align-items: center; justify-content: space-between; gap: 14px; margin: 10px 0; padding: 9px 11px; color: #963f38; background: #fff1ee; border-radius: 8px; font-size: 11px; }
  .metrics-pending { color: #765a25; font-size: 11px; }
  .rating-list { display: grid; gap: 10px; }
  .rating-card { display: grid; grid-template-columns: 136px minmax(0, 1fr); gap: 14px; padding: 10px; border: 1px solid var(--border); border-radius: 11px; }
  .rating-image { display: block; padding: 0; overflow: hidden; border: 0; border-radius: 7px; background: #e8ede9; cursor: pointer; }
  .rating-image img { display: block; width: 100%; height: 102px; object-fit: cover; }
  .rating-body { display: flex; min-width: 0; flex-direction: column; justify-content: space-between; }
  .rating-body p { overflow: hidden; margin: 3px 0 12px; color: #48564f; font-size: 11px; text-overflow: ellipsis; white-space: nowrap; }
  .rating-buttons { display: flex; flex-wrap: wrap; gap: 6px; }
  .rating-buttons button { display: flex; align-items: center; gap: 6px; padding: 7px 9px; color: #647169; background: #f4f6f4; border: 1px solid #e2e7e2; border-radius: 7px; font-size: 11px; }
  .rating-buttons button span { font-size: 10px; }
  .rating-buttons button.chosen { color: #145b59; background: #e5f2ed; border-color: #8fc2ae; }
  .metrics-note { margin: 14px 0; padding: 10px 12px; color: #685527; background: #fff7e6; border-radius: 8px; font-size: 11px; }
  .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(190px,1fr)); gap: 9px; }
  .metric { display: grid; gap: 7px; padding: 12px; border: 1px solid var(--border); border-radius: 9px; color: var(--muted); font-size: 10px; }
  .metric b { color: var(--ink); font-size: 12px; }
  .metric span { display: flex; justify-content: space-between; gap: 8px; }
  .metric strong { color: #276c61; font-variant-numeric: tabular-nums; }
  @media (max-width: 900px) { .options-row { flex-direction: column; } .filters { align-items: flex-start; } }
  @media (max-width: 600px) {
    .discover-page { padding: 23px 14px 35px; }
    .page-heading { align-items: flex-start; flex-direction: column; gap: 12px; margin-bottom: 18px; }
    .intro { font-size: 12px; }
    .query-row { gap: 7px; }
    .query-row input { height: 44px; padding: 0 10px; font-size: 13px; }
    button.primary { padding: 0 13px; font-size: 11px; }
    .index-card { align-items: flex-start; flex-direction: column; gap: 12px; padding: 13px; }
    .index-actions { align-self: flex-end; }
    .evaluation-intro { align-items: flex-start; flex-direction: column; }
    .rating-card { grid-template-columns: 82px minmax(0, 1fr); gap: 9px; padding: 7px; }
    .rating-image img { height: 82px; }
    .rating-body p { margin: 2px 0 7px; font-size: 10px; }
    .rating-buttons { gap: 4px; }
    .rating-buttons button { flex-direction: column; gap: 1px; min-width: 42px; padding: 5px 4px; }
    .rating-buttons button span { font-size: 8px; }
  }
</style>
