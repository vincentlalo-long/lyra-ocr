// =========================================================================
// Lyra OCR Studio v2
// Synchronized media player, cue density timeline, multi-layer mastering
// sheet, raw LRC editing, and collapsible pipeline drawer.
// =========================================================================

const HIDDEN_STORAGE_KEY = "lyra_hidden_artifacts";
const THEME_STORAGE_KEY = "lyra_studio_theme";

const ICON_MOON = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
const ICON_SUN = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>`;

const ICON_PLAY = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 3 20 12 6 21 6 3"/></svg>`;
const ICON_PAUSE = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`;
const ICON_SEEK = `<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
const ICON_SNAP = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>`;
const ICON_TRASH = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
const ICON_VOL_ON = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;
const ICON_VOL_OFF = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;

const state = {
  artifacts: [],
  showDatasetRuns: false,
  cues: [],
  metadata: { title: "", artist: "", album: "", by: "Lyra OCR", offset_ms: 0 },
  lrcText: "",
  artifactDir: "",
  videoPath: "",
  outLrc: "",
  layers: [],
  primaryLang: "",
  selectedLayerId: "all",
  editorMode: "studio", // "studio" | "raw"
  dirty: false,
  rawDirty: false,
  searchQuery: "",
  reviewOnly: false,
  overlayEnabled: false,
  theme: "light",
  playbackTimeMs: 0,
  durationMs: 180000,
  isPlaying: false,
  playbackRate: 1.0,
  referenceSource: "",
  nReferenceMatches: 0,
  nReferenceGapFills: 0,
  nSkipped: 0,
  cached: false,
  loadSeq: 0,
  lastActiveIdx: -1,
  draggingTimeline: false,
  hoverTimeMs: null,
  statusTimer: null,
  rafId: null,
  fallbackTimer: null,
};

const el = {};

function cacheElements() {
  const ids = [
    "artifactSelect", "hideArtifactBtn", "deleteArtifactBtn", "restoreHiddenBtn",
    "modeStudioBtn", "modeRawBtn", "themeToggleBtn", "pipelineDrawerToggle", "statusNotice",
    "studioVideo", "videoPlaceholder", "videoPlaceholderText",
    "videoLyricOverlay", "videoLyricOverlayText",
    "stagePrev", "stageActive", "stageNext",
    "timelineCanvas", "timeCurrent", "timeHover", "timeDuration",
    "playToggleBtn", "stepBackBtn", "stepFwdBtn", "muteToggleBtn", "overlayToggle", "speedSelect",
    "trackHeading", "trackArtist", "metricCues", "metricReview", "metricThirdLabel", "metricRef", "metricOutput",
    "editorHeading", "layerTabs", "dirtyIndicator",
    "addCueBtn", "copyLrcBtn", "downloadLrcBtn", "saveLrcBtn",
    "editorFilterBar", "cueSearchInput", "reviewOnlyField", "reviewOnlyToggle", "filterCount",
    "cueSheetView", "cueList", "rawSheetView", "rawHint", "syncRawToCuesBtn", "rawLrcEditor",
    "drawerBackdrop", "pipelineDrawer", "closeDrawerBtn",
    "videoPathInput", "loadLrcPathInput", "loadLrcPathBtn",
    "useReferenceToggle", "useMlStructuredToggle", "useVlmHybridToggle", "vocalLangSelect", "referencePathInput",
    "enableAsrToggle", "enableAudioAlignToggle", "noCaptionFallbackToggle",
    "titleInput", "artistInput", "trackerSelect", "fpsInput", "offsetMsInput", "correctMethodSelect",
    "refineTimingToggle", "includeReviewToggle", "forceRerunToggle", "enhancedLrcToggle",
    "showDatasetRunsToggle", "datasetRunsLabel", "jobStatusBox", "jobStatusTitle", "jobStatusDetail",
    "resetStudioBtn", "generateLrcBtn",
  ];
  for (const id of ids) {
    el[id] = document.getElementById(id);
  }
}

// -------------------------------------------------------------------------
// Utilities
// -------------------------------------------------------------------------

function basename(pathStr) {
  if (!pathStr) return "";
  return String(pathStr).split(/[\\/]/).pop() || "";
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatTimePlain(ms) {
  const safe = Math.max(0, Number(ms) || 0) / 1000;
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${secs.toFixed(2).padStart(5, "0")}`;
}

function formatTimestampBracket(ms) {
  return `[${formatTimePlain(ms)}]`;
}

function parseTimecodeInput(raw) {
  const cleaned = String(raw || "").trim().replace(/^\[|\]$/g, "");
  const m = cleaned.match(/^(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?$/);
  if (!m) return null;
  const mins = parseInt(m[1], 10);
  const secs = parseInt(m[2], 10);
  if (secs >= 60) return null;
  const frac = m[3] ? parseInt(m[3].padEnd(3, "0"), 10) : 0;
  return (mins * 60 + secs) * 1000 + frac;
}

function getHiddenArtifacts() {
  try {
    return new Set(JSON.parse(localStorage.getItem(HIDDEN_STORAGE_KEY) || "[]"));
  } catch {
    return new Set();
  }
}

function hideArtifactPath(path) {
  const hidden = getHiddenArtifacts();
  hidden.add(path);
  localStorage.setItem(HIDDEN_STORAGE_KEY, JSON.stringify([...hidden]));
}

function clearHiddenArtifacts() {
  localStorage.removeItem(HIDDEN_STORAGE_KEY);
}

function showNotice(message, type = "info", durationMs = 0) {
  if (!el.statusNotice) return;
  if (state.statusTimer) {
    clearTimeout(state.statusTimer);
    state.statusTimer = null;
  }
  el.statusNotice.textContent = message;
  el.statusNotice.className = `status-notice${type !== "info" ? ` ${type}` : ""}`;
  el.statusNotice.hidden = false;
  if (durationMs > 0) {
    state.statusTimer = setTimeout(() => {
      el.statusNotice.hidden = true;
    }, durationMs);
  }
}

function clearNotice() {
  if (el.statusNotice) el.statusNotice.hidden = true;
}

function setDirty(isDirty, { raw = false } = {}) {
  state.dirty = isDirty;
  if (raw) state.rawDirty = true;
  if (!isDirty) state.rawDirty = false;
  if (el.dirtyIndicator) el.dirtyIndicator.hidden = !state.dirty;
  if (el.saveLrcBtn) {
    el.saveLrcBtn.textContent = state.dirty ? "Save changes" : "Save";
  }
}

function parseLrcText(text, layerMeta = null) {
  const cues = [];
  const metadata = { ...state.metadata };
  const tsRe = /\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/g;
  const tagRe = /^\[(ti|ar|al|by|offset):(.*)\]$/i;

  for (const rawLine of String(text || "").split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    tsRe.lastIndex = 0;
    const starts = [];
    let match;
    while ((match = tsRe.exec(trimmed)) !== null) {
      const mins = parseInt(match[1], 10);
      const secs = parseInt(match[2], 10);
      const frac = match[3] ? parseInt(match[3].padEnd(3, "0"), 10) : 0;
      starts.push((mins * 60 + secs) * 1000 + frac);
    }

    if (starts.length === 0) {
      const tagMatch = trimmed.match(tagRe);
      if (tagMatch) {
        const key = tagMatch[1].toLowerCase();
        const val = tagMatch[2].trim();
        if (key === "ti") metadata.title = val;
        if (key === "ar") metadata.artist = val;
        if (key === "al") metadata.album = val;
        if (key === "by") metadata.by = val;
        if (key === "offset") metadata.offset_ms = parseInt(val, 10) || 0;
      }
      continue;
    }

    const lyricText = trimmed.replace(/\[[^\]]*\]/g, "").trim();
    if (!lyricText) continue;

    for (const startMs of starts) {
      const cue = {
        start_ms: startMs,
        end_ms: startMs + 3000,
        text: lyricText,
        confidence: 1.0,
        review_required: false,
        timing_source: "manual",
      };
      if (layerMeta) {
        cue.layer_id = layerMeta.layer_id;
        cue.lang = layerMeta.lang;
      }
      cues.push(cue);
    }
  }

  cues.sort((a, b) => a.start_ms - b.start_ms);
  for (let i = 0; i < cues.length; i++) {
    cues[i].end_ms = cues[i + 1] ? cues[i + 1].start_ms : cues[i].start_ms + 4000;
  }
  return { cues, metadata };
}

function resolveOutLrcPath(dataPath, fallbackOutLrc = "", explicitOutLrc = "") {
  const norm = (p) => {
    const s = String(p || "").trim();
    return s.endsWith(".cues.json") ? `${s.slice(0, -".cues.json".length)}.lrc` : s;
  };
  if (explicitOutLrc) return norm(explicitOutLrc);
  const direct = dataPath && !String(dataPath).endsWith(".cues.json") ? String(dataPath) : "";
  return direct || norm(fallbackOutLrc);
}

// -------------------------------------------------------------------------
// Layer & Cue Filtering
// -------------------------------------------------------------------------

function getActiveLayerObj() {
  if (state.selectedLayerId === "all" || !state.selectedLayerId) return null;
  return state.layers.find((l) => String(l.layer_id) === String(state.selectedLayerId)) || null;
}

function getLayerCues() {
  const base =
    state.layers.length <= 1 || state.selectedLayerId === "all" || !state.selectedLayerId
      ? state.cues
      : state.cues.filter((c) => String(c.layer_id) === String(state.selectedLayerId));
  return [...base].sort((a, b) => a.start_ms - b.start_ms || (a.y_center || 0) - (b.y_center || 0));
}

function getFilteredCues() {
  let list = getLayerCues();
  if (state.reviewOnly) {
    list = list.filter((c) => Boolean(c.review_required));
  }
  const q = state.searchQuery.trim().toLowerCase();
  if (q) {
    list = list.filter((c) => {
      const ts = formatTimePlain(c.start_ms);
      return String(c.text || "").toLowerCase().includes(q) || ts.includes(q);
    });
  }
  return list;
}

function karaokeDisplayEnd(cue, next) {
  const nextStart = next?.start_ms ?? Infinity;
  const end = Math.min(nextStart, cue.end_ms ?? nextStart);
  if (!next || end >= nextStart || cue.timing_source === "manual") return end;

  const lastSample = cue.timing?.ocr_end_ms;
  const firstSample = next.timing?.ocr_ms;
  if (!Number.isFinite(lastSample) || !Number.isFinite(firstSample)) return end;

  const interval = cue.timing?.sample_interval_ms ?? 1000;
  const sampleGap = firstSample - lastSample;
  if (sampleGap >= 0 && sampleGap <= interval && nextStart - end <= 2 * interval) {
    return nextStart;
  }
  return end;
}

// -------------------------------------------------------------------------
// Artifact Loading & API Calls
// -------------------------------------------------------------------------

async function fetchArtifacts({ autoSelect = false } = {}) {
  try {
    const res = await fetch("/api/artifacts");
    if (!res.ok) return;
    const data = await res.json();
    state.artifacts = Array.isArray(data.artifacts) ? data.artifacts : [];
    renderArtifactSelect();

    if (autoSelect) {
      await autoLoadInitialWorkspace();
    }
  } catch {
    // Graceful offline / no-backend state: keep UI clean without throwing
    renderArtifactSelect();
    renderAll();
  }
}

async function autoLoadInitialWorkspace() {
  const params = new URLSearchParams(window.location.search);
  const queryLrc = params.get("lrc");
  const queryArtifact = params.get("artifact");
  const queryDrawer = params.get("drawer");
  const queryMode = params.get("mode");
  const queryTime = params.get("t");

  if (queryLrc) {
    await loadLrcByPath(queryLrc);
  } else if (queryArtifact) {
    const match = state.artifacts.find(
      (a) => a.path === queryArtifact || a.name === queryArtifact || a.path.includes(queryArtifact)
    );
    const targetDir = match ? match.path : queryArtifact;
    if (el.artifactSelect && match) el.artifactSelect.value = match.path;
    await tryLoadArtifactLrc(targetDir);
  } else {
    const hidden = getHiddenArtifacts();
    const visibleOutputs = state.artifacts.filter(
      (a) => !hidden.has(a.path) && (a.kind === "output" || a.path.startsWith("outputs/") || a.path.startsWith("artifacts/"))
    );
    // Prefer an artifact that has an existing .lrc or .cues.json
    for (const candidate of visibleOutputs) {
      const loaded = await tryLoadArtifactLrc(candidate.path, { silentMissing: true });
      if (loaded) {
        if (el.artifactSelect) el.artifactSelect.value = candidate.path;
        break;
      }
    }
  }

  if (queryMode === "raw") {
    setEditorMode("raw");
  }

  if (queryTime) {
    const tMs = parseInt(queryTime, 10);
    if (Number.isFinite(tMs) && tMs >= 0) {
      state.pendingSeekMs = tMs;
      seekTo(tMs);
    }
  }

  if (queryDrawer === "open") {
    setDrawerOpen(true);
  }
}

function renderArtifactSelect() {
  const select = el.artifactSelect;
  if (!select) return;

  const previousValue = select.value;
  const hidden = getHiddenArtifacts();
  const visible = state.artifacts.filter((a) => !hidden.has(a.path));
  const outputs = visible.filter(
    (a) => a.kind === "output" || a.path.startsWith("outputs/") || a.path.startsWith("artifacts/")
  );
  const datasetRuns = visible.filter(
    (a) => a.kind === "dataset_run" || a.path.startsWith("datasets/")
  );

  select.innerHTML = `<option value="">Choose an artifact...</option>`;

  const buildOption = (art) => {
    const opt = document.createElement("option");
    const label = art.title && art.title !== art.name ? `${art.title} (${art.name})` : art.name;
    opt.value = art.path;
    opt.textContent = label.length > 64 ? `${label.slice(0, 44)}...${label.slice(-16)}` : label;
    opt.title = label;
    return opt;
  };

  if (outputs.length > 0) {
    const group = document.createElement("optgroup");
    group.label = "Outputs";
    for (const art of outputs) group.appendChild(buildOption(art));
    select.appendChild(group);
  }

  if (state.showDatasetRuns && datasetRuns.length > 0) {
    const group = document.createElement("optgroup");
    group.label = `Dataset runs (${datasetRuns.length})`;
    for (const art of datasetRuns) group.appendChild(buildOption(art));
    select.appendChild(group);
  }

  if (previousValue && [...select.options].some((o) => o.value === previousValue)) {
    select.value = previousValue;
  } else if (state.artifactDir && [...select.options].some((o) => o.value === state.artifactDir)) {
    select.value = state.artifactDir;
  }

  if (el.restoreHiddenBtn) {
    el.restoreHiddenBtn.hidden = hidden.size === 0;
    el.restoreHiddenBtn.title = `Restore ${hidden.size} hidden artifact(s)`;
  }

  if (el.datasetRunsLabel) {
    el.datasetRunsLabel.textContent = `Include dataset runs (${datasetRuns.length})`;
  }
}

async function tryLoadArtifactLrc(artDir, { silentMissing = false } = {}) {
  const reqSeq = ++state.loadSeq;
  const dirName = basename(artDir);
  if (!dirName) return false;

  const candidates = [`${artDir}/${dirName}.lrc`, `${artDir}/${dirName}.cues.json`];

  for (const candidate of candidates) {
    try {
      const res = await fetch(`/api/lrc?path=${encodeURIComponent(candidate)}`);
      if (reqSeq !== state.loadSeq) return false;
      if (!res.ok) continue;
      const data = await res.json();
      if (reqSeq !== state.loadSeq) return false;

      const isCuesFallback = candidate.endsWith(".cues.json");
      const outLrc = isCuesFallback ? `${artDir}/${dirName}.lrc` : (data.path || candidate);
      applyLoadedData(data, {
        artifactDir: artDir,
        fallbackOutLrc: outLrc,
        explicitOutLrc: isCuesFallback ? outLrc : "",
        cached: true,
      });
      if (!silentMissing) {
        showNotice(`Loaded ${state.cues.length} cues from ${dirName}.`, "success", 3600);
      }
      return true;
    } catch {
      if (reqSeq !== state.loadSeq) return false;
    }
  }

  if (!silentMissing) {
    clearLoadedState();
    state.artifactDir = artDir;
    renderAll();
    showNotice(`Selected ${dirName}. Open Pipeline and click Generate LRC to extract lyrics.`, "info");
  }
  return false;
}

async function loadLrcByPath(pathStr) {
  const clean = String(pathStr || "").trim();
  if (!clean) {
    showNotice("Enter a .lrc or .cues.json file path first.", "error", 4000);
    return;
  }
  const reqSeq = ++state.loadSeq;
  try {
    const res = await fetch(`/api/lrc?path=${encodeURIComponent(clean)}`);
    const data = await res.json().catch(() => ({}));
    if (reqSeq !== state.loadSeq) return;
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    applyLoadedData(data, {
      artifactDir: "",
      fallbackOutLrc: clean,
      cached: true,
    });
    setDrawerOpen(false);
    showNotice(`Loaded ${state.cues.length} cues from ${basename(clean)}.`, "success", 3600);
  } catch (err) {
    showNotice(`Could not load file: ${err.message}`, "error", 5000);
  }
}

function applyLoadedData(data, { artifactDir = "", fallbackOutLrc = "", explicitOutLrc = "", cached = false } = {}) {
  stopPlayback();
  const parsedFallback = !Array.isArray(data.cues) || data.cues.length === 0 ? parseLrcText(data.lrc_text || "") : null;

  state.cues = parsedFallback ? parsedFallback.cues : data.cues;
  state.metadata = {
    title: data.metadata?.title || parsedFallback?.metadata?.title || "",
    artist: data.metadata?.artist || parsedFallback?.metadata?.artist || "",
    album: data.metadata?.album || parsedFallback?.metadata?.album || "",
    by: data.metadata?.by || "Lyra OCR",
    offset_ms: Number(data.metadata?.offset_ms || 0),
  };
  state.lrcText = data.lrc_text || "";
  state.outLrc = resolveOutLrcPath(data.path || data.out_lrc, fallbackOutLrc, explicitOutLrc);
  state.artifactDir = artifactDir;
  state.videoPath = data.video_path || "";
  state.layers = Array.isArray(data.layers) ? data.layers : [];
  state.primaryLang = data.primary_lang || "";
  state.referenceSource = data.reference_source || "";
  state.nReferenceMatches = Number(data.n_reference_matches || 0);
  state.nReferenceGapFills = Number(data.n_reference_gap_fills || 0);
  state.nSkipped = Number(data.n_skipped || 0);
  state.cached = Boolean(cached || data.cached);
  state.playbackTimeMs = 0;
  state.lastActiveIdx = -1;
  state.searchQuery = "";
  state.reviewOnly = false;
  if (el.cueSearchInput) el.cueSearchInput.value = "";
  if (el.reviewOnlyToggle) el.reviewOnlyToggle.checked = false;

  // Pick initial layer: explicit selected_layer_id > primary_lang > first layer > "all"
  if (data.selected_layer_id !== undefined && data.selected_layer_id !== null) {
    state.selectedLayerId = String(data.selected_layer_id);
  } else if (state.layers.length > 0) {
    const primary = state.layers.find((l) => state.primaryLang && l.lang === state.primaryLang) || state.layers[0];
    state.selectedLayerId = String(primary.layer_id);
  } else {
    state.selectedLayerId = "all";
  }

  // Duration estimate before video metadata loads
  const cueMax = state.cues.length
    ? Math.max(...state.cues.map((c) => Number(c.end_ms || c.start_ms || 0))) + 5000
    : 180000;
  state.durationMs = Math.max(Number(data.duration_ms || 0), cueMax, 10000);

  // Sync drawer metadata fields
  if (el.titleInput) el.titleInput.value = state.metadata.title;
  if (el.artistInput) el.artistInput.value = state.metadata.artist;
  if (el.offsetMsInput) el.offsetMsInput.value = String(state.metadata.offset_ms || 0);

  setVideoSource(state.videoPath);
  setDirty(false);
  syncCuesToRawText();
  renderAll();
}

function clearLoadedState() {
  stopPlayback();
  state.cues = [];
  state.metadata = { title: "", artist: "", album: "", by: "Lyra OCR", offset_ms: 0 };
  state.lrcText = "";
  state.artifactDir = "";
  state.videoPath = "";
  state.outLrc = "";
  state.layers = [];
  state.primaryLang = "";
  state.selectedLayerId = "all";
  state.playbackTimeMs = 0;
  state.durationMs = 180000;
  state.referenceSource = "";
  state.nReferenceMatches = 0;
  state.nReferenceGapFills = 0;
  state.nSkipped = 0;
  state.cached = false;
  state.lastActiveIdx = -1;
  setVideoSource("");
  setDirty(false);
  if (el.rawLrcEditor) el.rawLrcEditor.value = "";
}

async function handleGenerateLrc() {
  const videoPath = (el.videoPathInput?.value || "").trim();
  const artDir = (el.artifactSelect?.value || "").trim();

  if (!videoPath && !artDir) {
    showNotice("Enter a YouTube URL or local video path, or select an existing artifact.", "error", 5000);
    return;
  }

  const payload = {
    video_path: videoPath || undefined,
    artifact_dir: videoPath ? undefined : (artDir || undefined),
    fps: parseFloat(el.fpsInput?.value || "1.0") || 1.0,
    tracker: el.trackerSelect?.value || "bytetrack",
    correct_method: el.correctMethodSelect?.value || "consensus",
    vocal_lang: el.vocalLangSelect?.value || "auto",
    include_review: Boolean(el.includeReviewToggle?.checked),
    refine: Boolean(el.refineTimingToggle?.checked),
    offset_ms: parseInt(el.offsetMsInput?.value || "0", 10) || 0,
    title: (el.titleInput?.value || "").trim(),
    artist: (el.artistInput?.value || "").trim(),
    force: Boolean(el.forceRerunToggle?.checked),
    use_reference: Boolean(el.useReferenceToggle?.checked),
    use_ml_structured: Boolean(el.useMlStructuredToggle?.checked),
    use_vlm_hybrid: Boolean(el.useVlmHybridToggle?.checked),
    no_caption_fallback: Boolean(el.noCaptionFallbackToggle?.checked),
    enhanced: Boolean(el.enhancedLrcToggle?.checked),
    enable_asr: Boolean(el.enableAsrToggle?.checked),
    enable_audio_align: Boolean(el.enableAudioAlignToggle?.checked),
    reference_path: (el.referencePathInput?.value || "").trim() || undefined,
  };

  el.generateLrcBtn.disabled = true;
  el.generateLrcBtn.textContent = "Generating...";
  const isUrl = videoPath.startsWith("http://") || videoPath.startsWith("https://");
  if (el.jobStatusBox) {
    el.jobStatusBox.hidden = false;
    el.jobStatusTitle.textContent = "Pipeline running";
    el.jobStatusDetail.textContent = isUrl
      ? "Downloading video and extracting synchronized lyrics..."
      : "Extracting lyric tracks and aligning timestamps...";
  }
  showNotice(
    isUrl ? "Downloading video and generating synchronized LRC..." : "Running Lyra OCR pipeline...",
    "info"
  );

  try {
    const res = await fetch("/api/lrc/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    applyLoadedData(data, {
      artifactDir: videoPath ? "" : artDir,
      fallbackOutLrc: data.out_lrc || "",
      cached: Boolean(data.cached),
    });

    if (el.jobStatusBox) {
      el.jobStatusTitle.textContent = "Generation complete";
      el.jobStatusDetail.textContent = `Saved ${data.n_cues || state.cues.length} cues to ${basename(data.out_lrc || state.outLrc)}.`;
    }
    setDrawerOpen(false);
    showNotice(`Generated ${data.n_cues || state.cues.length} cues.`, "success", 4500);
    await fetchArtifacts({ autoSelect: false });
  } catch (err) {
    if (el.jobStatusBox) {
      el.jobStatusBox.hidden = false;
      el.jobStatusTitle.textContent = "Generation failed";
      el.jobStatusDetail.textContent = err.message;
    }
    showNotice(`Generation failed: ${err.message}`, "error", 6000);
  } finally {
    el.generateLrcBtn.disabled = false;
    el.generateLrcBtn.textContent = "Generate LRC";
  }
}

async function handleSaveLrc() {
  if (!state.outLrc) {
    showNotice("No output file path available. Load or generate an LRC first.", "error", 4500);
    return;
  }

  // If user edited raw LRC directly, apply raw edits to the active layer before saving
  if (state.rawDirty) {
    applyRawEditorToCues({ silent: true });
  }

  // Pull latest metadata edits from drawer if present
  if (el.titleInput) state.metadata.title = el.titleInput.value.trim();
  if (el.artistInput) state.metadata.artist = el.artistInput.value.trim();
  if (el.offsetMsInput) state.metadata.offset_ms = parseInt(el.offsetMsInput.value || "0", 10) || 0;

  const activeLayer = getActiveLayerObj();
  const payload = {
    out_lrc: state.outLrc,
    layer_id: activeLayer ? activeLayer.layer_id : null,
    cues: state.cues,
    metadata: state.metadata,
    video_path: state.videoPath,
  };

  el.saveLrcBtn.disabled = true;
  try {
    const res = await fetch("/api/lrc/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    setDirty(false);
    syncCuesToRawText();
    renderSummary();
    showNotice(`Saved changes to ${basename(data.saved_to || state.outLrc)}.`, "success", 3600);
  } catch (err) {
    showNotice(`Save failed: ${err.message}`, "error", 5000);
  } finally {
    el.saveLrcBtn.disabled = false;
  }
}

async function handleDeleteArtifact() {
  const selected = (el.artifactSelect?.value || "").trim();
  if (!selected) {
    showNotice("Select an artifact to delete.", "info", 3000);
    return;
  }
  const name = basename(selected);
  if (!window.confirm(`Delete "${name}" and all files in ${selected} from disk?`)) return;

  try {
    const res = await fetch(`/api/artifacts?dir=${encodeURIComponent(selected)}`, { method: "DELETE" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    state.artifacts = state.artifacts.filter((a) => a.path !== selected);
    if (state.artifactDir === selected) {
      clearLoadedState();
      renderAll();
    }
    renderArtifactSelect();
    showNotice(`Deleted artifact ${name}.`, "success", 3500);
  } catch (err) {
    showNotice(`Delete failed: ${err.message}`, "error", 5000);
  }
}

// -------------------------------------------------------------------------
// Video & Playback Synchronization
// -------------------------------------------------------------------------

function setVideoSource(path) {
  const video = el.studioVideo;
  if (!video) return;

  if (!path) {
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.hidden = true;
    el.videoPlaceholder.hidden = false;
    el.videoPlaceholderText.textContent = state.cues.length
      ? "Audio-free preview mode. Press Play to step through synchronized lyrics."
      : "Select an artifact or open Pipeline to generate lyrics from a video.";
    return;
  }

  const isRemote = path.startsWith("http://") || path.startsWith("https://");
  video.src = isRemote ? path : `/api/media?path=${encodeURIComponent(path)}`;
  video.playbackRate = state.playbackRate;
  video.hidden = false;
  el.videoPlaceholder.hidden = true;
}

function updatePlayButton() {
  if (!el.playToggleBtn) return;
  el.playToggleBtn.innerHTML = state.isPlaying
    ? `${ICON_PAUSE}<span>Pause</span>`
    : `${ICON_PLAY}<span>Play</span>`;
}

function startRafLoop() {
  stopRafLoop();
  const tick = () => {
    if (el.studioVideo && !el.studioVideo.hidden && !el.studioVideo.paused) {
      state.playbackTimeMs = Math.round(el.studioVideo.currentTime * 1000);
      renderPlaybackFrame();
      state.rafId = requestAnimationFrame(tick);
    } else {
      state.rafId = null;
    }
  };
  state.rafId = requestAnimationFrame(tick);
}

function stopRafLoop() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function stopPlayback() {
  stopRafLoop();
  if (state.fallbackTimer) {
    clearInterval(state.fallbackTimer);
    state.fallbackTimer = null;
  }
  if (el.studioVideo && !el.studioVideo.paused) {
    el.studioVideo.pause();
  }
  state.isPlaying = false;
  updatePlayButton();
}

function togglePlayback() {
  if (el.studioVideo && !el.studioVideo.hidden && el.studioVideo.src) {
    if (el.studioVideo.paused) {
      el.studioVideo.playbackRate = state.playbackRate;
      el.studioVideo.play().catch(() => {});
    } else {
      el.studioVideo.pause();
    }
    return;
  }

  if (state.isPlaying) {
    stopPlayback();
    return;
  }

  state.isPlaying = true;
  updatePlayButton();
  const startWall = performance.now();
  const startPos = state.playbackTimeMs;

  state.fallbackTimer = setInterval(() => {
    const elapsed = (performance.now() - startWall) * state.playbackRate;
    state.playbackTimeMs = Math.min(state.durationMs, Math.round(startPos + elapsed));
    renderPlaybackFrame();
    if (state.playbackTimeMs >= state.durationMs) {
      stopPlayback();
    }
  }, 40);
}

function seekTo(ms) {
  state.playbackTimeMs = Math.max(0, Math.min(state.durationMs, Math.round(ms)));
  if (el.studioVideo && !el.studioVideo.hidden && el.studioVideo.src) {
    try {
      el.studioVideo.currentTime = state.playbackTimeMs / 1000;
    } catch {
      // Video metadata not ready yet
    }
  }
  renderPlaybackFrame();
}

// -------------------------------------------------------------------------
// Rendering: Stage, Timeline Canvas, Summary, Layers, Cue Sheet, Raw LRC
// -------------------------------------------------------------------------

function renderAll() {
  renderLayerTabs();
  renderSummary();
  renderCueList();
  renderPlaybackFrame();
  updateRawHint();
  if (state.editorMode === "raw" && !state.rawDirty) {
    syncCuesToRawText();
  }
}

function updateRawHint() {
  if (!el.rawHint) return;
  const activeLayer = getActiveLayerObj();
  el.rawHint.textContent = activeLayer
    ? `Editing layer ${activeLayer.lang} (${basename(activeLayer.path || state.outLrc)}).`
    : "Editing raw LRC output. Saving writes changes to disk.";
}

function renderLayerTabs() {
  const container = el.layerTabs;
  if (!container) return;

  if (state.layers.length <= 1) {
    container.innerHTML = "";
    container.hidden = true;
    return;
  }

  const ordered = [...state.layers].sort((a, b) => {
    const ap = state.primaryLang && a.lang === state.primaryLang ? 0 : 1;
    const bp = state.primaryLang && b.lang === state.primaryLang ? 0 : 1;
    return ap - bp || String(a.layer_id).localeCompare(String(b.layer_id));
  });

  container.innerHTML = "";
  for (const layer of ordered) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    const idStr = String(layer.layer_id);
    const active = String(state.selectedLayerId) === idStr;
    btn.className = `segmented-btn${active ? " active" : ""}`;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    const isPrimary = Boolean(state.primaryLang && layer.lang === state.primaryLang);
    btn.textContent = `${layer.lang} (${layer.n_cues ?? 0})`;
    btn.title = `${layer.lang}${isPrimary ? " (primary)" : ""}${layer.path ? ` - ${basename(layer.path)}` : ""}`;
    btn.addEventListener("click", () => {
      if (state.rawDirty) applyRawEditorToCues({ silent: true });
      state.selectedLayerId = idStr;
      state.lastActiveIdx = -1;
      syncCuesToRawText();
      updateRawHint();
      renderLayerTabs();
      renderCueList();
      renderPlaybackFrame();
    });
    container.appendChild(btn);
  }

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.role = "tab";
  const allActive = state.selectedLayerId === "all";
  allBtn.className = `segmented-btn${allActive ? " active" : ""}`;
  allBtn.setAttribute("aria-selected", allActive ? "true" : "false");
  allBtn.textContent = `All (${state.cues.length})`;
  allBtn.addEventListener("click", () => {
    if (state.rawDirty) applyRawEditorToCues({ silent: true });
    state.selectedLayerId = "all";
    state.lastActiveIdx = -1;
    syncCuesToRawText();
    renderLayerTabs();
    renderCueList();
    renderPlaybackFrame();
  });
  container.appendChild(allBtn);
  container.hidden = false;
}

function renderSummary() {
  const title = state.metadata.title || basename(state.artifactDir) || basename(state.outLrc) || "No track loaded";
  const artist = state.metadata.artist || (state.cues.length
    ? `${state.layers.length > 1 ? `${state.layers.length} language layers` : "Single layer"}${state.cached ? ", loaded from disk" : ""}`
    : "Choose an artifact from the header or paste a video source in Pipeline.");

  el.trackHeading.textContent = title;
  el.trackArtist.textContent = artist;

  const reviewCount = state.cues.filter((c) => Boolean(c.review_required)).length;
  el.metricCues.textContent = String(state.cues.length);
  el.metricReview.textContent = String(reviewCount);
  el.metricReview.classList.toggle("metric-warn", reviewCount > 0);

  if (state.referenceSource) {
    if (el.metricThirdLabel) el.metricThirdLabel.textContent = "Reference";
    const matchInfo = state.nReferenceMatches > 0 ? ` (${state.nReferenceMatches})` : "";
    el.metricRef.textContent = `${state.referenceSource}${matchInfo}`;
  } else {
    if (el.metricThirdLabel) el.metricThirdLabel.textContent = "Layers";
    if (state.layers.length > 1) {
      el.metricRef.textContent = state.layers.map((l) => l.lang).join(", ");
    } else if (state.layers.length === 1) {
      el.metricRef.textContent = state.layers[0].lang || "Single";
    } else {
      el.metricRef.textContent = state.cues.length ? "Single" : "None";
    }
  }

  el.metricOutput.textContent = state.outLrc ? basename(state.outLrc) : "Not saved";
  el.metricOutput.title = state.outLrc || "";

  if (el.reviewOnlyField) {
    el.reviewOnlyField.hidden = reviewCount === 0;
  }
}

function renderCueList() {
  const container = el.cueList;
  if (!container) return;

  const visibleCues = getFilteredCues();
  const totalInLayer = getLayerCues().length;
  el.filterCount.textContent =
    visibleCues.length === totalInLayer
      ? `${totalInLayer} ${totalInLayer === 1 ? "line" : "lines"}`
      : `${visibleCues.length} of ${totalInLayer} lines`;

  if (visibleCues.length === 0) {
    const hasArtifact = Boolean(state.artifactDir || state.outLrc || state.cues.length);
    container.innerHTML = `
      <div class="cue-empty">
        <p class="cue-empty-title">${hasArtifact ? "No matching lyric lines" : "Ready to master lyrics"}</p>
        <p class="cue-empty-desc">${
          hasArtifact
            ? "Clear your filter or add a new timed cue line at the current playhead."
            : "Pick an existing artifact from the top switcher, or open Pipeline to extract synchronized LRC lyrics from a YouTube URL or local video."
        }</p>
        ${
          hasArtifact
            ? ""
            : `<button type="button" class="control-btn" id="emptyOpenPipelineBtn">Open pipeline settings</button>`
        }
      </div>
    `;
    const openBtn = document.getElementById("emptyOpenPipelineBtn");
    if (openBtn) openBtn.addEventListener("click", () => setDrawerOpen(true));
    return;
  }

  const showLangPrefix = state.selectedLayerId === "all" && state.layers.length > 1;
  const frag = document.createDocumentFragment();

  for (const cue of visibleCues) {
    const actualIdx = state.cues.indexOf(cue);
    const row = document.createElement("div");
    row.className = "cue-row";
    row.role = "listitem";
    row.dataset.idx = String(actualIdx);

    const timeVal = formatTimePlain(cue.start_ms);
    const confPct = Math.round((Number(cue.confidence) || 0) * 100);
    const langPrefix = showLangPrefix && cue.lang
      ? `<span class="cue-lang-prefix">${escapeHtml(cue.lang)}</span>`
      : "";
    const reviewCell = cue.review_required
      ? `<span class="cue-status-review">Review</span>`
      : "";

    row.innerHTML = `
      <div class="cue-time-cell">
        <button type="button" class="cue-seek-btn" title="Seek video to ${timeVal}" aria-label="Seek to ${timeVal}">${ICON_SEEK}</button>
        <input type="text" class="cue-time-input" value="${timeVal}" aria-label="Timestamp mm:ss.xx">
      </div>
      <div class="cue-text-cell">
        ${langPrefix}
        <input type="text" class="cue-text-input" value="${escapeHtml(cue.text)}" aria-label="Lyric line text">
      </div>
      <div class="cue-conf-cell">
        ${reviewCell}
        <span>${confPct}%</span>
      </div>
      <div class="cue-actions-cell">
        <button type="button" class="row-action-btn snap-btn" title="Set timestamp to current playhead" aria-label="Set timestamp to playhead">${ICON_SNAP}</button>
        <button type="button" class="row-action-btn danger del-btn" title="Remove cue line" aria-label="Remove cue line">${ICON_TRASH}</button>
      </div>
    `;

    row.querySelector(".cue-seek-btn").addEventListener("click", () => {
      seekTo(cue.start_ms);
    });

    const timeInput = row.querySelector(".cue-time-input");
    timeInput.addEventListener("change", () => {
      const parsed = parseTimecodeInput(timeInput.value);
      if (parsed === null) {
        timeInput.value = formatTimePlain(cue.start_ms);
        showNotice("Use mm:ss.xx format for timestamps, such as 01:12.40.", "error", 3500);
        return;
      }
      const prevDur = Math.max(500, (cue.end_ms || cue.start_ms + 3000) - cue.start_ms);
      cue.start_ms = parsed;
      cue.end_ms = parsed + prevDur;
      cue.timing_source = "manual";
      cue.words = [];
      state.cues.sort((a, b) => a.start_ms - b.start_ms);
      setDirty(true);
      syncCuesToRawText();
      renderCueList();
      renderPlaybackFrame();
    });

    const textInput = row.querySelector(".cue-text-input");
    textInput.addEventListener("focus", () => {
      if (!state.isPlaying) seekTo(cue.start_ms);
    });
    textInput.addEventListener("input", () => {
      cue.text = textInput.value;
      cue.words = [];
      setDirty(true);
      syncCuesToRawText();
      renderPlaybackFrame();
    });

    row.querySelector(".snap-btn").addEventListener("click", () => {
      const prevDur = Math.max(500, (cue.end_ms || cue.start_ms + 3000) - cue.start_ms);
      cue.start_ms = state.playbackTimeMs;
      cue.end_ms = state.playbackTimeMs + prevDur;
      cue.timing_source = "manual";
      cue.words = [];
      state.cues.sort((a, b) => a.start_ms - b.start_ms);
      setDirty(true);
      syncCuesToRawText();
      renderCueList();
      renderPlaybackFrame();
    });

    row.querySelector(".del-btn").addEventListener("click", () => {
      const idx = state.cues.indexOf(cue);
      if (idx >= 0) {
        state.cues.splice(idx, 1);
        setDirty(true);
        syncCuesToRawText();
        renderSummary();
        renderCueList();
        renderPlaybackFrame();
      }
    });

    frag.appendChild(row);
  }

  container.innerHTML = "";
  container.appendChild(frag);
}

function renderPlaybackFrame() {
  if (el.timeCurrent) el.timeCurrent.textContent = formatTimePlain(state.playbackTimeMs);
  if (el.timeDuration) el.timeDuration.textContent = formatTimePlain(state.durationMs);
  if (el.timelineCanvas) {
    el.timelineCanvas.setAttribute("aria-valuemax", String(state.durationMs));
    el.timelineCanvas.setAttribute("aria-valuenow", String(state.playbackTimeMs));
  }

  const layerCues = getLayerCues();
  const offsetMs = Number(state.metadata.offset_ms || 0);
  const effectiveMs = state.playbackTimeMs - offsetMs;

  let localIdx = -1;
  for (let i = 0; i < layerCues.length; i++) {
    const c = layerCues[i];
    if (effectiveMs < c.start_ms) break;
    if (effectiveMs < karaokeDisplayEnd(c, layerCues[i + 1])) {
      localIdx = i;
      break;
    }
  }

  let nextIdx = -1;
  if (localIdx < 0) {
    nextIdx = layerCues.findIndex((c) => c.start_ms > effectiveMs);
  }

  const activeCue = localIdx >= 0 ? layerCues[localIdx] : null;
  const prevText =
    localIdx > 0
      ? layerCues[localIdx - 1].text
      : nextIdx > 0
        ? layerCues[nextIdx - 1].text
        : "";
  const currText = activeCue
    ? activeCue.text
    : layerCues.length > 0
      ? "Instrumental break"
      : "Ready for playback";
  const nextText =
    localIdx >= 0
      ? localIdx < layerCues.length - 1
        ? layerCues[localIdx + 1].text
        : ""
      : nextIdx >= 0
        ? layerCues[nextIdx].text
        : "";

  let activeHtml = escapeHtml(currText);
  if (activeCue && Array.isArray(activeCue.words) && activeCue.words.length > 0) {
    const spans = activeCue.words
      .map((w) => {
        if (!w || typeof w !== "object") return "";
        const wt = String(w.word ?? w.text ?? "").trim();
        if (!wt) return "";
        const ws = typeof w.start_ms === "number" ? w.start_ms : activeCue.start_ms;
        const sung = effectiveMs >= ws ? " sung" : "";
        return `<span class="stage-word${sung}">${escapeHtml(wt)}</span>`;
      })
      .filter(Boolean);
    if (spans.length > 0) {
      const lang = String(activeCue.lang || "").toLowerCase();
      const unspaced =
        lang === "ja" ||
        lang === "zh" ||
        lang === "ko" ||
        (/[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]/.test(currText) && !/\s/.test(currText.trim()));
      activeHtml = spans.join(unspaced ? "" : " ");
    }
  }

  el.stagePrev.textContent = prevText;
  el.stageActive.innerHTML = activeHtml;
  el.stageNext.textContent = nextText;

  // Video lower-third overlay
  const showOverlay = Boolean(
    state.overlayEnabled &&
      el.studioVideo &&
      !el.studioVideo.hidden &&
      activeCue &&
      activeCue.text
  );
  el.videoLyricOverlay.hidden = !showOverlay;
  if (showOverlay) {
    el.videoLyricOverlayText.textContent = activeCue.text;
  }

  // Highlight active row in cue list
  const activeGlobalIdx = activeCue ? state.cues.indexOf(activeCue) : -1;
  let activeRow = null;
  el.cueList.querySelectorAll(".cue-row").forEach((row) => {
    const isCurrent = activeGlobalIdx >= 0 && Number(row.dataset.idx) === activeGlobalIdx;
    row.classList.toggle("playing", isCurrent);
    if (isCurrent) activeRow = row;
  });

  if (activeGlobalIdx !== state.lastActiveIdx) {
    state.lastActiveIdx = activeGlobalIdx;
    if (activeRow && state.isPlaying && typeof activeRow.scrollIntoView === "function") {
      activeRow.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  drawTimeline(layerCues, activeCue);
}

// -------------------------------------------------------------------------
// Cue-Density Timeline Canvas
// -------------------------------------------------------------------------

function drawTimeline(layerCues, activeCue) {
  const canvas = el.timelineCanvas;
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);

  const width = rect.width;
  const height = rect.height;
  const duration = Math.max(1000, state.durationMs);

  const styles = getComputedStyle(document.documentElement);
  const colTick = styles.getPropertyValue("--line").trim() || "#d6dce6";
  const colAccent = styles.getPropertyValue("--accent").trim() || "#1745c8";
  const colWarn = styles.getPropertyValue("--timeline-warn").trim() || "#c2571a";
  const colBar = styles.getPropertyValue("--timeline-bar").trim() || "#94a3b8";
  const colWash = styles.getPropertyValue("--accent-wash").trim() || "rgba(23, 69, 200, 0.08)";
  const colHover = styles.getPropertyValue("--timeline-hover").trim() || "rgba(17, 22, 31, 0.25)";

  ctx.clearRect(0, 0, width, height);

  // Subtle baseline ruler ticks every 30s
  ctx.fillStyle = colTick;
  const stepMs = duration > 360000 ? 60000 : 30000;
  for (let t = stepMs; t < duration; t += stepMs) {
    const x = Math.round((t / duration) * width) + 0.5;
    ctx.fillRect(x, height - 8, 1, 8);
  }

  // Cue density blocks & waveform-inspired acoustic bars
  const barTop = 8;
  const barHeight = height - 18;

  for (let i = 0; i < layerCues.length; i++) {
    const c = layerCues[i];
    const startX = (c.start_ms / duration) * width;
    const endMs = Math.min(duration, c.end_ms || c.start_ms + 2500);
    const endX = Math.max(startX + 2.5, (endMs / duration) * width);
    const isCurrent = activeCue === c;

    if (isCurrent) {
      ctx.fillStyle = colAccent;
    } else if (c.review_required) {
      ctx.fillStyle = colWarn;
    } else {
      ctx.fillStyle = colBar;
    }

    const density = Math.min(1, Math.max(0.32, String(c.text || "").length / 36));
    const bh = Math.round(barHeight * density);
    const by = Math.round(barTop + (barHeight - bh) / 2);
    ctx.fillRect(startX, by, Math.max(2, endX - startX - 1), bh);
  }

  // Played region wash
  const playX = Math.max(0, Math.min(width, (state.playbackTimeMs / duration) * width));
  ctx.fillStyle = colWash;
  ctx.fillRect(0, 0, playX, height);

  // Hover indicator
  if (state.hoverTimeMs !== null) {
    const hx = (state.hoverTimeMs / duration) * width;
    ctx.fillStyle = colHover;
    ctx.fillRect(Math.round(hx), 0, 1, height);
  }

  // Playhead needle
  ctx.fillStyle = colAccent;
  ctx.fillRect(Math.round(playX) - 1, 0, 2, height);

  ctx.restore();
}

function timeFromPointerEvent(e) {
  const rect = el.timelineCanvas.getBoundingClientRect();
  if (rect.width <= 0) return 0;
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  return Math.round(ratio * state.durationMs);
}

// -------------------------------------------------------------------------
// Raw LRC Sync, Copy, and Download
// -------------------------------------------------------------------------

function syncCuesToRawText() {
  const targetCues = getLayerCues();
  const lines = [
    `[ti:${state.metadata.title || ""}]`,
    `[ar:${state.metadata.artist || ""}]`,
    `[by:${state.metadata.by || "Lyra OCR"}]`,
    `[offset:${state.metadata.offset_ms || 0}]`,
  ];
  for (const c of targetCues) {
    lines.push(`${formatTimestampBracket(c.start_ms)}${c.text}`);
  }
  state.lrcText = `${lines.join("\n")}\n`;
  if (el.rawLrcEditor) {
    el.rawLrcEditor.value = state.lrcText;
  }
  state.rawDirty = false;
}

function applyRawEditorToCues({ silent = false } = {}) {
  const rawText = el.rawLrcEditor ? el.rawLrcEditor.value : state.lrcText;
  const activeLayer = getActiveLayerObj();
  const { cues: parsedCues, metadata } = parseLrcText(rawText, activeLayer);
  state.metadata = { ...state.metadata, ...metadata };

  if (activeLayer && state.layers.length > 1) {
    const otherCues = state.cues.filter((c) => String(c.layer_id) !== String(activeLayer.layer_id));
    state.cues = [...otherCues, ...parsedCues].sort((a, b) => a.start_ms - b.start_ms);
    activeLayer.n_cues = parsedCues.length;
  } else {
    state.cues = parsedCues;
  }

  state.rawDirty = false;
  setDirty(true);
  renderAll();
  if (!silent) {
    showNotice(`Applied ${parsedCues.length} raw lines to cue list.`, "success", 3000);
  }
}

function getExportLrcText() {
  if (state.rawDirty && el.rawLrcEditor) return el.rawLrcEditor.value;
  syncCuesToRawText();
  return state.lrcText;
}

function copyLrcToClipboard() {
  const text = getExportLrcText();
  navigator.clipboard
    .writeText(text)
    .then(() => showNotice("Copied LRC text to clipboard.", "success", 2800))
    .catch(() => showNotice("Clipboard copy failed in this browser context.", "error", 3500));
}

function downloadLrc() {
  const text = getExportLrcText();
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);

  const activeLayer = getActiveLayerObj();
  let filename = "lyrics.lrc";
  if (activeLayer && activeLayer.path) {
    filename = basename(activeLayer.path);
  } else if (state.outLrc) {
    filename = basename(state.outLrc);
  } else if (state.metadata.title) {
    filename = `${state.metadata.title.replace(/[^\w\- ]+/g, "").trim() || "lyrics"}.lrc`;
  }

  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
  showNotice(`Downloaded ${filename}.`, "success", 2800);
}

function addCueAtPlayhead() {
  const activeLayer = getActiveLayerObj();
  const newCue = {
    start_ms: state.playbackTimeMs,
    end_ms: state.playbackTimeMs + 2500,
    text: "New lyric line",
    confidence: 1.0,
    review_required: false,
    timing_source: "manual",
    source_track_ids: [],
    source_segment_ids: [],
  };
  if (activeLayer) {
    newCue.layer_id = activeLayer.layer_id;
    newCue.lang = activeLayer.lang;
    activeLayer.n_cues = (activeLayer.n_cues || 0) + 1;
  }

  state.cues.push(newCue);
  state.cues.sort((a, b) => a.start_ms - b.start_ms);
  setDirty(true);
  syncCuesToRawText();
  renderAll();
  setEditorMode("studio");

  const idx = state.cues.indexOf(newCue);
  const input = el.cueList.querySelector(`.cue-row[data-idx="${idx}"] .cue-text-input`);
  if (input) {
    input.focus();
    input.select();
  }
}

// -------------------------------------------------------------------------
// Mode & Drawer Controls
// -------------------------------------------------------------------------

function setEditorMode(mode) {
  if (mode === "studio" && state.rawDirty) {
    applyRawEditorToCues({ silent: true });
  }
  state.editorMode = mode;

  const isRaw = mode === "raw";
  el.modeStudioBtn.classList.toggle("active", !isRaw);
  el.modeStudioBtn.setAttribute("aria-selected", !isRaw ? "true" : "false");
  el.modeRawBtn.classList.toggle("active", isRaw);
  el.modeRawBtn.setAttribute("aria-selected", isRaw ? "true" : "false");

  el.editorHeading.textContent = isRaw ? "Raw LRC" : "Lyric cues";
  el.cueSheetView.hidden = isRaw;
  el.editorFilterBar.hidden = isRaw;
  el.rawSheetView.hidden = !isRaw;

  if (isRaw) {
    if (!state.rawDirty) syncCuesToRawText();
    updateRawHint();
  }
}

function setDrawerOpen(open) {
  el.pipelineDrawer.classList.toggle("open", open);
  el.pipelineDrawer.setAttribute("aria-hidden", open ? "false" : "true");
  el.drawerBackdrop.hidden = !open;
  el.pipelineDrawerToggle.classList.toggle("active", open);
  el.pipelineDrawerToggle.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) {
    pollBackgroundJobs();
  }
}

async function pollBackgroundJobs() {
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) return;
    const data = await res.json();
    const active = (data.jobs || []).filter((j) => j.state === "running" || j.state === "queued");
    if (active.length > 0 && el.jobStatusBox) {
      el.jobStatusBox.hidden = false;
      el.jobStatusTitle.textContent = `Background queue (${active.length} active)`;
      el.jobStatusDetail.textContent = active
        .slice(0, 3)
        .map((j) => `${j.kind || "job"}: ${j.state}`)
        .join(", ");
    }
  } catch {
    // Ignore when backend job queue is inactive
  }
}

// -------------------------------------------------------------------------
// Event Binding
// -------------------------------------------------------------------------

function bindEvents() {
  // Header controls
  el.artifactSelect.addEventListener("change", () => {
    const selected = el.artifactSelect.value.trim();
    if (selected) {
      if (el.videoPathInput) el.videoPathInput.value = "";
      tryLoadArtifactLrc(selected);
    }
  });

  el.hideArtifactBtn.addEventListener("click", () => {
    const val = el.artifactSelect.value.trim();
    if (!val) {
      showNotice("Select an artifact to hide.", "info", 2800);
      return;
    }
    hideArtifactPath(val);
    renderArtifactSelect();
    showNotice(`Hidden ${basename(val)} from list.`, "info", 3000);
  });

  el.deleteArtifactBtn.addEventListener("click", handleDeleteArtifact);

  el.restoreHiddenBtn.addEventListener("click", () => {
    clearHiddenArtifacts();
    renderArtifactSelect();
    showNotice("Restored all hidden artifacts.", "success", 2800);
  });

  el.modeStudioBtn.addEventListener("click", () => setEditorMode("studio"));
  el.modeRawBtn.addEventListener("click", () => setEditorMode("raw"));

  el.pipelineDrawerToggle.addEventListener("click", () => {
    const isOpen = el.pipelineDrawer.classList.contains("open");
    setDrawerOpen(!isOpen);
  });
  el.closeDrawerBtn.addEventListener("click", () => setDrawerOpen(false));
  el.drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));

  // Video element events
  el.studioVideo.addEventListener("loadedmetadata", () => {
    if (Number.isFinite(el.studioVideo.duration) && el.studioVideo.duration > 0) {
      state.durationMs = Math.round(el.studioVideo.duration * 1000);
      if (Number.isFinite(state.pendingSeekMs) && state.pendingSeekMs > 0) {
        const target = state.pendingSeekMs;
        state.pendingSeekMs = null;
        seekTo(target);
        return;
      }
      renderPlaybackFrame();
    }
  });
  el.studioVideo.addEventListener("play", () => {
    state.isPlaying = true;
    if (state.fallbackTimer) {
      clearInterval(state.fallbackTimer);
      state.fallbackTimer = null;
    }
    updatePlayButton();
    startRafLoop();
  });
  el.studioVideo.addEventListener("pause", () => {
    state.isPlaying = false;
    stopRafLoop();
    updatePlayButton();
  });
  el.studioVideo.addEventListener("ended", () => {
    state.isPlaying = false;
    stopRafLoop();
    updatePlayButton();
  });
  el.studioVideo.addEventListener("seeked", () => {
    state.playbackTimeMs = Math.round(el.studioVideo.currentTime * 1000);
    renderPlaybackFrame();
  });
  el.studioVideo.addEventListener("click", togglePlayback);

  // Theme toggle
  if (el.themeToggleBtn) {
    el.themeToggleBtn.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark", { persist: true });
    });
  }

  // Transport controls
  el.playToggleBtn.addEventListener("click", togglePlayback);
  el.stepBackBtn.addEventListener("click", () => seekTo(state.playbackTimeMs - 5000));
  el.stepFwdBtn.addEventListener("click", () => seekTo(state.playbackTimeMs + 5000));
  el.muteToggleBtn.addEventListener("click", () => {
    if (!el.studioVideo) return;
    el.studioVideo.muted = !el.studioVideo.muted;
    el.muteToggleBtn.setAttribute("aria-pressed", el.studioVideo.muted ? "true" : "false");
    el.muteToggleBtn.innerHTML = el.studioVideo.muted ? ICON_VOL_OFF : ICON_VOL_ON;
    el.muteToggleBtn.setAttribute("aria-label", el.studioVideo.muted ? "Unmute audio" : "Mute audio");
  });
  el.overlayToggle.addEventListener("change", () => {
    state.overlayEnabled = el.overlayToggle.checked;
    renderPlaybackFrame();
  });
  el.speedSelect.addEventListener("change", () => {
    state.playbackRate = parseFloat(el.speedSelect.value) || 1.0;
    if (el.studioVideo) el.studioVideo.playbackRate = state.playbackRate;
  });

  // Timeline canvas scrubbing
  el.timelineCanvas.addEventListener("pointerdown", (e) => {
    state.draggingTimeline = true;
    el.timelineCanvas.setPointerCapture(e.pointerId);
    seekTo(timeFromPointerEvent(e));
  });
  el.timelineCanvas.addEventListener("pointermove", (e) => {
    const ms = timeFromPointerEvent(e);
    state.hoverTimeMs = ms;
    el.timeHover.textContent = formatTimePlain(ms);
    if (state.draggingTimeline) {
      seekTo(ms);
    } else {
      drawTimeline(getLayerCues(), null);
    }
  });
  el.timelineCanvas.addEventListener("pointerup", (e) => {
    state.draggingTimeline = false;
    try {
      el.timelineCanvas.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if not captured
    }
  });
  el.timelineCanvas.addEventListener("pointerleave", () => {
    state.hoverTimeMs = null;
    el.timeHover.textContent = "";
    renderPlaybackFrame();
  });
  el.timelineCanvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekTo(state.playbackTimeMs - 2000);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekTo(state.playbackTimeMs + 2000);
    }
  });

  // Editor actions
  el.addCueBtn.addEventListener("click", addCueAtPlayhead);
  el.copyLrcBtn.addEventListener("click", copyLrcToClipboard);
  el.downloadLrcBtn.addEventListener("click", downloadLrc);
  el.saveLrcBtn.addEventListener("click", handleSaveLrc);

  el.cueSearchInput.addEventListener("input", () => {
    state.searchQuery = el.cueSearchInput.value;
    renderCueList();
    renderPlaybackFrame();
  });

  el.reviewOnlyToggle.addEventListener("change", () => {
    state.reviewOnly = el.reviewOnlyToggle.checked;
    renderCueList();
    renderPlaybackFrame();
  });

  el.rawLrcEditor.addEventListener("input", () => {
    setDirty(true, { raw: true });
  });

  el.syncRawToCuesBtn.addEventListener("click", () => {
    applyRawEditorToCues({ silent: false });
  });

  // Pipeline drawer actions
  el.generateLrcBtn.addEventListener("click", handleGenerateLrc);
  el.loadLrcPathBtn.addEventListener("click", () => loadLrcByPath(el.loadLrcPathInput.value));
  el.showDatasetRunsToggle.addEventListener("change", () => {
    state.showDatasetRuns = el.showDatasetRunsToggle.checked;
    renderArtifactSelect();
  });

  el.resetStudioBtn.addEventListener("click", () => {
    ++state.loadSeq;
    clearLoadedState();
    el.artifactSelect.value = "";
    el.videoPathInput.value = "";
    el.loadLrcPathInput.value = "";
    el.titleInput.value = "";
    el.artistInput.value = "";
    el.offsetMsInput.value = "0";
    clearNotice();
    renderAll();
    setDrawerOpen(false);
    showNotice("Workspace reset.", "info", 2400);
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && el.pipelineDrawer.classList.contains("open")) {
      setDrawerOpen(false);
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      handleSaveLrc();
      return;
    }
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const isTyping = tag === "input" || tag === "textarea" || tag === "select";
    if (!isTyping && e.code === "Space") {
      e.preventDefault();
      togglePlayback();
    }
  });

  window.addEventListener("resize", () => {
    renderPlaybackFrame();
  });
}

// -------------------------------------------------------------------------
// Bootstrap
// -------------------------------------------------------------------------

function applyTheme(theme, { persist = false } = {}) {
  const next = theme === "dark" ? "dark" : "light";
  state.theme = next;
  if (next === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
  if (el.themeToggleBtn) {
    const isDark = next === "dark";
    el.themeToggleBtn.setAttribute("aria-pressed", isDark ? "true" : "false");
    el.themeToggleBtn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
    el.themeToggleBtn.setAttribute("title", isDark ? "Switch to light mode" : "Switch to dark mode");
    el.themeToggleBtn.innerHTML = isDark ? ICON_SUN : ICON_MOON;
  }
  if (persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Ignore storage errors
    }
  }
  renderPlaybackFrame();
}

function initTheme() {
  let initial = "light";
  const params = new URLSearchParams(window.location.search);
  const qTheme = params.get("theme");
  if (qTheme === "dark" || qTheme === "light") {
    initial = qTheme;
  } else {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") {
        initial = saved;
      } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
        initial = "dark";
      }
    } catch {
      // Ignore storage errors
    }
  }
  applyTheme(initial, { persist: false });
}

document.addEventListener("DOMContentLoaded", () => {
  cacheElements();
  initTheme();
  bindEvents();
  renderAll();
  fetchArtifacts({ autoSelect: true });
});
