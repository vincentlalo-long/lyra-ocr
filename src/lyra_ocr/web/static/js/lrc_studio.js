// =========================================================================
// LRC Studio: Video-to-LRC Generation, Cue Inspector, Synchronized Player
// =========================================================================

import { activeTab } from "./router.js";
import { artifactOption, clearHiddenArtifacts, getHiddenArtifacts, hideArtifact, showToast } from "./core.js";

let currentCues = [];
let currentMetadata = { title: "", artist: "", album: "", by: "Lyra OCR", offset_ms: 0 };
let currentLrcText = "";
let currentArtifactDir = "";
let currentVideoPath = "";
let currentOutLrc = "";
let allLayers = [];
let selectedLayerId = "all";
let rawDirty = false;
let playbackTimeMs = 0;

let isPlaying = false;
let playTimer = null;
let videoRafId = null;
let lastHighlightedIdx = -1;
let maxDurationMs = 180000;
let studioVideo = null;

let allRawArtifacts = [];
let showDatasetRuns = false;
let artifactLoadSeq = 0;

const ICON_PLAY = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 3 20 12 6 21 6 3"></polygon></svg>`;
const ICON_PAUSE = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg>`;
const ICON_CLOSE = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>`;
const ICON_FILE = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>`;
const ICON_GLOBE = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="2" y1="12" x2="22" y2="12"></line><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path></svg>`;
const ICON_WARN = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`;
const ICON_CACHE = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="1 4 1 10 7 10"></polyline><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"></path></svg>`;

export async function initLrcStudio() {
  await loadArtifactOptions();
  bindStudioEvents();
  attachVideoEvents();
}

async function loadArtifactOptions() {
  const select = document.getElementById("lrcArtifactSelect");
  if (!select) return;

  try {
    const res = await fetch("/api/artifacts");
    if (!res.ok) return;
    const data = await res.json();
    allRawArtifacts = data.artifacts || [];
    renderArtifactDropdown();
  } catch (err) {
    console.warn("Failed to load artifacts for LRC studio", err);
  }
}

function renderArtifactDropdown() {
  const select = document.getElementById("lrcArtifactSelect");
  if (!select) return;

  const currentVal = select.value;
  const hidden = getHiddenArtifacts();
  const visible = allRawArtifacts.filter(a => !hidden.has(a.path));
  const outputs = visible.filter(a => a.kind === "output" || a.path.startsWith("outputs/") || a.path.startsWith("artifacts/"));
  const datasetRuns = visible.filter(a => a.kind === "dataset_run" || a.path.startsWith("datasets/"));

  select.innerHTML = '<option value="">-- Choose Existing Artifact Directory --</option>';

  if (outputs.length > 0) {
    const group = document.createElement("optgroup");
    group.label = "Outputs";
    for (const art of outputs) {
      group.appendChild(artifactOption(art));
    }
    select.appendChild(group);
  }

  if (showDatasetRuns && datasetRuns.length > 0) {
    const group = document.createElement("optgroup");
    group.label = `Dataset Runs (${datasetRuns.length})`;
    for (const art of datasetRuns) {
      group.appendChild(artifactOption(art));
    }
    select.appendChild(group);
  }

  if (currentVal && [...select.options].some(o => o.value === currentVal)) {
    select.value = currentVal;
  }

  select.title = select.selectedOptions[0]?.title || "";

  const toggleBtn = document.getElementById("lrcToggleDatasetsBtn");
  if (toggleBtn) {
    toggleBtn.textContent = showDatasetRuns
      ? `Hide Dataset Runs (${datasetRuns.length})`
      : `Show Dataset Runs (${datasetRuns.length})`;
    const container = toggleBtn.closest(".config-group") || toggleBtn;
    container.style.display = datasetRuns.length ? "" : "none";
  }

  const restoreBtn = document.getElementById("lrcRestoreHiddenBtn");
  if (restoreBtn) {
    restoreBtn.style.display = hidden.size > 0 ? "" : "none";
    restoreBtn.title = `Restore ${hidden.size} hidden artifact(s)`;
    restoreBtn.setAttribute("aria-label", restoreBtn.title);
  }
}

export function clearLoadedStudioState() {
  stopVideoSyncLoop();
  lastHighlightedIdx = -1;
  currentCues = [];
  currentMetadata = { title: "", artist: "", album: "", by: "Lyra OCR", offset_ms: 0 };
  currentLrcText = "";
  currentArtifactDir = "";
  currentVideoPath = "";
  currentOutLrc = "";
  allLayers = [];
  selectedLayerId = "all";
  rawDirty = false;
  playbackTimeMs = 0;
  maxDurationMs = 180000;
  if (isPlaying) togglePlayback();

  const scrubber = document.getElementById("studioScrubber");
  if (scrubber) {
    scrubber.max = maxDurationMs;
    scrubber.value = 0;
  }
  const timeLabel = document.getElementById("studioCurrentTime");
  if (timeLabel) timeLabel.textContent = "00:00.00";

  const layerSel = document.getElementById("studioLayerSelect");
  if (layerSel) {
    layerSel.innerHTML = "";
    layerSel.style.display = "none";
  }

  setVideoSource("");
  const statsBar = document.getElementById("studioStatsBar");
  if (statsBar) statsBar.innerHTML = "";
  renderCuesList();
  renderKaraokeView();
  syncCuesToRawLrc();
}

export function resetStudioView() {
  ++artifactLoadSeq;
  clearLoadedStudioState();

  const artSelect = document.getElementById("lrcArtifactSelect");
  if (artSelect) {
    artSelect.value = "";
    artSelect.title = "";
  }
  const vidIn = document.getElementById("lrcVideoInput");
  if (vidIn) vidIn.value = "";
  const titleIn = document.getElementById("lrcTitleInput");
  if (titleIn) titleIn.value = "";
  const artistIn = document.getElementById("lrcArtistInput");
  if (artistIn) artistIn.value = "";
  const offsetIn = document.getElementById("lrcOffsetMs");
  if (offsetIn) offsetIn.value = "0";
  const revIn = document.getElementById("lrcIncludeReview");
  if (revIn) revIn.checked = false;
  const forceIn = document.getElementById("lrcForceRerun");
  if (forceIn) forceIn.checked = true;
  const loadIn = document.getElementById("lrcLoadPath");
  if (loadIn) loadIn.value = "";
  const refIn = document.getElementById("lrcReferencePath");
  if (refIn) refIn.value = "";
  const refCheck = document.getElementById("lrcUseReference");
  if (refCheck) refCheck.checked = false;
  const corrSelect = document.getElementById("lrcCorrectSelect");
  if (corrSelect) corrSelect.value = "consensus";

  const banner = document.getElementById("lrcStatusBanner");
  if (banner) banner.style.display = "none";
  const mainCont = document.getElementById("studioMainContainer");
  if (mainCont) mainCont.style.display = "grid";

  showToast("Studio view cleared");
}

function bindStudioEvents() {
  const genBtn = document.getElementById("lrcGenerateBtn");
  if (genBtn && !genBtn.dataset.bound) {
    genBtn.dataset.bound = "true";
    genBtn.addEventListener("click", handleGenerateLrc);
  }

  const artSelect = document.getElementById("lrcArtifactSelect");
  if (artSelect && !artSelect.dataset.bound) {
    artSelect.dataset.bound = "true";
    artSelect.addEventListener("change", () => {
      artSelect.title = artSelect.selectedOptions[0]?.title || "";
      const selectedDir = artSelect.value.trim();
      if (selectedDir) {
        const videoInput = document.getElementById("lrcVideoInput");
        if (videoInput) videoInput.value = "";
        tryLoadExistingArtifactLrc(selectedDir);
      }
    });
  }

  const loadBtn = document.getElementById("lrcLoadBtn");
  if (loadBtn && !loadBtn.dataset.bound) {
    loadBtn.dataset.bound = "true";
    loadBtn.addEventListener("click", handleLoadLrc);
  }

  const hideBtn = document.getElementById("lrcHideArtifactBtn");
  if (hideBtn && !hideBtn.dataset.bound) {
    hideBtn.dataset.bound = "true";
    hideBtn.addEventListener("click", () => {
      const val = artSelect ? artSelect.value : "";
      if (!val) { showToast("Select an artifact to hide from web view"); return; }
      hideArtifact(val);
      showToast(`Hidden from view: ${basename(val)}`);
      renderArtifactDropdown();
    });
  }

  const deleteBtn = document.getElementById("lrcDeleteArtifactBtn");
  if (deleteBtn && !deleteBtn.dataset.bound) {
    deleteBtn.dataset.bound = "true";
    deleteBtn.addEventListener("click", () => {
      const val = artSelect ? artSelect.value : "";
      if (!val) { showToast("Select an artifact to delete"); return; }
      const name = basename(val);
      if (!window.confirm(`Delete artifact "${name}" and all its files from disk?\n\n${val}\n\nThis cannot be undone.`)) return;
      fetch(`/api/artifacts?dir=${encodeURIComponent(val)}`, { method: "DELETE" })
        .then(async (res) => {
          const body = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
          showToast(`Deleted: ${name}`);
          allRawArtifacts = allRawArtifacts.filter(a => a.path !== val);
          if (currentArtifactDir === val) resetStudioView();
          renderArtifactDropdown();
        })
        .catch((err) => showToast(`Delete failed: ${err.message}`));
    });
  }

  const restoreBtn = document.getElementById("lrcRestoreHiddenBtn");
  if (restoreBtn && !restoreBtn.dataset.bound) {
    restoreBtn.dataset.bound = "true";
    restoreBtn.addEventListener("click", () => {
      clearHiddenArtifacts();
      showToast("All hidden artifacts restored");
      renderArtifactDropdown();
    });
  }

  const toggleDsBtn = document.getElementById("lrcToggleDatasetsBtn");
  if (toggleDsBtn && !toggleDsBtn.dataset.bound) {
    toggleDsBtn.dataset.bound = "true";
    toggleDsBtn.addEventListener("click", () => {
      showDatasetRuns = !showDatasetRuns;
      renderArtifactDropdown();
    });
  }

  const resetBtn = document.getElementById("lrcResetStudioBtn");
  if (resetBtn && !resetBtn.dataset.bound) {
    resetBtn.dataset.bound = "true";
    resetBtn.addEventListener("click", resetStudioView);
  }

  const copyBtn = document.getElementById("lrcCopyBtn");
  if (copyBtn && !copyBtn.dataset.bound) {
    copyBtn.dataset.bound = "true";
    copyBtn.addEventListener("click", copyLrcToClipboard);
  }

  const dlBtn = document.getElementById("lrcDownloadBtn");
  if (dlBtn && !dlBtn.dataset.bound) {
    dlBtn.dataset.bound = "true";
    dlBtn.addEventListener("click", downloadLrcFile);
  }

  const saveBtn = document.getElementById("lrcSaveBtn");
  if (saveBtn && !saveBtn.dataset.bound) {
    saveBtn.dataset.bound = "true";
    saveBtn.addEventListener("click", handleSaveLrcChanges);
  }

  const rawArea = document.getElementById("studioRawLrcText");
  if (rawArea && !rawArea.dataset.bound) {
    rawArea.dataset.bound = "true";
    rawArea.addEventListener("input", () => { rawDirty = true; });
  }

  const addCueBtn = document.getElementById("lrcAddCueBtn");
  if (addCueBtn && !addCueBtn.dataset.bound) {
    addCueBtn.dataset.bound = "true";
    addCueBtn.addEventListener("click", handleAddCue);
  }

  const layerSel = document.getElementById("studioLayerSelect");
  if (layerSel && !layerSel.dataset.bound) {
    layerSel.dataset.bound = "true";
    layerSel.addEventListener("change", (e) => {
      selectedLayerId = e.target.value;
      renderCuesList();
      renderKaraokeView();
      syncCuesToRawLrc();
    });
  }


  const playBtn = document.getElementById("studioPlayBtn");
  if (playBtn && !playBtn.dataset.bound) {
    playBtn.dataset.bound = "true";
    playBtn.addEventListener("click", togglePlayback);
  }

  const scrubber = document.getElementById("studioScrubber");
  if (scrubber && !scrubber.dataset.bound) {
    scrubber.dataset.bound = "true";
    scrubber.addEventListener("input", (e) => {
      seekTo(parseInt(e.target.value, 10));
    });
  }

  // Switch between Cues Editor and Raw LRC view
  const tabCues = document.getElementById("studioTabCues");
  const tabRaw = document.getElementById("studioTabRaw");
  if (tabCues && tabRaw) {
    tabCues.addEventListener("click", () => {
      tabCues.classList.add("active");
      tabRaw.classList.remove("active");
      document.getElementById("studioCuesView").style.display = "";
      document.getElementById("studioRawView").style.display = "none";
    });
    tabRaw.addEventListener("click", () => {
      tabRaw.classList.add("active");
      tabCues.classList.remove("active");
      document.getElementById("studioCuesView").style.display = "none";
      document.getElementById("studioRawView").style.display = "";
      syncCuesToRawLrc();
    });
  }
}

function startVideoSyncLoop() {
  if (videoRafId) cancelAnimationFrame(videoRafId);
  function loop() {
    if (studioVideo && !studioVideo.paused && studioVideo.src) {
      playbackTimeMs = Math.round(studioVideo.currentTime * 1000);
      updatePlaybackUI();
      videoRafId = requestAnimationFrame(loop);
    } else {
      videoRafId = null;
    }
  }
  videoRafId = requestAnimationFrame(loop);
}

function stopVideoSyncLoop() {
  if (videoRafId) {
    cancelAnimationFrame(videoRafId);
    videoRafId = null;
  }
}

function attachVideoEvents() {
  studioVideo = document.getElementById("studioVideo");
  if (!studioVideo || studioVideo.dataset.bound) return;
  studioVideo.dataset.bound = "true";

  studioVideo.addEventListener("timeupdate", () => {
    if (studioVideo.src && !studioVideo.paused) {
      playbackTimeMs = Math.round(studioVideo.currentTime * 1000);
      updatePlaybackUI();
    }
  });
  studioVideo.addEventListener("seeked", () => {
    playbackTimeMs = Math.round(studioVideo.currentTime * 1000);
    updatePlaybackUI();
  });
  studioVideo.addEventListener("loadedmetadata", () => {
    if (isFinite(studioVideo.duration) && studioVideo.duration > 0) {
      maxDurationMs = Math.round(studioVideo.duration * 1000);
      const scrubber = document.getElementById("studioScrubber");
      if (scrubber) scrubber.max = maxDurationMs;
    }
  });
  studioVideo.addEventListener("play", () => {
    isPlaying = true;
    clearInterval(playTimer);
    startVideoSyncLoop();
    const btn = document.getElementById("studioPlayBtn");
    if (btn) btn.innerHTML = `${ICON_PAUSE}<span>Pause</span>`;
  });
  studioVideo.addEventListener("pause", () => {
    isPlaying = false;
    stopVideoSyncLoop();
    const btn = document.getElementById("studioPlayBtn");
    if (btn) btn.innerHTML = `${ICON_PLAY}<span>Play</span>`;
  });
  studioVideo.addEventListener("ended", () => {
    isPlaying = false;
    stopVideoSyncLoop();
    const btn = document.getElementById("studioPlayBtn");
    if (btn) btn.innerHTML = `${ICON_PLAY}<span>Play</span>`;
  });
}

function setVideoSource(path) {
  if (!studioVideo) studioVideo = document.getElementById("studioVideo");
  const wrapper = document.getElementById("studioVideoWrapper");
  if (!studioVideo) return;

  if (!path) {
    if (typeof studioVideo.pause === "function") studioVideo.pause();
    if (typeof studioVideo.removeAttribute === "function") {
      studioVideo.removeAttribute("src");
    } else {
      delete studioVideo.src;
    }
    if (typeof studioVideo.load === "function") studioVideo.load();
    if (wrapper) wrapper.style.display = "none";
    return;
  }

  const isRemote = path.startsWith("http://") || path.startsWith("https://");
  studioVideo.src = isRemote ? path : `/api/media?path=${encodeURIComponent(path)}`;
  if (wrapper) wrapper.style.display = "";
}

function parseLrcText(text) {
  const cues = [];
  const timestampRe = /\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]/g;
  for (const raw of (text || "").split(/\r?\n/)) {
    timestampRe.lastIndex = 0;
    const starts = [];
    let match;
    while ((match = timestampRe.exec(raw)) !== null) {
      const minutes = parseInt(match[1], 10);
      const seconds = parseInt(match[2], 10);
      const fraction = match[3] ? parseInt(match[3].padEnd(3, "0"), 10) : 0;
      starts.push((minutes * 60 + seconds) * 1000 + fraction);
    }
    const lyricText = raw.replace(/\[[^\]]*\]/g, "").trim();
    if (!lyricText || starts.length === 0) continue;
    for (const start of starts) {
      cues.push({ start_ms: start, end_ms: start + 3000, text: lyricText, confidence: 1.0, review_required: false });
    }
  }
  cues.sort((a, b) => a.start_ms - b.start_ms);
  cues.forEach((cue, idx) => {
    cue.end_ms = cues[idx + 1] ? cues[idx + 1].start_ms : cue.start_ms + 4000;
  });
  return cues;
}

export function resolveOutLrcPath(dataPath, fallbackOutLrc = "", explicitOutLrc = "") {
  const normalize = (p) => {
    const s = String(p || "").trim();
    return s.endsWith(".cues.json") ? `${s.slice(0, -".cues.json".length)}.lrc` : s;
  };
  if (explicitOutLrc) return normalize(explicitOutLrc);
  const resolvedDataPath = dataPath && !String(dataPath).endsWith(".cues.json") ? String(dataPath) : "";
  return resolvedDataPath || normalize(fallbackOutLrc);
}

export function applyLoadedLrcData(data, { artifactDir = "", fallbackOutLrc = "", explicitOutLrc = "" } = {}) {
  currentCues = Array.isArray(data.cues) && data.cues.length ? data.cues : parseLrcText(data.lrc_text || "");
  currentMetadata = data.metadata || { title: "", artist: "", album: "", by: "Lyra OCR", offset_ms: 0 };
  currentLrcText = data.lrc_text || "";
  currentOutLrc = resolveOutLrcPath(data.path, fallbackOutLrc, explicitOutLrc);
  currentArtifactDir = artifactDir;
  currentVideoPath = data.video_path || "";
  playbackTimeMs = 0;
  setVideoSource(currentVideoPath);
  maxDurationMs = currentCues.length
    ? Math.max(...currentCues.map(c => c.end_ms || c.start_ms)) + 5000
    : 180000;
  const scrubber = document.getElementById("studioScrubber");
  if (scrubber) scrubber.max = maxDurationMs;

  allLayers = data.layers || [];
  selectedLayerId = (data.selected_layer_id !== undefined && data.selected_layer_id !== null)
    ? String(data.selected_layer_id)
    : "all";
  renderLayerSelector(allLayers, data.primary_lang);
  renderCuesList();
  renderKaraokeView();
  syncCuesToRawLrc();
  const mainCont = document.getElementById("studioMainContainer");
  if (mainCont) mainCont.style.display = "grid";
}

export async function tryLoadExistingArtifactLrc(artDir) {
  const reqSeq = ++artifactLoadSeq;
  const dirName = basename(artDir);
  clearLoadedStudioState();
  if (!dirName) return;
  currentArtifactDir = artDir;
  const candidates = [`${artDir}/${dirName}.lrc`, `${artDir}/${dirName}.cues.json`];

  for (const candidate of candidates) {
    try {
      const res = await fetch(`/api/lrc?path=${encodeURIComponent(candidate)}`);
      if (reqSeq !== artifactLoadSeq) return;
      if (!res.ok) continue;
      const data = await res.json();
      if (reqSeq !== artifactLoadSeq) return;
      const isCuesFallback = candidate.endsWith(".cues.json");
      const outLrc = isCuesFallback
        ? `${artDir}/${dirName}.lrc`
        : (data.path || candidate);
      applyLoadedLrcData(data, {
        artifactDir: artDir,
        fallbackOutLrc: outLrc,
        explicitOutLrc: isCuesFallback ? outLrc : "",
      });
      updateStatsSummary({
        n_cues: currentCues.length,
        n_skipped: 0,
        review_required: currentCues.filter(c => c.review_required).length,
        layers: data.layers || [],
        cached: true,
        out_lrc: outLrc,
      });
      showStatus(`Loaded cached LRC (${currentCues.length} cues).`, "success");
      return;
    } catch (_) {
      if (reqSeq !== artifactLoadSeq) return;
      // Ignore probe error and try next candidate
    }
  }
  if (reqSeq !== artifactLoadSeq) return;
  showStatus(`Selected ${dirName} — click Generate LRC to build synchronized lyrics.`, "info");
}

async function handleLoadLrc() {
  const input = document.getElementById("lrcLoadPath");
  const lrcPath = (input ? input.value : "").trim();
  if (!lrcPath) {
    showStatus("Enter a .lrc file path to load for side-by-side testing.", "error");
    return;
  }

  const reqSeq = ++artifactLoadSeq;
  try {
    const res = await fetch(`/api/lrc?path=${encodeURIComponent(lrcPath)}`);
    const data = await res.json();
    if (reqSeq !== artifactLoadSeq) return;
    if (!res.ok) throw new Error(data.error || "Failed to load LRC");

    applyLoadedLrcData(data, { artifactDir: "", fallbackOutLrc: lrcPath });
    showStatus(
      `Loaded ${currentCues.length} cues${currentVideoPath ? " with video" : " (no video path found)"}.`,
      "success"
    );
  } catch (err) {
    showStatus(`Load error: ${err.message}`, "error");
  }
}


async function handleGenerateLrc() {
  const genBtn = document.getElementById("lrcGenerateBtn");
  const statusEl = document.getElementById("lrcStatusBanner");
  const artDir = document.getElementById("lrcArtifactSelect").value.trim();
  const videoPath = document.getElementById("lrcVideoInput").value.trim();

  if (!artDir && !videoPath) {
    showStatus("Please specify a video file path or choose an existing artifact directory.", "error");
    return;
  }

  const payload = {
    artifact_dir: artDir || undefined,
    video_path: videoPath || undefined,
    tracker: document.getElementById("lrcTrackerSelect").value,
    correct_method: document.getElementById("lrcCorrectSelect").value,
    vocal_lang: document.getElementById("lrcVocalLangSelect").value,
    include_review: document.getElementById("lrcIncludeReview").checked,
    refine: document.getElementById("lrcRefineTiming").checked,
    offset_ms: parseInt(document.getElementById("lrcOffsetMs").value || "0", 10),
    title: document.getElementById("lrcTitleInput").value.trim(),
    artist: document.getElementById("lrcArtistInput").value.trim(),
    force: document.getElementById("lrcForceRerun").checked,
    use_reference: document.getElementById("lrcUseReference").checked,
    no_caption_fallback: document.getElementById("lrcNoCaptionFallback") ? document.getElementById("lrcNoCaptionFallback").checked : false,
    reference_path: document.getElementById("lrcReferencePath").value.trim() || undefined,
  };

  genBtn.disabled = true;
  const isUrl = videoPath.startsWith("http://") || videoPath.startsWith("https://");
  genBtn.innerHTML = isUrl
    ? '<span class="spinner"></span> Downloading & Processing Video...'
    : '<span class="spinner"></span> Processing OCR & Generating LRC...';
  showStatus(
    isUrl
      ? "Downloading YouTube video & extracting synchronized lyrics..."
      : "Processing video and extracting synchronized lyrics...",
    "info"
  );

  try {
    const res = await fetch("/api/lrc/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: jsonStringify(payload),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Generation failed");
    }

    currentCues = data.cues || [];
    currentMetadata = data.metadata || payload;
    currentLrcText = data.lrc_text || "";
    currentOutLrc = data.out_lrc || "";
    currentArtifactDir = artDir;
    currentVideoPath = data.video_path || videoPath;
    setVideoSource(currentVideoPath);

    // Estimate duration from cues
    if (currentCues.length > 0) {
      maxDurationMs = Math.max(...currentCues.map(c => c.end_ms || c.start_ms)) + 5000;
    }
    const scrubber = document.getElementById("studioScrubber");
    if (scrubber) {
      scrubber.max = maxDurationMs;
    }

    ++artifactLoadSeq;
    allLayers = data.layers || [];
    selectedLayerId = (data.selected_layer_id !== undefined && data.selected_layer_id !== null)
      ? String(data.selected_layer_id)
      : "all";
    renderLayerSelector(allLayers, data.primary_lang);
    renderCuesList();
    renderKaraokeView();
    syncCuesToRawLrc();
    updateStatsSummary(data);

    showStatus(`Generated ${data.n_cues} lyric cues successfully! Saved to: ${data.out_lrc}`, "success");

    document.getElementById("studioMainContainer").style.display = "grid";
    loadArtifactOptions();
  } catch (err) {
    showStatus(`Error: ${err.message}`, "error");
  } finally {
    genBtn.disabled = false;
    genBtn.innerHTML = `${ICON_PLAY}<span>Generate LRC</span>`;
  }
}

function renderLayerSelector(layers, primaryLang) {
  const select = document.getElementById("studioLayerSelect");
  if (!select) return;
  allLayers = Array.isArray(layers) ? layers : [];
  if (allLayers.length === 0) {
    select.innerHTML = "";
    select.style.display = "none";
    selectedLayerId = "all";
    return;
  }

  // Primary language first so the default view is one clean, single-language table.
  const ordered = [...allLayers].sort((a, b) => {
    const ap = primaryLang && a.lang === primaryLang ? 0 : 1;
    const bp = primaryLang && b.lang === primaryLang ? 0 : 1;
    return ap - bp || String(a.layer_id).localeCompare(String(b.layer_id));
  });

  select.innerHTML = "";
  ordered.forEach((layer) => {
    const opt = document.createElement("option");
    opt.value = String(layer.layer_id);
    const isPrimary = primaryLang && layer.lang === primaryLang ? " ★" : "";
    opt.textContent = `Layer ${layer.layer_id} [${layer.lang}] (${layer.n_cues} cues)${isPrimary}`;
    select.appendChild(opt);
  });

  if (ordered.length > 1) {
    const allOpt = document.createElement("option");
    allOpt.value = "all";
    allOpt.textContent = `All Layers (merged, ${currentCues.length} cues)`;
    select.appendChild(allOpt);
    select.style.display = "inline-block";
  } else {
    select.style.display = "none";
  }

  // Open on selected layer if present and valid; otherwise open on primary/first layer.
  if (selectedLayerId && (selectedLayerId === "all" || ordered.some(l => String(l.layer_id) === String(selectedLayerId)))) {
    select.value = selectedLayerId;
  } else {
    selectedLayerId = String(ordered[0].layer_id);
    select.value = selectedLayerId;
  }
}

function currentLayer() {
  if (selectedLayerId === "all" || selectedLayerId === "" || selectedLayerId === null) return null;
  return allLayers.find(l => String(l.layer_id) === String(selectedLayerId)) || null;
}

function cuesForSelectedLayer() {
  const base = (allLayers.length <= 1 || selectedLayerId === "all" || !selectedLayerId)
    ? currentCues
    : currentCues.filter(c => String(c.layer_id) === String(selectedLayerId));
  return [...base].sort((a, b) => (a.start_ms - b.start_ms) || ((a.y_center || 0) - (b.y_center || 0)));
}

export function updateStatsSummary(data) {
  const container = document.getElementById("studioStatsBar");
  if (!container) return;
  const hasRef = (data.n_reference_matches || 0) > 0 || (data.n_reference_gap_fills || 0) > 0;
  const isCaption = Boolean(data.reference_source && data.reference_source.includes("caption"));
  const layerBadges = (data.layers && data.layers.length > 1)
    ? data.layers.map(l => `<span class="stat-badge" title="${escapeHtml(l.path || "")}">${ICON_GLOBE} ${escapeHtml(basename(l.path || ""))} <strong>${escapeHtml(l.lang)}</strong> (${escapeHtml(String(l.n_cues ?? 0))})</span>`).join(" ")
    : "";
  container.innerHTML = `
    <span class="stat-badge"><strong>${data.n_cues || 0}</strong> Accepted Cues</span>
    <span class="stat-badge"><strong>${data.n_skipped || 0}</strong> Filtered Distractors</span>
    <span class="stat-badge ${data.review_required > 0 ? "warning" : ""}"><strong>${data.review_required || 0}</strong> Review Flags</span>
    ${layerBadges}
    ${data.cached ? `<span class="stat-badge warning">${ICON_CACHE} Loaded from cached LRC</span>` : ""}
    ${hasRef ? `<span class="stat-badge"><strong>${data.n_reference_matches || 0}</strong> Ref Matches, <strong>${data.n_reference_gap_fills || 0}</strong> Gap Fills (${escapeHtml(data.reference_source || "ref")})</span>` : ""}
    ${isCaption ? `<span class="stat-badge warning">${ICON_WARN} ASR caption fallback used</span>` : ""}
    ${data.out_lrc ? `<span class="stat-badge file-path" title="${escapeHtml(data.out_lrc)}">${ICON_FILE} ${escapeHtml(basename(data.out_lrc))}</span>` : ""}
  `;
}

function renderCuesList() {
  const container = document.getElementById("studioCuesList");
  if (!container) return;
  container.innerHTML = "";

  const filteredCues = cuesForSelectedLayer();

  if (filteredCues.length === 0) {
    container.innerHTML = '<div class="empty-state">No lyric cues found for this layer.</div>';
    return;
  }

  filteredCues.forEach((cue) => {
    const actualIdx = currentCues.indexOf(cue);
    const row = document.createElement("div");
    row.className = "cue-row";
    row.dataset.idx = actualIdx;

    const timeTag = formatTimestamp(cue.start_ms);
    const layerBadge = (cue.layer_id !== undefined && cue.layer_id !== null && allLayers.length > 1)
      ? `<span class="cue-layer-tag">L${cue.layer_id}:${escapeHtml(cue.lang || 'und')}</span>`
      : '';

    row.innerHTML = `
      <div class="cue-time" title="Click to seek player" data-time="${cue.start_ms}">
        ${layerBadge}<span class="cue-tag">${timeTag}</span>
      </div>
      <div class="cue-input-box">
        <input type="text" class="cue-text-input" value="${escapeHtml(cue.text)}" data-idx="${actualIdx}">
      </div>
      <div class="cue-meta">
        <span class="chip-conf ${cue.confidence >= 0.9 ? 'high' : 'med'}">${Math.round((cue.confidence || 0) * 100)}%</span>
        ${cue.review_required ? '<span class="chip-rev">REV</span>' : ''}
        <button type="button" class="mini-btn danger cue-del-btn" title="Remove line" aria-label="Remove line" data-idx="${actualIdx}">${ICON_CLOSE}</button>
      </div>
    `;

    row.querySelector(".cue-time").addEventListener("click", () => seekTo(cue.start_ms));
    row.querySelector(".cue-text-input").addEventListener("input", (e) => {
      currentCues[actualIdx].text = e.target.value;
      currentCues[actualIdx].words = [];
      renderKaraokeView();
      syncCuesToRawLrc();
    });
    row.querySelector(".cue-del-btn").addEventListener("click", () => {
      currentCues.splice(actualIdx, 1);
      renderCuesList();
      renderKaraokeView();
      syncCuesToRawLrc();
    });

    container.appendChild(row);
  });
}


function karaokeDisplayEnd(cue, next) {
  const nextStart = next?.start_ms ?? Infinity;
  const end = Math.min(nextStart, cue.end_ms ?? nextStart);
  if (!next || end >= nextStart || cue.timing_source === "manual") return end;

  // OCR records the last positive sample. Consecutive samples leave no
  // evidence of an instrumental break, even after vocal onset adjustment.
  const lastSample = cue.timing?.ocr_end_ms;
  const firstSample = next.timing?.ocr_ms;
  if (!Number.isFinite(lastSample) || !Number.isFinite(firstSample)) return end;
  // Older Studio exports used the default 1 FPS without recording the interval.
  const interval = cue.timing.sample_interval_ms ?? 1000;
  const sampleGap = firstSample - lastSample;
  if (sampleGap >= 0 && sampleGap <= interval && nextStart - end <= 2 * interval) {
    return nextStart;
  }
  return end;
}

export function renderKaraokeView() {
  const karaokeBox = document.getElementById("studioKaraokeStage");
  if (!karaokeBox) return;

  const activeCues = cuesForSelectedLayer();
  const offsetMs = parseInt(
    (document.getElementById("lrcOffsetMs") && document.getElementById("lrcOffsetMs").value) ||
    currentMetadata.offset_ms || 0,
    10
  ) || 0;
  const effectiveTimeMs = playbackTimeMs - offsetMs;

  let localIdx = -1;
  for (let i = 0; i < activeCues.length; i++) {
    const c = activeCues[i];
    if (effectiveTimeMs < c.start_ms) break;
    if (effectiveTimeMs < karaokeDisplayEnd(c, activeCues[i + 1])) {
      localIdx = i;
      break;
    }
  }

  // Find upcoming cue when in an instrumental gap
  let nextLocalIdx = -1;
  if (localIdx < 0) {
    nextLocalIdx = activeCues.findIndex(c => c.start_ms > effectiveTimeMs);
  }

  const activeCueObj = localIdx >= 0 ? activeCues[localIdx] : null;
  const prevText = localIdx > 0
    ? activeCues[localIdx - 1].text
    : (nextLocalIdx > 0 ? activeCues[nextLocalIdx - 1].text : "");
  const currText = activeCueObj
    ? activeCueObj.text
    : (activeCues.length > 0 ? "Instrumental" : "Press Play to Synchronize");
  const nextText = localIdx >= 0
    ? (localIdx < activeCues.length - 1 ? activeCues[localIdx + 1].text : "")
    : (nextLocalIdx >= 0 ? activeCues[nextLocalIdx].text : "");

  let activeLineHtml = escapeHtml(currText);
  if (activeCueObj && Array.isArray(activeCueObj.words) && activeCueObj.words.length > 0) {
    const wordSpans = activeCueObj.words
      .map((w) => {
        if (!w || typeof w !== "object") return "";
        const wordText = String(w.word ?? w.text ?? "").trim();
        if (!wordText) return "";
        const wordStart = typeof w.start_ms === "number" ? w.start_ms : activeCueObj.start_ms;
        const sungClass = effectiveTimeMs >= wordStart ? " sung" : "";
        return `<span class="karaoke-word${sungClass}">${escapeHtml(wordText)}</span>`;
      })
      .filter(Boolean);
    if (wordSpans.length > 0) {
      const cueLang = String(activeCueObj.lang || "").toLowerCase();
      const isUnspacedCjk =
        cueLang === "ja" ||
        cueLang === "zh" ||
        cueLang === "ko" ||
        (/[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]/.test(currText) && !/\s/.test(currText.trim()));
      activeLineHtml = wordSpans.join(isUnspacedCjk ? "" : " ");
    }
  }

  karaokeBox.innerHTML = `
    <div class="karaoke-line prev">${escapeHtml(prevText)}</div>
    <div class="karaoke-line active">${activeLineHtml}</div>
    <div class="karaoke-line next">${escapeHtml(nextText)}</div>
  `;

  const activeActualIdx = activeCueObj ? currentCues.indexOf(activeCueObj) : -1;

  let activeRowEl = null;
  document.querySelectorAll(".cue-row").forEach((row) => {
    const rowActualIdx = parseInt(row.dataset.idx, 10);
    const isCurrent = activeActualIdx >= 0 && rowActualIdx === activeActualIdx;
    row.classList.toggle("playing", isCurrent);
    if (isCurrent) activeRowEl = row;
  });

  if (activeActualIdx !== lastHighlightedIdx) {
    lastHighlightedIdx = activeActualIdx;
    if (activeRowEl && typeof activeRowEl.scrollIntoView === "function") {
      activeRowEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }
}

function syncCuesToRawLrc() {
  const textarea = document.getElementById("studioRawLrcText");
  if (!textarea) return;

  const targetCues = cuesForSelectedLayer();

  const lines = [
    `[ti:${currentMetadata.title || ""}]`,
    `[ar:${currentMetadata.artist || ""}]`,
    `[by:${currentMetadata.by || "Lyra OCR"}]`,
    `[offset:${currentMetadata.offset_ms || 0}]`,
  ];

  targetCues.forEach(c => {
    const ts = formatTimestamp(c.start_ms);
    lines.push(`${ts}${c.text}`);
  });

  currentLrcText = lines.join("\n") + "\n";
  textarea.value = currentLrcText;
  rawDirty = false;
}


function handleAddCue() {
  const newCue = {
    start_ms: playbackTimeMs,
    end_ms: playbackTimeMs + 2500,
    text: "New Lyric Line",
    confidence: 1.0,
    review_required: false,
    source_track_ids: [],
    source_segment_ids: [],
  };

  currentCues.push(newCue);
  currentCues.sort((a, b) => a.start_ms - b.start_ms);
  renderCuesList();
  renderKaraokeView();
  syncCuesToRawLrc();
}

export async function handleSaveLrcChanges() {
  if (!currentOutLrc) {
    showStatus("No active output file to save to.", "error");
    return;
  }

  const rawTextarea = document.getElementById("studioRawLrcText");
  const updatedLrcText = rawTextarea ? rawTextarea.value : currentLrcText;

  // Only send the raw text for a concrete layer: when "All Layers" is merged
  // the per-language files are regenerated from the cue list instead.
  const activeLayer = currentLayer();
  const payload = {
    out_lrc: currentOutLrc,
    lrc_text: rawDirty && (activeLayer || allLayers.length === 0) ? updatedLrcText : undefined,
    layer_id: activeLayer ? activeLayer.layer_id : null,
    cues: currentCues,
    metadata: currentMetadata,
    video_path: currentVideoPath,
  };

  try {
    const res = await fetch("/api/lrc/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: jsonStringify(payload),
    });
    if (!res.ok) throw new Error("Failed to save changes to disk");
    showStatus("LRC and cues successfully saved to disk!", "success");
  } catch (err) {
    showStatus(`Save error: ${err.message}`, "error");
  }
}

function activeLrcText() {
  const rawTextarea = document.getElementById("studioRawLrcText");
  if (rawDirty && rawTextarea) return rawTextarea.value;
  syncCuesToRawLrc();
  return currentLrcText;
}

function copyLrcToClipboard() {
  const text = activeLrcText();
  navigator.clipboard.writeText(text).then(() => {
    showStatus("LRC contents copied to clipboard!", "success");
  }).catch(() => {
    showStatus("Failed to copy to clipboard", "error");
  });
}

function downloadLrcFile() {
  const text = activeLrcText();
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);

  let filename = "lyrics.lrc";
  if (selectedLayerId !== "all") {
    const matched = allLayers.find(l => String(l.layer_id) === String(selectedLayerId));
    if (matched && matched.path) {
      filename = basename(matched.path);
    } else if (currentOutLrc) {
      filename = basename(currentOutLrc);
    }
  } else if (currentOutLrc) {
    filename = basename(currentOutLrc);
  }

  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}


function togglePlayback() {
  const btn = document.getElementById("studioPlayBtn");
  if (studioVideo && studioVideo.src) {
    if (studioVideo.paused) {
      studioVideo.play().catch(() => {});
    } else {
      studioVideo.pause();
    }
    return;
  }
  if (isPlaying) {
    clearInterval(playTimer);
    isPlaying = false;
    if (btn) btn.innerHTML = `${ICON_PLAY}<span>Play</span>`;
  } else {
    isPlaying = true;
    if (btn) btn.innerHTML = `${ICON_PAUSE}<span>Pause</span>`;
    const startReal = performance.now();
    const startPlayback = playbackTimeMs;
    playTimer = setInterval(() => {
      const elapsed = performance.now() - startReal;
      playbackTimeMs = Math.min(maxDurationMs, Math.round(startPlayback + elapsed));
      updatePlaybackUI();
      if (playbackTimeMs >= maxDurationMs) {
        togglePlayback();
      }
    }, 50);
  }
}

function seekTo(ms) {
  playbackTimeMs = Math.max(0, Math.min(maxDurationMs, ms));
  if (studioVideo && studioVideo.src) {
    try {
      studioVideo.currentTime = playbackTimeMs / 1000;
    } catch (_) { /* metadata not ready yet */ }
  }
  updatePlaybackUI();
}

function updatePlaybackUI() {
  const scrubber = document.getElementById("studioScrubber");
  if (scrubber) scrubber.value = playbackTimeMs;
  const timeLabel = document.getElementById("studioCurrentTime");
  if (timeLabel) timeLabel.textContent = formatTimestamp(playbackTimeMs).replace(/[\[\]]/g, "");
  renderKaraokeView();
}

function formatTimestamp(ms) {
  const totalSecs = Math.max(0, ms) / 1000.0;
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  const mm = String(mins).padStart(2, "0");
  const ss = secs.toFixed(2).padStart(5, "0");
  return `[${mm}:${ss}]`;
}

function showStatus(msg, type = "info") {
  const banner = document.getElementById("lrcStatusBanner");
  if (!banner) return;
  banner.textContent = msg;
  banner.className = `status-banner ${type}`;
  banner.style.display = "block";
  if (type === "success") {
    setTimeout(() => { banner.style.display = "none"; }, 5000);
  }
}

function jsonStringify(obj) {
  return JSON.stringify(obj);
}

function escapeHtml(str) {
  return (str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function basename(pathStr) {
  if (!pathStr) return "";
  return pathStr.split(/[\\/]/).pop();
}
