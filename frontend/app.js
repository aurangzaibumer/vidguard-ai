const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

let currentVideoId = null;
let charts = { objects: null, timeline: null };

function setStatus(el, msg) {
  el.textContent = msg || "";
}

function fmtTs(sec) {
  if (sec == null) return "-";
  const s = Number(sec);
  const mm = Math.floor(s / 60);
  const ss = Math.floor(s % 60);
  return `${mm}:${String(ss).padStart(2, "0")} (${s.toFixed(1)}s)`;
}

function buildItem({ title, subtitle, imgUrl, pills = [], onClick, mediaTag }) {
  const wrap = document.createElement("div");
  wrap.className = "item";

  if (mediaTag) {
    wrap.appendChild(mediaTag);
  } else {
    const img = document.createElement("img");
    img.className = "thumb";
    img.src = imgUrl || "";
    img.alt = "thumb";
    img.loading = "lazy";
    wrap.appendChild(img);
  }

  const right = document.createElement("div");

  const t = document.createElement("div");
  t.className = "item__title";
  t.textContent = title;
  right.appendChild(t);

  const s = document.createElement("div");
  s.className = "muted";
  s.textContent = subtitle || "";
  right.appendChild(s);

  if (pills.length) {
    const pWrap = document.createElement("div");
    pWrap.style.marginTop = "6px";
    for (const p of pills) {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = p;
      pWrap.appendChild(pill);
    }
    right.appendChild(pWrap);
  }

  wrap.appendChild(right);

  if (onClick) {
    wrap.style.cursor = "pointer";
    wrap.addEventListener("click", onClick);
  }

  return wrap;
}

async function api(path, opts = {}) {
  const res = await fetch(`${API_BASE}${path}`, opts);
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${txt ? `: ${txt}` : ""}`);
  }
  return res.json();
}

function uploadWithProgress(url, formData, { onProgress } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);

    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const pct = Math.max(0, Math.min(100, (e.loaded / e.total) * 100));
      onProgress?.(pct);
    };

    xhr.onerror = () => reject(new Error("Network error during upload"));
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(`${xhr.status} ${xhr.statusText}${xhr.responseText ? `: ${xhr.responseText}` : ""}`));
        return;
      }
      try {
        resolve(JSON.parse(xhr.responseText));
      } catch {
        reject(new Error("Invalid JSON response from server"));
      }
    };

    xhr.send(formData);
  });
}

async function pollProcessing(videoId, { onUpdate } = {}) {
  while (true) {
    const s = await api(`/status?video_id=${encodeURIComponent(videoId)}`);
    onUpdate?.(s);
    if (s.status === "processed") return s;
    if (s.status === "failed") throw new Error(s.error || "Processing failed");
    await new Promise((r) => setTimeout(r, 1000));
  }
}

function setCurrentVideo(videoId, videoUrl) {
  currentVideoId = videoId;
  $("videoIdLabel").textContent = videoId || "-";
  const sb = $("sidebarVideoId");
  if (sb) sb.textContent = videoId || "-";
  if (videoUrl) {
    $("videoPlayer").src = `${API_BASE}${videoUrl}`;
  }
}

async function uploadAndProcess() {
  const statusEl = $("uploadStatus");
  const btn = $("uploadBtn");
  const prog = $("uploadProgress");
  const file = $("fileInput").files?.[0];
  if (!file) {
    setStatus(statusEl, "Please choose an MP4 first.");
    return;
  }

  btn.disabled = true;
  try {
    prog.style.display = "block";
    prog.value = 0;
    setStatus(statusEl, "Uploading...");
    const fd = new FormData();
    fd.append("file", file);
    const cam = ($("cameraIdInput")?.value || "").trim();
    if (cam) fd.append("camera_id", cam);

    const data = await uploadWithProgress(`${API_BASE}/upload-video`, fd, {
      onProgress: (pct) => {
        prog.value = pct;
        setStatus(statusEl, `Uploading... ${pct.toFixed(0)}%`);
      },
    });

    prog.value = 100;
    setCurrentVideo(data.video_id, data.video_url);
    setStatus(statusEl, `Uploaded. video_id=${data.video_id}. Processing...`);

    const finalStatus = await pollProcessing(data.video_id, {
      onUpdate: (s) => {
        const tot = s.total_frames;
        const done = s.processed_frames ?? 0;
        if (tot) {
          const pct = Math.max(0, Math.min(100, (done / tot) * 100));
          setStatus(statusEl, `Processing... ${done}/${tot} frames (${pct.toFixed(0)}%)`);
        } else {
          setStatus(statusEl, `Processing... frames=${done}`);
        }
      },
    });
    setStatus(statusEl, `Done. video_id=${finalStatus.video_id} status=${finalStatus.status}`);

    await Promise.allSettled([refreshAnalyticsDetail(), refreshAlerts(), refreshEvents(), loadResults()]);
  } finally {
    prog.style.display = "none";
    btn.disabled = false;
  }
}

async function refreshAnalyticsDetail() {
  const qs = currentVideoId ? `?video_id=${encodeURIComponent(currentVideoId)}` : "";
  const data = await api(`/analytics/detail${qs}`);
  const s = data.summary;
  $("kpiPerson").textContent = s.frames_with_person;
  $("kpiCar").textContent = s.frames_with_car;
  $("kpiBicycle").textContent = s.frames_with_bicycle;
  $("kpiAlerts").textContent = s.alert_count;
  if ($("kpiEvents")) $("kpiEvents").textContent = s.event_count ?? 0;
  if ($("kpiViolence")) $("kpiViolence").textContent = s.violence_event_count ?? 0;

  renderCharts(data.object_frequency || {}, data.timeline || []);
}

function renderCharts(objFreq, timeline) {
  const labelsObj = Object.keys(objFreq);
  const dataObj = Object.values(objFreq);

  const ctxO = $("chartObjects")?.getContext?.("2d");
  if (ctxO && window.Chart) {
    if (charts.objects) charts.objects.destroy();
    charts.objects = new Chart(ctxO, {
      type: "bar",
      data: {
        labels: labelsObj.length ? labelsObj : ["person", "car", "bicycle"],
        datasets: [{ label: "Frames with label", data: labelsObj.length ? dataObj : [0, 0, 0] }],
      },
      options: { responsive: true, plugins: { legend: { display: false } } },
    });
  }

  const ctxT = $("chartTimeline")?.getContext?.("2d");
  if (ctxT && window.Chart) {
    if (charts.timeline) charts.timeline.destroy();
    const tl = timeline || [];
    charts.timeline = new Chart(ctxT, {
      type: "line",
      data: {
        labels: tl.map((b) => `${Math.round(b.bucket_start_sec)}s`),
        datasets: [{ label: "Events / bucket", data: tl.map((b) => b.count), tension: 0.25 }],
      },
      options: { responsive: true, plugins: { legend: { display: false } } },
    });
  }
}

async function refreshAlerts() {
  const statusEl = $("alertsStatus");
  const listEl = $("alertsList");
  if (!listEl) return;
  listEl.innerHTML = "";
  setStatus(statusEl, "Loading alerts...");

  const qs = currentVideoId ? `?video_id=${encodeURIComponent(currentVideoId)}` : "";
  const alerts = await api(`/alerts${qs}`);
  setStatus(statusEl, alerts.length ? `${alerts.length} alerts` : "No alerts");

  for (const a of alerts) {
    const sev = a.reason?.includes("event:") ? "pipeline" : "rule";
    listEl.appendChild(
      buildItem({
        title: `${fmtTs(a.ts_sec)} • ${a.reason}`,
        subtitle: `video_id=${a.video_id}`,
        imgUrl: `${API_BASE}${a.frame_url}`,
        pills: [sev],
        onClick: () => {
          if (currentVideoId !== a.video_id) setCurrentVideo(a.video_id, `/static/videos/${a.video_id}.mp4`);
          $("videoPlayer").currentTime = Number(a.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
          navigateTo("upload");
        },
      })
    );
  }
}

async function refreshEvents() {
  const statusEl = $("eventsStatus");
  const listEl = $("eventsList");
  if (!listEl) return;
  listEl.innerHTML = "";
  setStatus(statusEl, "Loading events...");

  const qs = currentVideoId ? `?video_id=${encodeURIComponent(currentVideoId)}` : "";
  const events = await api(`/events${qs}`);
  setStatus(statusEl, events.length ? `${events.length} events` : "No events yet");

  for (const e of events) {
    const clipUrl = e.evidence_clip && e.evidence_clip.startsWith("/") ? `${API_BASE}${e.evidence_clip}` : null;
    let mediaTag = null;
    if (clipUrl && clipUrl.endsWith(".mp4")) {
      const v = document.createElement("video");
      v.className = "thumb thumb--video";
      v.controls = true;
      v.src = clipUrl;
      mediaTag = v;
    }

    listEl.appendChild(
      buildItem({
        title: `${fmtTs(e.timestamp)} • ${e.action}`,
        subtitle: `camera=${e.camera_id} track=${e.track_id} conf=${e.confidence?.toFixed?.(2) ?? e.confidence}`,
        pills: [String(e.alert_level || ""), String(e.object || ""), `event #${e.event_id}`],
        mediaTag,
        imgUrl: clipUrl && !clipUrl.endsWith(".mp4") ? clipUrl : undefined,
        onClick: clipUrl
          ? undefined
          : () => {
              if (currentVideoId !== e.video_id) setCurrentVideo(e.video_id, `/static/videos/${e.video_id}.mp4`);
              $("videoPlayer").currentTime = Number(e.timestamp || 0);
              $("videoPlayer").play().catch(() => {});
              navigateTo("upload");
            },
      })
    );
  }
}

async function runSmartSearch() {
  const statusEl = $("searchStatus");
  const outEl = $("searchResults");
  if (!outEl) return;
  outEl.innerHTML = "";

  const q = ($("searchTextInput")?.value || "").trim();
  if (!q) {
    setStatus(statusEl, "Enter a query.");
    return;
  }
  setStatus(statusEl, "Searching...");

  const qs = new URLSearchParams({ query: q });
  if (currentVideoId) qs.set("video_id", currentVideoId);

  const data = await api(`/search?${qs.toString()}`);
  setStatus(statusEl, `${data.matches?.length ?? 0} matches (${data.mode || ""})`);

  for (const m of data.matches || []) {
    const url = m.frame_url ? `${API_BASE}${m.frame_url}` : "";
    const clip =
      m.evidence_clip && String(m.evidence_clip).startsWith("/") ? `${API_BASE}${m.evidence_clip}` : m.evidence_clip;

    let mediaTag = null;
    if (clip && String(clip).includes(".mp4")) {
      const v = document.createElement("video");
      v.className = "thumb thumb--video";
      v.controls = true;
      v.src = clip.startsWith("http") ? clip : `${API_BASE}${clip}`;
      mediaTag = v;
    }

    outEl.appendChild(
      buildItem({
        title: `${fmtTs(m.ts_sec)} • ${m.match_type || "match"}`,
        subtitle: `video_id=${m.video_id}${m.action ? ` • ${m.action}` : ""}`,
        imgUrl: mediaTag ? undefined : url,
        pills: [m.severity || "", m.match_type || ""].filter(Boolean),
        mediaTag,
        onClick: () => {
          if (currentVideoId !== m.video_id) setCurrentVideo(m.video_id, `/static/videos/${m.video_id}.mp4`);
          $("videoPlayer").currentTime = Number(m.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
          navigateTo("upload");
        },
      })
    );
  }
}

async function loadResults() {
  const statusEl = $("resultsStatus");
  const listEl = $("framesList");
  if (!listEl) return;
  listEl.innerHTML = "";

  if (!currentVideoId) {
    setStatus(statusEl, "Upload a video first.");
    return;
  }

  setStatus(statusEl, "Loading frames list...");
  const frames = await api(`/results/${currentVideoId}`);
  setStatus(statusEl, `${frames.length} stored frames`);

  for (const fr of frames) {
    const counts = { person: 0, car: 0, bicycle: 0 };
    for (const o of fr.objects || []) counts[o.label] = (counts[o.label] || 0) + 1;

    listEl.appendChild(
      buildItem({
        title: fmtTs(fr.ts_sec),
        subtitle: "Click to jump video time",
        imgUrl: `${API_BASE}${fr.frame_url}`,
        pills: [`person=${counts.person || 0}`, `car=${counts.car || 0}`, `bicycle=${counts.bicycle || 0}`],
        onClick: () => {
          $("videoPlayer").currentTime = Number(fr.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
        },
      })
    );
  }
}

async function startLive() {
  const el = $("liveStatus");
  const url = ($("rtspUrlInput")?.value || "").trim();
  if (!url.toLowerCase().startsWith("rtsp://")) {
    setStatus(el, "Enter an rtsp:// URL.");
    return;
  }
  setStatus(el, "Starting live worker...");
  const cam = ($("cameraIdInput")?.value || "").trim() || "live_cam";
  const res = await api("/live/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rtsp_url: url, camera_id: cam }),
  });
  setCurrentVideo(res.session_id, null);
  setStatus(el, `${res.message} session_id=${res.session_id}`);
}

const panelCopy = {
  upload: { title: "Upload video", subtitle: "MP4 upload and background processing" },
  live: { title: "Live feed", subtitle: "RTSP ingest via OpenCV (CPU-friendly defaults)" },
  events: { title: "Events", subtitle: "Unified pipeline outputs (track + action + severity)" },
  analytics: { title: "Analytics", subtitle: "Counts, objects, and timeline" },
  alerts: { title: "Alerts & search", subtitle: "Keyword / NLP-assisted queries + alert feed" },
};

function navigateTo(route) {
  for (const b of document.querySelectorAll(".nav-btn")) {
    b.classList.toggle("nav-btn--active", b.dataset.route === route);
  }
  for (const p of document.querySelectorAll(".panel")) {
    p.classList.add("hidden");
  }
  const panel = $(`panel-${route}`);
  if (panel) panel.classList.remove("hidden");

  const meta = panelCopy[route];
  if (meta) {
    $("panelTitle").textContent = meta.title;
    $("panelSubtitle").textContent = meta.subtitle;
  }

  window.location.hash = route;
}

function onHashChange() {
  const h = (window.location.hash || "#/upload").replace("#/", "").replace("#", "");
  const route = ["upload", "live", "events", "analytics", "alerts"].includes(h) ? h : "upload";
  navigateTo(route);
}

function wire() {
  $("apiBaseLabel").textContent = API_BASE;
  const land = $("apiBaseLanding");
  if (land) land.textContent = API_BASE;

  $("startDashboardBtn")?.addEventListener("click", () => {
    $("landing").classList.add("hidden");
    $("dashboard").classList.remove("hidden");
    window.location.hash = "/upload";
    onHashChange();
  });

  for (const b of document.querySelectorAll(".nav-btn")) {
    b.addEventListener("click", () => navigateTo(b.dataset.route));
  }

  window.addEventListener("hashchange", onHashChange);

  $("uploadBtn")?.addEventListener("click", () => uploadAndProcess().catch((e) => setStatus($("uploadStatus"), e.message)));
  $("refreshAnalyticsBtn")?.addEventListener("click", () =>
    refreshAnalyticsDetail().catch((e) => setStatus($("uploadStatus"), e.message))
  );
  $("refreshAlertsBtn")?.addEventListener("click", () => refreshAlerts().catch((e) => setStatus($("alertsStatus"), e.message)));
  $("refreshEventsBtn")?.addEventListener("click", () => refreshEvents().catch((e) => setStatus($("eventsStatus"), e.message)));
  $("smartSearchBtn")?.addEventListener("click", () => runSmartSearch().catch((e) => setStatus($("searchStatus"), e.message)));
  $("loadResultsBtn")?.addEventListener("click", () => loadResults().catch((e) => setStatus($("resultsStatus"), e.message)));
  $("startLiveBtn")?.addEventListener("click", () => startLive().catch((e) => setStatus($("liveStatus"), e.message)));
}

wire();
