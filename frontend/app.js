const API_BASE = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

let currentVideoId = null;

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

function buildItem({ title, subtitle, imgUrl, pills = [], onClick }) {
  const wrap = document.createElement("div");
  wrap.className = "item";

  const img = document.createElement("img");
  img.className = "thumb";
  img.src = imgUrl || "";
  img.alt = "frame";
  img.loading = "lazy";
  wrap.appendChild(img);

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

    const data = await uploadWithProgress(`${API_BASE}/upload-video`, fd, {
      onProgress: (pct) => {
        prog.value = pct;
        setStatus(statusEl, `Uploading... ${pct.toFixed(0)}%`);
      },
    });

    // Upload finished: video is available to play immediately.
    prog.value = 100;
    setCurrentVideo(data.video_id, data.video_url);
    setStatus(statusEl, `Uploaded. video_id=${data.video_id}. Processing frames...`);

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

    // Refresh panels for this video
    await Promise.allSettled([refreshAnalytics(), refreshAlerts(), loadResults()]);
  } finally {
    prog.style.display = "none";
    btn.disabled = false;
  }
}

async function refreshAnalytics() {
  const data = await api(`/analytics${currentVideoId ? `?video_id=${currentVideoId}` : ""}`);
  $("kpiPerson").textContent = data.frames_with_person;
  $("kpiCar").textContent = data.frames_with_car;
  $("kpiBicycle").textContent = data.frames_with_bicycle;
  $("kpiAlerts").textContent = data.alert_count;
}

async function refreshAlerts() {
  const statusEl = $("alertsStatus");
  const listEl = $("alertsList");
  listEl.innerHTML = "";
  setStatus(statusEl, "Loading alerts...");

  const qs = currentVideoId ? `?video_id=${currentVideoId}` : "";
  const alerts = await api(`/alerts${qs}`);
  setStatus(statusEl, alerts.length ? `${alerts.length} alerts` : "No alerts");

  for (const a of alerts) {
    listEl.appendChild(
      buildItem({
        title: `${fmtTs(a.ts_sec)} • ${a.reason}`,
        subtitle: `video_id=${a.video_id} • created_at=${a.created_at}`,
        imgUrl: `${API_BASE}${a.frame_url}`,
        pills: ["alert"],
        onClick: () => {
          if (currentVideoId !== a.video_id) setCurrentVideo(a.video_id, `/static/videos/${a.video_id}.mp4`);
          $("videoPlayer").currentTime = Number(a.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
        },
      })
    );
  }
}

async function runSearch() {
  const statusEl = $("searchStatus");
  const outEl = $("searchResults");
  outEl.innerHTML = "";

  const q = $("searchQuery").value;
  setStatus(statusEl, "Searching...");

  const qs = new URLSearchParams({ query: q });
  if (currentVideoId) qs.set("video_id", currentVideoId);

  const data = await api(`/search?${qs.toString()}`);
  setStatus(statusEl, data.matches.length ? `${data.matches.length} matches` : "No matches");

  for (const m of data.matches) {
    const counts = { person: 0, car: 0, bicycle: 0 };
    for (const o of m.objects || []) counts[o.label] = (counts[o.label] || 0) + 1;

    outEl.appendChild(
      buildItem({
        title: `${fmtTs(m.ts_sec)} • match=${q}`,
        subtitle: `video_id=${m.video_id}`,
        imgUrl: `${API_BASE}${m.frame_url}`,
        pills: [
          `person=${counts.person || 0}`,
          `car=${counts.car || 0}`,
          `bicycle=${counts.bicycle || 0}`,
        ],
        onClick: () => {
          if (currentVideoId !== m.video_id) setCurrentVideo(m.video_id, `/static/videos/${m.video_id}.mp4`);
          $("videoPlayer").currentTime = Number(m.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
        },
      })
    );
  }
}

async function loadResults() {
  const statusEl = $("resultsStatus");
  const listEl = $("framesList");
  listEl.innerHTML = "";

  if (!currentVideoId) {
    setStatus(statusEl, "Upload a video first.");
    return;
  }

  setStatus(statusEl, "Loading frames list...");
  const frames = await api(`/results/${currentVideoId}`);
  setStatus(statusEl, `${frames.length} frames (1 fps)`);

  for (const fr of frames) {
    const counts = { person: 0, car: 0, bicycle: 0 };
    for (const o of fr.objects || []) counts[o.label] = (counts[o.label] || 0) + 1;

    listEl.appendChild(
      buildItem({
        title: fmtTs(fr.ts_sec),
        subtitle: "Click to jump video time",
        imgUrl: `${API_BASE}${fr.frame_url}`,
        pills: [
          `person=${counts.person || 0}`,
          `car=${counts.car || 0}`,
          `bicycle=${counts.bicycle || 0}`,
        ],
        onClick: () => {
          $("videoPlayer").currentTime = Number(fr.ts_sec || 0);
          $("videoPlayer").play().catch(() => {});
        },
      })
    );
  }
}

function wire() {
  $("apiBaseLabel").textContent = API_BASE;
  $("uploadBtn").addEventListener("click", () => uploadAndProcess().catch((e) => setStatus($("uploadStatus"), e.message)));
  $("refreshAnalyticsBtn").addEventListener("click", () => refreshAnalytics().catch((e) => setStatus($("uploadStatus"), e.message)));
  $("refreshAlertsBtn").addEventListener("click", () => refreshAlerts().catch((e) => setStatus($("alertsStatus"), e.message)));
  $("searchBtn").addEventListener("click", () => runSearch().catch((e) => setStatus($("searchStatus"), e.message)));
  $("loadResultsBtn").addEventListener("click", () => loadResults().catch((e) => setStatus($("resultsStatus"), e.message)));
}

wire();

