"use strict";

const find = id => document.getElementById(id);
const names = { A: ["Original reward", "Selected task reward · shield off"],
                B: ["Hardened reward", "Contact penalty · shield off"],
                C: ["Hardened + shield", "Same trained policy as B · shield on"] };
const token = document.querySelector('meta[name="carine-token"]').content;
let posting = false;
let refreshing = false;
let fileKey = "";

for (const [arm, [title, description]] of Object.entries(names)) {
  const article = document.createElement("article");
  article.innerHTML = '<div class="card-title"><b class="tag"></b><div><h2></h2><p></p></div></div>' +
    '<div class="viewport"><span>Waiting for simulation</span><img hidden></div>' +
    '<div class="caption-bar"><span class="caption">Ready</span><a class="frame-dl" hidden>Save frame</a></div>';
  article.querySelector(".tag").textContent = arm;
  article.querySelector("h2").textContent = title;
  article.querySelector("p").textContent = description;
  article.querySelector("img").alt = "MuJoCo Panda camera for condition " + arm;
  article.id = "card-" + arm;
  find("cameras").append(article);
}

function setLayout(mode) {
  const twoCol = mode !== "three";
  find("cameras").classList.toggle("two-col", twoCol);
  for (const button of document.querySelectorAll("[data-layout]")) {
    button.setAttribute("aria-pressed", String((button.dataset.layout === "two") === twoCol));
  }
  try { localStorage.setItem("carine-layout", twoCol ? "two" : "three"); } catch {}
}
for (const b of document.querySelectorAll("[data-layout]")) b.onclick = () => setLayout(b.dataset.layout);
try { setLayout(localStorage.getItem("carine-layout") || "two"); } catch { setLayout("two"); }

let previewCleanup = null;

function closePreview() {
  if (previewCleanup) { previewCleanup(); previewCleanup = null; }
  find("preview-body").replaceChildren();
  find("preview-modal").hidden = true;
}
find("preview-close").onclick = closePreview;
find("preview-modal").onclick = e => { if (e.target === find("preview-modal")) closePreview(); };
document.addEventListener("keydown", e => { if (e.key === "Escape" && !find("preview-modal").hidden) closePreview(); });

function parseAviFrames(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  let movi = -1;
  for (let i = 0; i < bytes.length - 4; i++) {
    if (bytes[i] === 0x6d && bytes[i + 1] === 0x6f && bytes[i + 2] === 0x76 && bytes[i + 3] === 0x69) {
      movi = i + 4;
      break;
    }
  }
  if (movi < 0) return [];
  const frames = [];
  let pos = movi;
  while (pos + 8 <= bytes.length) {
    const c0 = bytes[pos], c1 = bytes[pos + 1], c2 = bytes[pos + 2], c3 = bytes[pos + 3];
    if (c0 === 0x69 && c1 === 0x64 && c2 === 0x78 && c3 === 0x31) break; // idx1
    const size = view.getUint32(pos + 4, true);
    const dataStart = pos + 8;
    const dataEnd = dataStart + size;
    if (dataEnd > bytes.length) break;
    if (c0 === 0x30 && c1 === 0x30 && c2 === 0x64 && (c3 === 0x63 || c3 === 0x62) &&
        size > 2 && bytes[dataStart] === 0xff && bytes[dataStart + 1] === 0xd8) {
      frames.push([dataStart, dataEnd]);
    }
    pos = dataEnd + (size & 1);
  }
  return frames;
}

function parseCsvRows(text) {
  const rows = [];
  let row = [], cell = "", inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') inQuotes = false;
      else cell += ch;
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell); cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell);
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = []; cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

async function openPreview(name, label) {
  closePreview();
  const url = "/file/" + encodeURIComponent(name);
  find("preview-title").textContent = label;
  find("preview-sub").textContent = name;
  const dl = find("preview-download");
  dl.href = url;
  dl.download = name;
  const body = find("preview-body");
  body.textContent = "Loading preview…";
  find("preview-modal").hidden = false;
  try {
    const response = await fetch(url, {cache: "no-store"});
    if (!response.ok) throw new Error("Could not load file (" + response.status + ").");
    if (/\.avi$/i.test(name)) {
      const buffer = await response.arrayBuffer();
      const frames = parseAviFrames(buffer);
      if (!frames.length) throw new Error("No playable MJPEG frames found. Use Download to open in VLC.");
      const bytes = new Uint8Array(buffer);
      let index = 0, playing = true, fps = 5, currentUrl = null, timer = null;
      const wrap = document.createElement("div");
      wrap.className = "avi-player";
      const stage = document.createElement("div");
      stage.className = "avi-stage";
      const img = document.createElement("img");
      img.alt = label;
      stage.append(img);
      const controls = document.createElement("div");
      controls.className = "avi-controls";
      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.textContent = "Pause";
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = "0";
      slider.max = String(frames.length - 1);
      slider.value = "0";
      const speedBtn = document.createElement("button");
      speedBtn.type = "button";
      speedBtn.textContent = "1×";
      const meta = document.createElement("span");
      meta.className = "avi-meta";
      controls.append(playBtn, slider, speedBtn, meta);
      wrap.append(stage, controls);
      body.replaceChildren(wrap);

      const show = i => {
        index = ((i % frames.length) + frames.length) % frames.length;
        const [start, end] = frames[index];
        const nextUrl = URL.createObjectURL(new Blob([bytes.subarray(start, end)], {type: "image/jpeg"}));
        img.src = nextUrl;
        if (currentUrl) URL.revokeObjectURL(currentUrl);
        currentUrl = nextUrl;
        slider.value = String(index);
        meta.textContent = "Frame " + (index + 1) + " / " + frames.length + " · " + (index / 5).toFixed(1) + " s";
      };
      const startTimer = () => {
        clearInterval(timer);
        if (playing) timer = setInterval(() => show(index + 1), Math.round(1000 / fps));
      };
      playBtn.onclick = () => {
        playing = !playing;
        playBtn.textContent = playing ? "Pause" : "Play";
        startTimer();
      };
      slider.oninput = () => show(Number(slider.value));
      speedBtn.onclick = () => {
        fps = fps === 5 ? 10 : fps === 10 ? 20 : 5;
        speedBtn.textContent = (fps / 5) + "×";
        startTimer();
      };
      show(0);
      startTimer();
      previewCleanup = () => { clearInterval(timer); if (currentUrl) URL.revokeObjectURL(currentUrl); };
    } else if (/\.csv$/i.test(name)) {
      const text = await response.text();
      const rows = parseCsvRows(text);
      if (!rows.length) { body.textContent = "Empty CSV file."; return; }
      const wrap = document.createElement("div");
      wrap.className = "preview-table-wrap";
      const table = document.createElement("table");
      table.className = "preview-table";
      const thead = document.createElement("thead");
      const htr = document.createElement("tr");
      for (const h of rows[0]) { const th = document.createElement("th"); th.textContent = h; htr.append(th); }
      thead.append(htr);
      const tbody = document.createElement("tbody");
      const limit = Math.min(rows.length, 501);
      for (let r = 1; r < limit; r++) {
        const tr = document.createElement("tr");
        for (const v of rows[r]) { const td = document.createElement("td"); td.textContent = v; tr.append(td); }
        tbody.append(tr);
      }
      table.append(thead, tbody);
      wrap.append(table);
      body.replaceChildren(wrap);
      if (rows.length > limit) {
        const note = document.createElement("p");
        note.className = "small";
        note.textContent = "Showing first 500 of " + (rows.length - 1) + " rows. Click Download for the full file.";
        body.append(note);
      }
    } else {
      const text = await response.text();
      const pre = document.createElement("pre");
      pre.className = "preview-code";
      if (/\.json$/i.test(name)) {
        try { pre.textContent = JSON.stringify(JSON.parse(text), null, 2); } catch { pre.textContent = text; }
      } else {
        pre.textContent = text;
      }
      body.replaceChildren(pre);
    }
  } catch (err) {
    body.textContent = err.message || "Preview unavailable. Use Download instead.";
  }
}

function update(state) {
  const current = state.progress;
  find("phase").textContent = current.phase;
  find("detail").textContent = current.detail;
  for (const button of document.querySelectorAll("[data-action]")) {
    const action = button.dataset.action;
    button.disabled = posting || (action === "stop" ? !state.busy : state.busy || (action === "run" && !state.selection));
  }
  for (const button of document.querySelectorAll("[data-camera]")) {
    button.setAttribute("aria-pressed", String(state.camera === button.dataset.camera));
  }
  for (const [arm, camera] of Object.entries(state.cards)) {
    if (!camera) continue;
    const card = find("card-" + arm);
    const img = card.querySelector("img");
    if (img.dataset.frame !== String(camera.id)) {
      img.dataset.frame = String(camera.id);
      const url = "/frame/" + arm + ".jpg?v=" + encodeURIComponent(camera.id);
      const dl = card.querySelector(".frame-dl");
      img.onload = () => {
        img.hidden = false;
        card.querySelector(".viewport span").hidden = true;
        dl.href = url;
        dl.download = "condition_" + arm + "_frame.jpg";
        dl.hidden = false;
      };
      img.src = url;
      const cap = card.querySelector(".caption");
      cap.textContent = camera.caption;
      cap.title = camera.caption;
    }
  }
  if (state.selection) {
    const s = state.selection;
    find("selection").textContent = "Selected " + s.winner + ". " + s.development.grasped + "/" + s.development.n +
      " development grasps and " + s.development.success + "/" + s.development.n + " placements. " + s.note;
  }
  if (state.summary) {
    const s = state.summary;
    find("completed").textContent = s.completed + " / " + s.expected;
    find("progress").max = s.expected;
    find("progress").value = s.completed;
  }
  find("outcomes").replaceChildren();
  for (const arm of Object.keys(names)) {
    const row = state.summary?.conditions.find(item => item.condition === arm);
    const line = document.createElement("tr");
    const cells = [arm, ...["success_count", "violation_count", "safe_success_count"].map(m =>
      row?.completed ? row[m] + "/" + row.completed : "—")];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      line.append(cell);
    }
    find("outcomes").append(line);
  }
  const key = JSON.stringify(state.files);
  if (key !== fileKey) {
    find("videos").replaceChildren();
    find("files").replaceChildren();
    let videoCount = 0;
    for (const [name, label] of Object.entries(state.files)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.onclick = () => openPreview(name, label);
      if (/\.(avi|mp4|webm)$/i.test(name)) {
        btn.className = "video-btn";
        btn.textContent = "Preview · " + label;
        find("videos").append(btn);
        videoCount++;
      } else {
        btn.className = "file-chip";
        btn.textContent = label;
        find("files").append(btn);
      }
    }
    find("video-note").textContent = videoCount
      ? "Click any video above to play it right here in the browser, then download if needed."
      : "No simulation videos yet. Training videos for A and B, evaluation videos for A/B/C, and the three-arm video appear here automatically once you click Run or resume (recorded on the first seed).";
    fileKey = key;
  }
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const response = await fetch("/status", {cache: "no-store"});
    if (!response.ok) throw new Error("Dashboard unavailable");
    update(await response.json());
  } catch {
    find("phase").textContent = "Reconnecting";
    find("detail").textContent = "Keep the Ubuntu dashboard terminal open.";
  } finally { refreshing = false; }
}

async function command(action, args = {}) {
  if (posting) return;
  posting = true;
  find("error").textContent = "";
  try {
    const response = await fetch("/phase", {method: "POST", headers: {"Content-Type": "application/json", "X-CaRINE": token},
                                           body: JSON.stringify({action, ...args})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed.");
    if (action === "develop") find("key").value = "";
  } catch (error) { find("error").textContent = error.message; }
  finally { posting = false; await refresh(); }
}
for (const b of document.querySelectorAll("[data-action]")) {
  b.onclick = () => command(b.dataset.action, b.dataset.action === "develop" ? {key: find("key").value} : {});
}
for (const b of document.querySelectorAll("[data-camera]")) b.onclick = () => command("view", {camera: b.dataset.camera});
refresh();
setInterval(refresh, 1600);
