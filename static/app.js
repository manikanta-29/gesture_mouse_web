"use strict";
const $ = id => document.getElementById(id);
let wantSetup = false, lastMode = "idle";

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Requested-With": "gesture-ui"},
    body: JSON.stringify(body)
  };
  const r = await fetch(path, opt);
  let j = {}; try { j = await r.json(); } catch (e) {}
  if (j.ok === false || !r.ok) $("msg").textContent = j.message || ("Request failed (" + r.status + ")");
  else $("msg").textContent = "";
  return j;
}

function dots(el, done, total) {
  el.replaceChildren();
  for (let i = 0; i < total; i++) {
    const s = document.createElement("span");
    if (i < done) s.className = "on";
    el.appendChild(s);
  }
}

function setBadge(text, cls) { const b = $("badge"); b.textContent = text; b.className = "badge " + cls; }

function render(s) {
  const mode = s.mode;
  for (const id of ["p-login", "p-setup", "p-run", "p-enroll"]) $(id).hidden = true;
  $("meter-box").hidden = !(mode === "run");

  // camera preview only while the camera is on
  if (mode !== "idle" && lastMode === "idle") $("video").src = "/video?" + Date.now();
  if (mode === "idle" && lastMode !== "idle") $("video").removeAttribute("src");
  $("vplaceholder").hidden = mode !== "idle";
  lastMode = mode;

  if (mode === "idle") {
    setBadge(s.pass_block ? "blocked " + s.pass_block + "s" : "camera off", s.pass_block ? "bad" : "off");
    const setup = wantSetup || !s.profile_exists;
    $("p-setup").hidden = !setup; $("p-login").hidden = setup;
    $("old-pass").hidden = !s.profile_exists;
    $("btn-to-login").hidden = !s.profile_exists;
  } else if (mode === "enroll") {
    setBadge("enrolling", "warn");
    $("p-enroll").hidden = false;
    const e = s.enroll || {};
    $("en-msg").textContent = e.message || "";
    const posing = e.step === "pose" || e.step === "capturing";
    $("btn-capture").hidden = !posing;
    $("btn-capture").disabled = e.step !== "pose";
    $("en-bar").style.width = posing ? Math.round(100 * ((e.pose + (e.captured / e.need)) / e.total_poses)) + "%" : "100%";
    if (posing) {
      $("en-title").textContent = "Pose " + (e.pose + 1) + " of " + e.total_poses + ": " + e.pose_name;
      $("en-dots").replaceChildren();
    } else {
      $("en-title").textContent = e.step === "pin2" ? "Confirm your secret sequence" : "Record your secret sequence";
      dots($("en-dots"), e.pin_progress, e.pin_length);
    }
  } else {
    $("p-run").hidden = false;
    const map = {UNLOCKED: ["UNLOCKED", "ok"], AWAIT_PIN: ["enter gesture PIN", "warn"],
                 LOCKED: ["locked", "bad"], LOCKOUT: ["locked out", "bad"]};
    const [txt, cls] = map[s.state] || ["…", "off"];
    setBadge(s.paused && s.state === "UNLOCKED" ? "paused" : txt, s.paused && s.state === "UNLOCKED" ? "warn" : cls);
    $("run-title").textContent = s.state === "UNLOCKED" ? "Cursor control is active" : "Locked";
    $("run-msg").textContent = s.state === "UNLOCKED" ? (s.frozen ? "Frozen - only one hand allowed" : "Only your hand can control the cursor.") : s.message;
    dots($("run-dots"), s.pin_progress || 0, s.state === "AWAIT_PIN" ? s.pin_length : 0);
    $("run-gesture").textContent = s.gesture ? "Gesture: " + s.gesture : "";
    $("btn-pause").textContent = s.paused ? "Resume" : "Pause";
    if (s.dist != null) {
      const pct = Math.min(100, 50 * s.dist / s.threshold);
      $("meter-fill").style.width = pct + "%";
      $("meter-fill").style.background = s.dist <= s.threshold ? "var(--ok)" : "var(--bad)";
      $("meter-text").textContent = s.dist.toFixed(2) + " / limit " + s.threshold.toFixed(2);
    } else { $("meter-fill").style.width = "0"; $("meter-text").textContent = "no hand"; }
  }

  const ul = $("events"); ul.replaceChildren();
  for (const ev of s.events.slice().reverse()) {
    const li = document.createElement("li");
    li.className = ev.kind; li.textContent = ev.t + "  " + ev.kind + "  " + ev.msg;
    ul.appendChild(li);
  }
}

async function poll() {
  try { render(await api("/api/status")); }
  catch (e) { setBadge("server offline", "bad"); }
  setTimeout(poll, 300);
}

$("btn-login").onclick = async () => { await api("/api/login", {passphrase: $("login-pass").value}); $("login-pass").value = ""; };
$("login-pass").onkeydown = e => { if (e.key === "Enter") $("btn-login").click(); };
$("btn-to-setup").onclick = () => { wantSetup = true; };
$("btn-to-login").onclick = () => { wantSetup = false; };
$("btn-enroll").onclick = async () => {
  if ($("new-pass").value !== $("new-pass2").value) { $("msg").textContent = "Passphrases do not match"; return; }
  const j = await api("/api/enroll/begin", {passphrase: $("new-pass").value, old_passphrase: $("old-pass").value});
  if (j.ok) { wantSetup = false; for (const id of ["new-pass", "new-pass2", "old-pass"]) $(id).value = ""; }
};
$("btn-capture").onclick = () => api("/api/enroll/capture", {});
$("btn-cancel").onclick = () => api("/api/enroll/cancel", {});
$("btn-lock").onclick = () => api("/api/lock", {});
$("btn-pause").onclick = () => api("/api/pause", {paused: $("btn-pause").textContent === "Pause"});
$("btn-logout").onclick = () => api("/api/logout", {});
poll();
