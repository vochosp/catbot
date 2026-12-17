// Shared logic of the web pages. Each page defines window.THEME (how things look) before loading this file.
const NAMES = {IDLE:"Sedí", ALERT:"Zbystřila", STALK:"Číhá", WIGGLE:"Vrtí zadkem", POUNCE:"Skáče!", RECOVER:"Vydechuje",
  SEARCH:"Hledá světlo", BORED:"Nudí se", NAP:"Spí", WANDER:"Bloumá", SETTLE:"Uvelebuje se", ZOOMIES:"Pobíhá",
  AVOID:"Vyhýbá se překážce", UNSTUCKING:"Vyprošťuje se", RAMPAGE:"Zuří"};
const $ = id => document.getElementById(id);
let enabled = false, editing = null, ok = true;

function send(cmd, value, key) {
  return fetch("/api/cmd", {method: "POST", body: JSON.stringify({cmd, value, key})})
    .then(r => { if (!r.ok) return r.json().then(j => alert(j.error || "chyba")); });
}
$("btnGo").onclick = () => send(enabled ? "stop" : "start");
$("btnStop").onclick = () => send("estop");
document.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); send("estop"); } });
for (const [grp, cmd] of [["grpLight", "light"], ["grpObs", "obstacle"]])
  $(grp).querySelectorAll("button").forEach(b => b.onclick = () => send(cmd, b.dataset.v));
$("swIdle").onchange = e => send("idle_life", e.target.checked);
$("swStall").onchange = e => send("stall", e.target.checked);

function frac(x) { return Math.round(100 * Math.max(0, Math.min(1, x))) + "%"; }

function render(s) {
  enabled = s.enabled;
  $("state").textContent = s.enabled ? (NAMES[s.state] || s.state) : "Vypnuto";
  $("status").textContent = s.status;
  const b = [];
  b.push(s.spot ? THEME.badge("světlo vidí", "ok") : THEME.badge("světlo nevidí", "off"));
  if (s.blocked) b.push(THEME.badge("zákaz jízdy vpřed: " + s.blocked, "warn"));
  if (s.stuck) b.push(THEME.badge("zaseknutá", "bad"));
  $("badges").innerHTML = b.join("");
  const go = $("btnGo");
  go.textContent = s.enabled ? "Zastavit kočku" : "Spustit kočku";
  go.className = THEME.goClass(s.enabled);
  $("energy").style.width = frac(s.energy); $("enV").textContent = Math.round(100 * s.energy) + " %";
  $("interest").style.width = frac(s.interest); $("inV").textContent = Math.round(100 * s.interest) + " %";
  const np = s.net_p, net = $("net");
  if (s.obstacle_mode === "network" && np !== null) {
    net.style.width = frac(np); net.className = THEME.netClass(np >= s.values.net_threshold);
    $("netV").textContent = Math.round(100 * np) + " %";
  } else { net.style.width = "0%"; $("netV").textContent = "síť nepoužita"; }
  $("grpLight").querySelectorAll("button").forEach(x => THEME.seg(x, x.dataset.v === s.light_mode));
  $("grpObs").querySelectorAll("button").forEach(x => {
    THEME.seg(x, x.dataset.v === s.obstacle_mode);
    if (x.dataset.v === "network") x.disabled = !s.net_available;
  });
  if (document.activeElement !== $("swIdle")) $("swIdle").checked = s.idle_life;
  if (document.activeElement !== $("swStall")) $("swStall").checked = s.stall_enabled;
  $("fps").textContent = s.fps + " fps";
  document.querySelectorAll("input[data-key]").forEach(inp => {
    if (editing !== inp.dataset.key) { inp.value = s.values[inp.dataset.key]; setLabel(inp); }
  });
}
function setLabel(inp) { $("v_" + inp.dataset.key).textContent = Number(inp.value).toFixed(inp.dataset.step < 1 ? 2 : 0); }

function buildSliders(list) {
  for (const p of list) {
    const row = document.createElement("div");
    row.className = "mb-2";
    row.innerHTML = THEME.sliderRow(p);
    (p.group === "main" ? $("sliders") : $("slidersMore")).appendChild(row);
    const inp = row.querySelector("input");
    inp.oninput = () => { editing = p.key; setLabel(inp); };
    inp.onchange = () => { send("param", inp.value, p.key).then(() => editing = null); };
    setLabel(inp);
  }
}

async function poll() {
  try {
    const r = await fetch("/api/state"); render(await r.json());
    if (!ok) { ok = true; THEME.conn($("conn"), true); $("video").src = "/stream.mjpg?" + Date.now(); }
  } catch (e) { ok = false; THEME.conn($("conn"), false); }
  setTimeout(poll, 300);
}
fetch("/api/params").then(r => r.json()).then(buildSliders).then(() => { $("video").src = "/stream.mjpg"; poll(); });
