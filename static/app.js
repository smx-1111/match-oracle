const $ = (id) => document.getElementById(id);
const pct = (p) => (p * 100).toFixed(1) + "%";

async function api(path, body) {
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) }
    : {};
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

/* ---------- tabs ---------- */
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    $("panel-" + t.dataset.tab).classList.add("active");
  })
);

/* ---------- shared render ---------- */
function renderBar(prefix, nameA, nameB, prob) {
  $(prefix + "-name-a").textContent = nameA;
  $(prefix + "-name-b").textContent = nameB;
  const a = $(prefix + "-bar-a"), b = $(prefix + "-bar-b");
  a.style.width = (prob * 100) + "%";
  b.style.width = ((1 - prob) * 100) + "%";
  a.textContent = pct(prob);
  b.textContent = pct(1 - prob);
  const fav = prob >= 0.5 ? nameA : nameB;
  $(prefix + "-fav").innerHTML =
    `Favorite: <b>${fav}</b> at ${pct(Math.max(prob, 1 - prob))}`;
  $(prefix + "-result").classList.add("show");
}

function showError(id, msg) {
  const el = $(id);
  el.textContent = msg;
  el.style.display = msg ? "block" : "none";
}

/* ================== TODAY ================== */
function fmtTime(start, live) {
  if (live) return '<span class="badge">LIVE</span>';
  if (!start) return '<span class="badge time">TBD</span>';
  const d = new Date(start + ":00Z");
  const txt = d.toLocaleString([], { month: "short", day: "numeric",
                                     hour: "2-digit", minute: "2-digit" });
  return `<span class="badge time">${txt}</span>`;
}

async function loadToday() {
  $("t-spin").style.display = "inline";
  try {
    const data = await api("/api/today");
    $("t-updated").textContent = `Last update: ${data.updated}.`;
    const list = $("t-list");
    list.innerHTML = "";
    if (!data.matches.length)
      list.innerHTML = '<div class="item muted">No rated pro matches found right now.</div>';
    for (const m of data.matches) {
      const p = m.prob;
      const favA = p >= 0.5;
      const conf = Math.max(p, 1 - p);
      const forms = (m.form_a !== undefined)
        ? `<span class="muted" style="font-size:12px">form ${pct(m.form_a)} / ${pct(m.form_b)}</span>` : "";
      const roster = (m.roster_a != null)
        ? `<span class="muted" style="font-size:12px">roster 14d ${pct(m.roster_a)} / ${pct(m.roster_b)}</span>` : "";
      list.insertAdjacentHTML("beforeend",
        `<div class="item">
           <span class="badge game ${m.game}">${m.game === "dota" ? "DOTA 2" : "CS2"}</span>
           ${fmtTime(m.start, m.live)}
           <span class="badge tier">${m.tier}</span>
           <span><b class="${favA ? "pick" : ""}">${m.team_a}</b> vs
                 <b class="${favA ? "" : "pick"}">${m.team_b}</b>
                 <span class="muted">BO${m.bo || "?"}</span></span>
           ${forms} ${roster}
           <span class="pct">${favA ? m.team_a : m.team_b} ${pct(conf)}</span>
         </div>`);
    }
  } catch (e) {
    $("t-list").innerHTML = `<div class="item muted">${e.message}</div>`;
  }
  $("t-spin").style.display = "none";
}
loadToday();
setInterval(loadToday, 5 * 60 * 1000);

/* ================== DOTA ================== */
const heroInputs = { r: [], d: [] };
for (const side of ["r", "d"]) {
  const grid = $(side === "r" ? "d-rheroes" : "d-dheroes");
  for (let i = 0; i < 5; i++) {
    const inp = document.createElement("input");
    inp.type = "text";
    inp.placeholder = "Hero " + (i + 1);
    inp.setAttribute("list", "dl-heroes");
    grid.appendChild(inp);
    heroInputs[side].push(inp);
  }
}

$("d-weight").addEventListener("input", (e) => {
  $("d-wlabel").textContent = e.target.value + "%";
  $("d-wlabel2").textContent = (100 - e.target.value) + "%";
});

$("d-predict").addEventListener("click", async () => {
  showError("d-error", "");
  try {
    const body = {
      radiant_team: $("d-rteam").value,
      dire_team: $("d-dteam").value,
      radiant_heroes: heroInputs.r.map((i) => i.value),
      dire_heroes: heroInputs.d.map((i) => i.value),
      team_weight: $("d-weight").value / 100,
    };
    const res = await api("/api/dota/predict", body);
    const nameA = res.radiant_team ? res.radiant_team.name : "Radiant";
    const nameB = res.dire_team ? res.dire_team.name : "Dire";
    renderBar("d", nameA, nameB, res.prob);
    const bd = $("d-breakdown");
    bd.innerHTML = "";
    for (const part of res.parts) {
      bd.insertAdjacentHTML("beforeend",
        `<span class="bd">${part.label}: <b>${pct(part.prob)}</b> radiant</span>`);
    }
    if (res.radiant_team) {
      bd.insertAdjacentHTML("beforeend",
        `<span class="bd">${res.radiant_team.name}: Elo <b>${Math.round(res.radiant_team.rating)}</b>, form <b>${pct(res.radiant_team.recent_winrate)}</b> (${res.radiant_team.games}g)</span>
         <span class="bd">${res.dire_team.name}: Elo <b>${Math.round(res.dire_team.rating)}</b>, form <b>${pct(res.dire_team.recent_winrate)}</b> (${res.dire_team.games}g)</span>`);
    }
    bd.insertAdjacentHTML("beforeend", `<span class="bd">${res.label}</span>`);
  } catch (e) { showError("d-error", e.message); }
});

$("d-live-btn").addEventListener("click", async () => {
  $("d-live-spin").style.display = "inline";
  $("d-live").innerHTML = "";
  try {
    const games = await api("/api/dota/live");
    if (!games.length)
      $("d-live").innerHTML = '<div class="item muted">No live league games right now.</div>';
    for (const g of games) {
      const p = g.prob;
      const right = p === undefined
        ? '<span class="pct muted">drafting…</span>'
        : `<span class="pct">${p >= 0.5 ? g.radiant : g.dire} ${pct(Math.max(p, 1 - p))}</span>`;
      $("d-live").insertAdjacentHTML("beforeend",
        `<div class="item"><span class="badge">LIVE</span>
         <span><b>${g.radiant}</b> vs <b>${g.dire}</b></span>${right}</div>`);
    }
  } catch (e) {
    $("d-live").innerHTML = `<div class="item muted">${e.message}</div>`;
  }
  $("d-live-spin").style.display = "none";
});

/* ================== CS2 ================== */
$("c-predict").addEventListener("click", async () => {
  showError("c-error", "");
  try {
    const maps = [...document.querySelectorAll("#c-maps .chip.on")]
      .map((c) => c.textContent);
    const res = await api("/api/cs2/predict", {
      team_a: $("c-teama").value,
      team_b: $("c-teamb").value,
      maps, bo: $("c-bo").value,
    });
    renderBar("c", res.team_a.name, res.team_b.name, res.prob);
    $("c-breakdown").innerHTML = `
      <span class="bd">${res.team_a.name}: Elo <b>${Math.round(res.team_a.rating)}</b>, form <b>${pct(res.team_a.recent_winrate)}</b> (${res.team_a.games}m)</span>
      <span class="bd">${res.team_b.name}: Elo <b>${Math.round(res.team_b.rating)}</b>, form <b>${pct(res.team_b.recent_winrate)}</b> (${res.team_b.games}m)</span>
      <span class="bd">Elo head-to-head: <b>${pct(res.elo_prob)}</b></span>
      <span class="bd">${res.label}</span>`;
    const holder = $("c-maps-table");
    holder.innerHTML = "";
    if (res.maps) {
      let rows = res.maps.map((m) => `
        <tr><td><b>${m.map}</b></td>
        <td><div class="mini-bar"><i style="width:${m.prob * 100}%"></i></div></td>
        <td>${pct(m.prob)}</td>
        <td class="muted">${pct(m.a_wr)} (${m.a_n}) vs ${pct(m.b_wr)} (${m.b_n})</td></tr>`).join("");
      holder.innerHTML = `<table class="maps">
        <tr><th>Map</th><th>${res.team_a.name} win chance</th><th></th><th>map winrates</th></tr>
        ${rows}</table>`;
    }
  } catch (e) { showError("c-error", e.message); }
});

$("c-up-btn").addEventListener("click", async () => {
  $("c-up-spin").style.display = "inline";
  $("c-upcoming").innerHTML = "";
  try {
    const rows = await api("/api/cs2/upcoming");
    if (!rows.length)
      $("c-upcoming").innerHTML = '<div class="item muted">Nothing scheduled.</div>';
    for (const m of rows) {
      const when = m.live
        ? '<span class="badge">LIVE</span>'
        : `<span class="badge time">${m.start || "TBD"}</span>`;
      const tier = `<span class="badge tier">${m.tier}-TIER</span>`;
      let mid, right;
      if (m.team_a) {
        const fav = m.prob >= 0.5 ? m.team_a : m.team_b;
        mid = `<span><b>${m.team_a}</b> vs <b>${m.team_b}</b> <span class="muted">BO${m.bo}</span></span>`;
        right = `<span class="pct">${fav} ${pct(Math.max(m.prob, 1 - m.prob))}</span>`;
      } else {
        mid = `<span class="muted">${(m.slug || "?").replaceAll("-", " ")}</span>`;
        right = '<span class="pct muted">unrated</span>';
      }
      $("c-upcoming").insertAdjacentHTML("beforeend",
        `<div class="item">${when}${tier}${mid}${right}</div>`);
    }
  } catch (e) {
    $("c-upcoming").innerHTML = `<div class="item muted">${e.message}</div>`;
  }
  $("c-up-spin").style.display = "none";
});

/* ---------- init datalists / map chips ---------- */
(async () => {
  try {
    const [heroes, dteams, cteams, maps] = await Promise.all([
      api("/api/dota/heroes"), api("/api/dota/teams"),
      api("/api/cs2/teams"), api("/api/cs2/maps"),
    ]);
    $("dl-heroes").innerHTML =
      heroes.map((h) => `<option value="${h}">`).join("");
    $("dl-dota-teams").innerHTML =
      dteams.map((t) => `<option value="${t.name}">`).join("");
    $("dl-cs2-teams").innerHTML =
      cteams.map((t) => `<option value="${t.name}">`).join("");
    $("c-maps").innerHTML =
      maps.map((m) => `<span class="chip">${m}</span>`).join("");
    document.querySelectorAll("#c-maps .chip").forEach((c) =>
      c.addEventListener("click", () => c.classList.toggle("on")));
  } catch (e) {
    console.error("init failed:", e);
  }
})();
