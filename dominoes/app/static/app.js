"use strict";

// ---------------------------------------------------------------- helpers
const $ = (sel) => document.querySelector(sel);
const DUMMY = -1;
const PIP_COLORS = ["#555", "#2f6db5", "#2f7d4f", "#b23a3a", "#7a4bb0", "#b5672f", "#1f8a8a",
                    "#9c2f6d", "#5a6b1e", "#2a2a2a", "#c2410c", "#0e7490", "#7c2d12",
                    "#4d7c0f", "#6d28d9", "#be123c"];

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
}

function tile([a, b], { size = "", button = false, onclick, cls = "", disabled = false } = {}) {
  const half = (v) => el("span", { class: "half", style: `color:${PIP_COLORS[v % PIP_COLORS.length]}` }, String(v));
  const props = { class: `tile ${size} ${cls}`.trim(), title: `${a}|${b}` };
  if (button) return el("button", { ...props, type: "button", onclick, disabled }, half(a), half(b));
  return el("span", props, half(a), half(b));
}

const key = ([a, b]) => `${Math.min(a, b)},${Math.max(a, b)}`;
const sameTile = (x, y) => key(x) === key(y);

function allTiles(highest) {
  const out = [];
  for (let a = 0; a <= highest; a++) for (let b = a; b <= highest; b++) out.push([a, b]);
  return out;
}

let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3500);
}

async function api(path, body) {
  document.body.classList.add("busy");
  let res;
  try {
    res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } finally {
    document.body.classList.remove("busy");
  }
  if (res.status >= 500) throw new Error(`Server error (${res.status}): see the server's console`);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText);
  return data;
}

// ----------------------------------------------------------------- state
let config = null;
let view = null;
let pending = null; // a tile chosen for the current player, waiting for a line
const setup = loadSetup();
let handSel = new Set();

function loadSetup() {
  const saved = JSON.parse(localStorage.getItem("dominoes.setup") || "null");
  return saved || {
    highest: 9, startValue: 9, me: 0, first: 0, agent: null,
    players: ["Me", "Player 2", "Player 3", "Player 4"].map((name) => ({ name, dealt: null })),
  };
}
function saveSetup() { localStorage.setItem("dominoes.setup", JSON.stringify(setup)); }

function show(screen) {
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== `screen-${screen}`;
  const bar = $("#bar-actions");
  bar.replaceChildren();
  if (screen === "table") {
    bar.append(
      el("button", { onclick: undo, title: "Undo the last move" }, "↶ Undo"),
      el("button", { onclick: endHand }, "End hand"),
    );
  }
  window.scrollTo(0, 0);
}

// ----------------------------------------------------------------- setup
function defaultSizes() {
  return config.default_hand_sizes[`${setup.highest},${setup.players.length}`] ||
    setup.players.map(() => 0);
}

function renderSetup() {
  const seg = $("#set-choice");
  seg.replaceChildren(...[6, 9, 12].map((h) =>
    el("button", { class: h === setup.highest ? "on" : "", onclick: () => {
      setup.highest = h; setup.startValue = h; setup.players.forEach((p) => (p.dealt = null)); renderSetup();
    } }, `Double-${h}`)));

  const sv = $("#start-value");
  sv.replaceChildren(...Array.from({ length: setup.highest + 1 }, (_, i) => setup.highest - i).map((v) =>
    el("option", { value: v, selected: v === setup.startValue }, `${v}|${v}`)));
  sv.onchange = () => { setup.startValue = Number(sv.value); saveSetup(); };

  const sizes = defaultSizes();
  const rows = setup.players.map((p, i) => el("div", { class: "player-row" },
    el("input", { type: "text", value: p.name, "aria-label": `Seat ${i + 1} name`,
      oninput: (e) => { p.name = e.target.value; saveSetup(); } }),
    el("input", { type: "radio", name: "me", checked: setup.me === i, "aria-label": "This is me",
      onchange: () => { setup.me = i; saveSetup(); } }),
    el("input", { type: "radio", name: "first", checked: setup.first === i, "aria-label": "Holds the starting double",
      onchange: () => { setup.first = i; saveSetup(); } }),
    el("input", { type: "number", min: 0, max: 99, value: p.dealt ?? sizes[i], "aria-label": "Tiles dealt",
      oninput: (e) => { p.dealt = Number(e.target.value); saveSetup(); } }),
    el("button", { class: "remove", title: "Remove", disabled: setup.players.length <= 2, onclick: () => {
      setup.players.splice(i, 1);
      setup.players.forEach((q) => (q.dealt = null));
      setup.me = Math.min(setup.me, setup.players.length - 1);
      setup.first = Math.min(setup.first, setup.players.length - 1);
      renderSetup();
    } }, "×"),
  ));
  $("#players").replaceChildren(...rows);

  // agents: rule agents always fit; trained agents only for the table they were trained on
  const n = setup.players.length;
  const trained = config.trained_agents.filter((a) => a.num_players === n && a.highest === setup.highest);
  const options = [
    ...trained.map((a) => ({ value: a.name, label: a.name.replace(/^trainValueAgent_/, "") })),
    ...config.rule_agents.map((r) => ({ value: r, label: r })),
  ];
  if (!options.some((o) => o.value === setup.agent)) setup.agent = options[0].value;
  const ag = $("#agent");
  ag.replaceChildren(
    ...(trained.length ? [el("optgroup", { label: "Trained" }, ...trained.map((a) =>
      el("option", { value: a.name, selected: a.name === setup.agent }, a.name.replace(/^trainValueAgent_/, ""))))] : []),
    el("optgroup", { label: "Rule-based" }, ...config.rule_agents.map((r) =>
      el("option", { value: r, selected: r === setup.agent }, r))),
  );
  ag.onchange = () => { setup.agent = ag.value; saveSetup(); };
  $("#agent-hint").textContent = trained.length ? "" :
    `No trained agents for ${n} players and double-${setup.highest}; rule-based agents only.`;
  saveSetup();
}

$("#add-player").onclick = () => {
  setup.players.push({ name: `Player ${setup.players.length + 1}`, dealt: null });
  setup.players.forEach((p) => (p.dealt = null));
  renderSetup();
};
$("#to-hand").onclick = () => {
  if (setup.players.some((p) => !p.name.trim())) return toast("Every player needs a name");
  handSel = new Set();
  renderHandEntry();
  show("hand");
};

// ------------------------------------------------------------ hand entry
function dealtCounts() {
  const sizes = defaultSizes();
  return setup.players.map((p, i) => p.dealt ?? sizes[i]);
}

function expectedHandSize() {
  // the starting double goes on the table, so it isn't entered
  return dealtCounts()[setup.me] - (setup.first === setup.me ? 1 : 0);
}

function renderHandEntry() {
  const start = [setup.startValue, setup.startValue];
  const grid = $("#hand-grid");
  const rows = [];
  for (let a = 0; a <= setup.highest; a++) {
    const row = [];
    for (let b = a; b <= setup.highest; b++) {
      const t = [a, b];
      const k = key(t);
      const isStart = sameTile(t, start);
      row.push(tile(t, {
        button: true, disabled: isStart, cls: handSel.has(k) ? "sel" : "",
        onclick: () => { handSel.has(k) ? handSel.delete(k) : handSel.add(k); renderHandEntry(); },
      }));
    }
    rows.push(el("div", { class: "row" }, ...row));
  }
  grid.replaceChildren(...rows);
  const want = expectedHandSize();
  const me = setup.players[setup.me].name;
  $("#hand-hint").textContent =
    `${handSel.size} of ${want} selected for ${me}. ` +
    `${start.join("|")} starts the hand${setup.first === setup.me ? " (yours — it's on the table, so leave it out)" : ""}.`;
  $("#start-hand").textContent = handSel.size === want ? "Start hand" : `Start hand (${handSel.size}/${want})`;
}

$("#back-setup").onclick = () => { renderSetup(); show("setup"); };
$("#start-hand").onclick = async () => {
  const want = expectedHandSize();
  if (handSel.size !== want && !confirm(`You picked ${handSel.size} tiles but expected ${want}. Start anyway?`)) return;
  try {
    view = await api("/api/hand", {
      highest: setup.highest,
      players: setup.players.map((p) => p.name.trim()),
      my_seat: setup.me,
      start_value: setup.startValue,
      first_player: setup.first,
      hand_sizes: dealtCounts(),
      my_hand: [...handSel].map((k) => k.split(",").map(Number)),
      agent: setup.agent,
    });
    pending = null;
    renderTable();
    show("table");
  } catch (err) { toast(err.message); }
};

// ----------------------------------------------------------------- table
const tiles = (n) => `${n} tile${n === 1 ? "" : "s"}`;
const agentLabel = (name) => name.replace(/^trainValueAgent_/, "");
const lineName = (line) => (line === DUMMY ? "dummy" : `${view.players[line]}'s line`);

function playsFor(domino) {
  return view.legal.filter((p) => sameTile(p.domino, domino)).map((p) => p.line);
}

async function send(path, body) {
  try {
    view = await api(path, body);
    pending = null;
    renderTable();
  } catch (err) { toast(err.message); }
}
const play = (domino, line) => send("/api/play", { domino, line });
const pass = () => send("/api/pass", {});
const undo = () => send("/api/undo", {});
async function endHand() {
  if (view.active && !view.over && !confirm("End this hand? It stays saved, but you can't add more moves.")) return;
  await api("/api/end", {});
  view = null;
  // next hand: the next double down, same players
  setup.startValue = (setup.startValue + setup.highest) % (setup.highest + 1);
  saveSetup();
  renderSetup();
  show("setup");
}

function choose(domino) {
  const lines = playsFor(domino);
  if (lines.length === 1) return play(domino, lines[0]);
  pending = pending && sameTile(pending, domino) ? null : domino;
  renderTable();
}

function renderTable() {
  const v = view;
  const cur = v.current_player;
  const curName = cur == null ? "" : v.players[cur];

  // banner
  const banner = $("#turn-banner");
  if (v.over) {
    banner.className = "banner over";
    const out = v.hand_sizes.findIndex((s) => s === 0);
    banner.replaceChildren(
      v.end_reason === "out" ? `${v.players[out]} went out` : "Blocked — nobody can play",
      el("small", {}, `Hand over. ${v.players[v.my_seat]} is left with ${v.my_pips} pips.`));
  } else if (v.my_turn) {
    banner.className = "banner mine";
    banner.replaceChildren(`Your turn, ${curName}`,
      el("small", {}, v.advice.length ? `${agentLabel(v.agent)} ranks your ${v.advice.length} options` : "Nothing you can play"));
  } else {
    banner.className = "banner";
    banner.replaceChildren(`${curName}'s turn`, el("small", {}, `${tiles(v.hand_sizes[cur])} left — what did they play?`));
  }

  renderAction();
  renderLines();

  // my hand
  const myLegal = v.my_turn ? new Set(v.legal.map((p) => key(p.domino))) : null;
  $("#my-pips").textContent = `· ${tiles(v.my_hand.length)}, ${v.my_pips} pips`;
  $("#my-hand").replaceChildren(...v.my_hand.map((t) => myLegal
    ? tile(t, { button: true, cls: [myLegal.has(key(t)) ? "" : "dim", pending && sameTile(pending, t) ? "sel" : ""].join(" "),
                disabled: !myLegal.has(key(t)), onclick: () => choose(t) })
    : tile(t)));

  // log
  $("#move-count").textContent = `· ${v.moves.length}`;
  $("#log").replaceChildren(...v.moves.slice().reverse().map((m) => el("li", {},
    el("b", {}, v.players[m.player]), " ",
    m.domino ? ["played", tile(m.domino, { size: "small" }), `on ${m.line === m.player ? "their own line" : lineName(m.line)}`] : "passed")));
  $("#saved-to").textContent = `Saved to ${v.saved_to}`;
}

function renderAction() {
  const v = view;
  const box = $("#action");
  box.hidden = false;
  if (v.over) {
    box.replaceChildren(el("button", { class: "primary wide", onclick: endHand }, `Next hand (${(setup.startValue + setup.highest) % (setup.highest + 1)}|${(setup.startValue + setup.highest) % (setup.highest + 1)})`));
    return;
  }

  if (v.my_turn) {
    if (!v.advice.length) {
      box.replaceChildren(el("p", { class: "hint" }, "No legal plays — you pass and your line opens to everyone."),
        el("button", { class: "primary wide", onclick: pass }, "Pass"));
      return;
    }
    const list = el("ol", { class: "advice" }, ...v.advice.map((o, i) => el("li", {
      class: o.recommended ? "best" : "", onclick: () => play(o.domino, o.line), title: "Play this",
    },
      tile(o.domino, { size: "big" }),
      el("span", { class: "where" }, el("b", {}, o.recommended ? "★ Recommended" : `Option ${i + 1}`),
        `on ${o.line === v.my_seat ? "your own line" : lineName(o.line)}`),
      el("span", { class: "val" }, o.value == null ? "∞" : o.value.toFixed(Math.abs(o.value) < 100 ? 1 : 0),
        el("small", {}, v.value_label)),
    )));
    const children = [el("h3", {}, "Suggestions ", el("span", { class: "muted" }, `· tap to play${v.lower_is_better ? " · lower is better" : ""}`)), list];
    if (pending) children.push(lineChoices());
    children.push(el("p", { class: "hint" }, "Played something else? Tap it in your hand below."));
    box.replaceChildren(...children);
    return;
  }

  // someone else's turn: which tile did they play?
  const cands = [];
  const seen = new Set();
  for (const p of v.legal) if (!seen.has(key(p.domino))) { seen.add(key(p.domino)); cands.push(p.domino); }
  cands.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  const children = [
    el("h3", {}, `What did ${v.players[v.current_player]} play?`,
      el("span", { class: "muted" }, ` · open: ${v.open_lines.map((o) => `${o.line === DUMMY ? "dummy" : v.players[o.line]} ${o.value}`).join(", ")}`)),
    cands.length
      ? el("div", { class: "tile-row wrap" }, ...cands.map((t) =>
          tile(t, { button: true, size: "big", cls: pending && sameTile(pending, t) ? "sel" : "", onclick: () => choose(t) })))
      : el("p", { class: "hint" }, "None of the tiles you haven't seen fit an open line, so they must pass."),
  ];
  if (pending) children.push(lineChoices());
  children.push(el("div", { class: "action-foot" }, el("button", { onclick: pass }, `${v.players[v.current_player]} passed`)));
  box.replaceChildren(...children);
}

function lineChoices() {
  return el("div", { class: "choices" },
    el("span", { class: "hint", style: "flex-basis:100%" }, `Play ${pending.join("|")} on…`),
    ...playsFor(pending).map((line) => el("button", { class: "primary", onclick: () => play(pending, line) },
      line === view.current_player ? "own line" : lineName(line))));
}

function renderLines() {
  const v = view;
  const targets = pending ? new Set(playsFor(pending)) : new Set();
  const row = (line, name, info, tiles, open, opts) => el("div", {
    class: ["line", opts.me && "me", opts.current && "current", opts.closed && "closed", targets.has(line) && "target"].filter(Boolean).join(" "),
    onclick: targets.has(line) ? () => play(pending, line) : null,
  },
    el("div", { class: "who" }, name, el("small", {}, info, ...(opts.badges || []))),
    el("div", { class: "chain" }, ...tiles.map((t) => tile(t, { size: "small" }))),
    el("div", { class: "open", title: "Open end" }, String(open)),
  );
  const rows = v.lines.map((l) => row(l.seat, v.players[l.seat],
    `${tiles(v.hand_sizes[l.seat])}${l.seat === v.my_seat ? " · me" : ""}`,
    l.tiles, l.open, {
      me: l.seat === v.my_seat, current: l.seat === v.current_player,
      closed: !(l.penny_up || l.seat === v.current_player),
      badges: [l.penny_up && el("span", { class: "badge penny", title: "Penny up: open to everyone" }, "open"),
               l.passed && el("span", { class: "badge passed" }, "passed")].filter(Boolean),
    }));
  rows.push(row(DUMMY, "Dummy", v.dummy.playable ? "open to all" : "not open yet",
    v.dummy.tiles, v.dummy.open, { closed: !v.dummy.playable }));
  $("#lines").replaceChildren(...rows);
}

// ------------------------------------------------------------------ boot
(async function boot() {
  try {
    config = await api("/api/config");
    view = await api("/api/state");
  } catch (err) { return toast(`Can't reach the server: ${err.message}`); }
  if (view.active) {
    setup.startValue = view.start_value;
    renderTable();
    show("table");
  } else {
    renderSetup();
    show("setup");
  }
})();
