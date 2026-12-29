"use strict";

// ---------------------------------------------------------------- helpers
const $ = (sel) => document.querySelector(sel);
const DUMMY = -1;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) { if (v) node.addEventListener(k.slice(2), v); }
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c);
  return node;
}
const classes = (...names) => names.filter(Boolean).join(" ");
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const range = (n) => Array.from({ length: n }, (_, i) => i);

let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 4000);
}

let waiting = false; // one request at a time, so a double tap can't enter two moves
async function api(path, body) {
  waiting = true;
  document.body.classList.add("busy");
  try {
    const res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (res.status >= 500) throw new Error(`Server error (${res.status}): see the server's console`);
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    return data;
  } finally {
    waiting = false;
    document.body.classList.remove("busy");
  }
}

// ----------------------------------------------------------------- state
let config = null;
let view = null;
let pending = null; // one of my tiles that fits several lines, waiting for me to pick one
let showAll = false; // every suggestion, or just the top few
let fixing = false; // the hand screen is correcting my tiles rather than starting a hand

// kept in the browser: the players and settings, and the hand being entered
const setup = {
  highest: 12, startValue: 12, me: 0, advisor: null, allAgents: false, shortSeat: null, faces: "numbers", colors: {},
  players: ["Me", "Player 2", "Player 3", "Player 4"].map((name) => ({ name })),
  ...JSON.parse(localStorage.getItem("dominoes.setup") || "{}"),
};
const firstVisit = !localStorage.getItem("dominoes.setup");
const saveSetup = () => localStorage.setItem("dominoes.setup", JSON.stringify(setup));
let picked = new Set(JSON.parse(localStorage.getItem("dominoes.picked") || "[]"));
const savePicked = () => localStorage.setItem("dominoes.picked", JSON.stringify([...picked]));

// --------------------------------------------------------------- dominoes
// One colour per number, everywhere. Sets differ, so each can be changed.
const COLORS = ["#fbf7ec", "#4dbdf5", "#35ab4c", "#d8232a", "#8b5a2b", "#1b3fa6", "#ffd21f",
                "#f58ac0", "#077f80", "#7a2fb0", "#f5821f", "#353535", "#a3a3a3"];
const pipColor = (v) => setup.colors[v] || COLORS[v];

function inkFor(hex) { // white or dark, whichever stands out more
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.3 ? "#1d2522" : "#fff";
}
function applyColors() {
  COLORS.forEach((_, v) => {
    document.documentElement.style.setProperty(`--pip-${v}`, pipColor(v));
    document.documentElement.style.setProperty(`--ink-${v}`, inkFor(pipColor(v)));
  });
}

// where the dots go for each number, on a 30 x 30 half
const DOTS = (() => {
  const [a, m, z] = [7, 15, 23];
  const sides = (ys) => ys.flatMap((y) => [[a, y], [z, y]]);
  const four = [5, 11.7, 18.3, 25];
  const six = sides([a, m, z]);
  const eight = [...six, [m, a], [m, z]];
  return [[], [[m, m]], [[a, a], [z, z]], [[a, a], [m, m], [z, z]], sides([a, z]), [...sides([a, z]), [m, m]], six, [...six, [m, m]],
          eight, [...eight, [m, m]], [...sides(four), [m, 5], [m, 25]], [...sides(four), [m, 5], [m, 15], [m, 25]],
          [...sides(four), ...four.map((y) => [m, y])]];
})();
function face(v) {
  if (setup.faces === "numbers") return String(v);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 30 30");
  for (const [x, y] of DOTS[v]) {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    for (const [k, n] of [["cx", x], ["cy", y], ["r", v > 9 ? 2.7 : 3.1]]) c.setAttribute(k, n);
    svg.append(c);
  }
  return svg;
}
const half = (v) => el("span", { class: "half", style: `background:var(--pip-${v});color:var(--ink-${v})` }, face(v));

/** A domino with its halves in the order given. Any `on...` handler makes it a button. */
function tile([a, b], { cls = "", ...props } = {}) {
  const button = "onclick" in props;
  return el(button ? "button" : "span", { class: classes("tile", cls), "aria-label": `${a}|${b}`, title: `${a}|${b}`, ...(button && { type: "button" }), ...props },
    half(a), half(b));
}
const highFirst = ([a, b]) => (a >= b ? [a, b] : [b, a]);
const key = (t) => highFirst(t).join(",");
const sameTile = (x, y) => key(x) === key(y);
const byHigh = (x, y) => { const [a, b] = [highFirst(x), highFirst(y)]; return b[0] - a[0] || b[1] - a[1]; };
/** The domino turned so that the end touching `value` comes first. */
const touching = ([a, b], value) => (a === value ? [a, b] : [b, a]);
const name = (t) => highFirst(t).join("|");

// --------------------------------------------------------------- screens
function show(screen) {
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== `screen-${screen}`;
  const button = (label, onclick, title) => el("button", { onclick, title }, label);
  $("#bar-actions").replaceChildren(...{
    players: [],
    hand: fixing ? [button("Cancel", () => { fixing = false; picked = dealtToMe(); show("table"); })] : [button("Players & settings", openPlayers)],
    start: [button("← My tiles", openHand)],
    table: [button("↶ Undo", undo, "Take back the last move (U)"), button("End hand", endHand)],
  }[screen]);
  window.scrollTo(0, 0);
}
function openPlayers() { renderPlayers(); show("players"); }
function openHand() { fixing = false; renderHand(); show("hand"); }

// ---------------------------------------------------- players and settings
/** The advisor to use at this table: my choice if it's listed and can play here, or else the default, or else the first that can.
 *  `others` are the trained agents only listed with "Show all trained agents". */
function advisor() {
  const n = setup.players.length;
  const h = setup.highest;
  const fits = config.trained_agents.filter((a) => a.min_players <= n && n <= a.max_players && a.min_highest <= h && h <= a.max_highest);
  const trained = fits.filter((a) => !a.other).map((a) => a.name);
  const others = setup.allAgents ? fits.filter((a) => a.other).map((a) => a.name) : [];
  const options = [...trained, ...others, ...config.rule_agents];
  return { trained, others, choice: [setup.advisor, config.default_agent].find((a) => options.includes(a)) || options[0] };
}

function renderPlayers() {
  $("#set-choice").replaceChildren(...[12, 9, 6].map((h) => el("button", { class: h === setup.highest ? "on" : "", onclick: () => {
    if (h === setup.highest) return;
    setup.highest = setup.startValue = h;
    picked = new Set(); savePicked();
    renderPlayers();
  } }, `Double-${h}`)));

  $("#players").replaceChildren(...setup.players.map((p, i) => el("div", { class: "player-row" },
    el("input", { type: "text", value: p.name, "aria-label": `Player ${i + 1}`, oninput: (e) => { p.name = e.target.value; saveSetup(); } }),
    el("input", { type: "radio", name: "me", checked: setup.me === i, "aria-label": "This is me", onchange: () => { setup.me = i; saveSetup(); } }),
    el("button", { class: "remove", title: "Remove", disabled: setup.players.length <= 2, onclick: () => {
      setup.players.splice(i, 1);
      if (i < setup.me) setup.me -= 1;
      setup.me = Math.min(setup.me, setup.players.length - 1);
      setup.shortSeat = null;
      renderPlayers();
    } }, "×"))));
  $("#add-player").hidden = setup.players.length >= 8;

  const { trained, others, choice } = advisor();
  const option = (a) => el("option", { value: a, selected: a === choice }, a + (a === config.default_agent ? " (default)" : ""));
  const select = $("#agent");
  select.replaceChildren(
    trained.length ? el("optgroup", { label: "Trained" }, trained.sort((a, b) => (b === config.default_agent) - (a === config.default_agent)).map(option)) : "",
    others.length ? el("optgroup", { label: "Other trained agents" }, others.map(option)) : "",
    el("optgroup", { label: "Rule-based" }, config.rule_agents.map(option)));
  select.onchange = () => { setup.advisor = select.value === config.default_agent ? null : select.value; saveSetup(); };
  $("#all-agents-field").hidden = !config.trained_agents.some((a) => a.other);
  $("#all-agents").checked = setup.allAgents;
  $("#all-agents").onchange = (e) => { setup.allAgents = e.target.checked; renderPlayers(); };
  $("#agent-hint").textContent = trained.length || others.length ? "" : `No trained agent can play double-${setup.highest} with ${setup.players.length} players, so only the rule-based ones are here.`;

  $("#face-choice").replaceChildren(...["numbers", "dots"].map((f) => el("button", { class: f === setup.faces ? "on" : "", onclick: () => { setup.faces = f; renderPlayers(); } }, f)));
  $("#colors").replaceChildren(...range(setup.highest + 1).map((v) => el("label", { title: `Colour of ${v}` }, half(v),
    el("input", { type: "color", value: pipColor(v), "aria-label": `Colour of ${v}`, onchange: (e) => { setup.colors[v] = e.target.value; applyColors(); renderPlayers(); } }))));
  saveSetup();
}
$("#add-player").onclick = () => {
  setup.players.push({ name: `Player ${setup.players.length + 1}` });
  setup.shortSeat = null;
  renderPlayers();
};
$("#reset-colors").onclick = () => { setup.colors = {}; applyColors(); renderPlayers(); };
$("#to-hand").onclick = () => {
  if (setup.players.some((p) => !p.name.trim())) return toast("Every player needs a name");
  openHand();
};

// ---------------------------------------------------------------- my tiles
/** How the set is dealt: `usual` tiles each, except `count` players who get `odd`. */
function deal() {
  const n = setup.players.length;
  const total = ((setup.highest + 1) * (setup.highest + 2)) / 2;
  const [each, extra] = [Math.floor(total / n), total % n];
  return extra <= n / 2 ? { usual: each, odd: each + 1, count: extra } : { usual: each + 1, odd: each, count: n - extra };
}

/** The tiles this hand started with, including the starting double if it was mine. */
function dealtToMe() {
  const start = view.first_player === view.my_seat ? [key([view.start_value, view.start_value])] : [];
  return new Set([...view.my_dealt.map(key), ...start]);
}

function renderHand() {
  const start = [setup.startValue, setup.startValue];
  $("#round-field").hidden = fixing;
  $("#round").replaceChildren(...range(setup.highest + 1).reverse().map((v) =>
    tile([v, v], { cls: classes("upright", v === setup.startValue && "sel"), onclick: () => { setup.startValue = v; saveSetup(); renderHand(); } })));

  const taken = new Set(fixing ? view.moves.filter((m) => m.domino && m.player !== view.my_seat).map((m) => key(m.domino)) : []);
  if (fixing) taken.add(key(start));
  const grid = $("#hand-grid");
  grid.style.setProperty("--n", setup.highest + 1);
  grid.replaceChildren(...range(setup.highest + 1).reverse().flatMap((a) => range(a + 1).reverse().map((b) => {
    const k = key([a, b]);
    return tile([a, b], {
      cls: classes("grid-tile", picked.has(k) && "sel", k === key(start) && "starts"), "aria-pressed": String(picked.has(k)), disabled: taken.has(k),
      style: `grid-area:${setup.highest - a + 1}/${setup.highest - b + 1}`,
      onclick: () => { picked.has(k) ? picked.delete(k) : picked.add(k); savePicked(); renderHand(); },
    });
  })));
  grid.classList.toggle("picking", picked.size > 0);

  const { usual, odd, count } = deal();
  const sizes = count ? [usual, odd].sort((x, y) => x - y) : [usual];
  const mine = picked.has(key(start));
  $("#hand-title").textContent = fixing ? "Fix my tiles (every one I was dealt)" : "My tiles";
  $("#hand-count").replaceChildren(el("b", {}, String(picked.size)), ` of ${sizes.join(" or ")}`,
    fixing ? "" : el("small", {}, mine ? `You have ${name(start)}, so you start` : `Tap ${name(start)} too if you have it`));
  $("#hand-count").classList.toggle("ready", sizes.includes(picked.size));
  $("#clear-hand").hidden = fixing;
  $("#hand-done").textContent = fixing ? "Save" : mine ? "Start" : "Next: who started?";
}
$("#clear-hand").onclick = () => { picked = new Set(); savePicked(); renderHand(); };
$("#hand-done").onclick = async () => {
  const { usual, odd, count } = deal();
  const hand = [...picked].map((k) => k.split(",").map(Number));
  if (fixing) {
    if (await send("/api/correct", { my_hand: hand })) { fixing = false; savePicked(); show("table"); }
    return;
  }
  if (!picked.size) return toast("Tap the tiles you were dealt");
  if (picked.size !== usual && !(count && picked.size === odd) &&
      !confirm(`You picked ${plural(picked.size, "tile")}, but ${count ? `${usual} or ${odd}` : usual} are dealt. Carry on anyway?`)) return;
  // the odd-sized hand usually moves round the table with the deal
  if (count === 1) {
    if (picked.size === odd) setup.shortSeat = setup.me;
    else {
      const next = ((setup.shortSeat ?? setup.me) + 1) % setup.players.length;
      setup.shortSeat = next === setup.me ? (next + 1) % setup.players.length : next;
    }
  }
  if (picked.has(key([setup.startValue, setup.startValue]))) return startHand(setup.me);
  renderStart();
  show("start");
};

// ------------------------------------------------------------ who started?
function handSizes() {
  const { usual, odd, count } = deal();
  const sizes = setup.players.map(() => usual);
  if (count === 1) sizes[setup.shortSeat] = odd;
  else if (count) { // several odd hands: the first seats after mine, unless mine is one of them
    const others = range(setup.players.length).filter((i) => i !== setup.me);
    others.slice(0, count - (picked.size === odd ? 1 : 0)).forEach((i) => (sizes[i] = odd));
  }
  sizes[setup.me] = picked.size;
  return sizes;
}

function renderStart() {
  const { odd, count } = deal();
  const others = range(setup.players.length).filter((i) => i !== setup.me);
  $("#start-hint").textContent = `Whoever had ${setup.startValue}|${setup.startValue}. It isn't in your tiles, so it wasn't you.`;
  $("#starters").replaceChildren(...others.map((i) => el("button", { onclick: () => startHand(i) },
    tile([setup.startValue, setup.startValue], { cls: "upright" }), setup.players[i].name)));
  $("#odd-one").replaceChildren(...(count === 1 && setup.shortSeat !== setup.me ? [
    el("p", {}, `Who was dealt ${odd} tiles?`),
    el("div", { class: "seg" }, others.map((i) => el("button", { class: i === setup.shortSeat ? "on" : "", onclick: () => { setup.shortSeat = i; renderStart(); } }, setup.players[i].name))),
  ] : []));
}

async function startHand(first) {
  saveSetup();
  const started = await send("/api/hand", {
    highest: setup.highest,
    players: setup.players.map((p) => p.name.trim()),
    my_seat: setup.me,
    start_value: setup.startValue,
    first_player: first,
    hand_sizes: handSizes(),
    my_hand: [...picked].map((k) => k.split(",").map(Number)),
    agent: advisor().choice,
  });
  if (started) show("table");
}

// --------------------------------------------------------------- the table
/** Make a change on the server and redraw the table. False (with a message) if it was refused. */
async function send(path, body = {}) {
  if (waiting) return false;
  try {
    view = await api(path, body);
  } catch (err) { toast(err.message); return false; }
  pending = null;
  showAll = false;
  renderTable();
  return true;
}
const play = (domino, line) => send("/api/play", { domino, line });
const pass = () => send("/api/pass");
async function undo() {
  if (view.moves.length) return send("/api/undo");
  await api("/api/end", {}); // nothing to take back: return to entering the hand
  openHand();
}
const roundAfter = (v) => (v + setup.highest) % (setup.highest + 1);
async function endHand() {
  if (!view.over && view.moves.length && !confirm("End this hand? It stays saved, but you can't add more moves.")) return;
  await api("/api/end", {});
  setup.startValue = roundAfter(view.start_value);
  saveSetup();
  picked = new Set(); savePicked();
  openHand();
}

const playerName = (seat) => view.players[seat];
function lineName(line, player) {
  if (line === DUMMY) return "the dummy";
  if (line === view.my_seat) return "your line";
  return line === player ? "their own line" : `${playerName(line)}'s line`;
}
const linesFor = (domino) => view.legal.filter((p) => sameTile(p.domino, domino)).map((p) => p.line);
const openValue = (line) => (line === DUMMY ? view.dummy.open : view.lines[line].open);

function chooseMine(domino) {
  const lines = linesFor(domino);
  if (lines.length === 1) return play(domino, lines[0]);
  pending = pending && sameTile(pending, domino) ? null : domino;
  renderTable();
}

let drawnAt = 0;
// the table redraws at once, so the second half of a double click would land on the next player's move
$("#screen-table").addEventListener("click", (e) => {
  if (e.detail > 1 && performance.now() - drawnAt < 350) { e.stopPropagation(); e.preventDefault(); }
}, true);

function renderTable() {
  drawnAt = performance.now();
  renderBanner();
  renderAction();
  renderLines();
  renderMyHand();
  $("#move-count").textContent = view.moves.length;
  $("#log").replaceChildren(...view.moves.slice().reverse().map((m) => el("li", {}, el("b", {}, playerName(m.player)), " ",
    m.domino ? ["played", tile(highFirst(m.domino), { cls: "small" }), `on ${lineName(m.line, m.player)}`] : "passed")));
  $("#saved-to").textContent = `Advisor: ${view.agent}. Saved to ${view.saved_to}`;
}

function renderBanner() {
  const v = view;
  const last = v.moves[v.moves.length - 1];
  const lastMove = last ? `${last.player === v.my_seat ? "You" : playerName(last.player)} ${last.domino ? `played ${name(last.domino)}` : "passed"}` : "";
  const who = v.my_turn ? "You" : playerName(v.current_player);
  const [cls, title, note] = v.over
    ? ["over", v.end_reason === "out" ? `${v.hand_sizes[v.my_seat] === 0 ? "You" : playerName(v.hand_sizes.indexOf(0))} went out` : "Blocked: nobody can play",
       v.my_pips ? `You're left with ${plural(v.my_pips, "pip")}` : "You have nothing left"]
    : [v.my_turn ? "mine" : "", v.goes_again ? (v.my_turn ? "Go again" : `${who} goes again`) : (v.my_turn ? "Your turn" : `${who}'s turn`), lastMove];
  $("#turn-banner").className = `banner ${cls}`;
  // everyone in playing order, so it's clear who's next
  $("#turn-banner").replaceChildren(el("div", {}, title, note && el("small", {}, note)),
    v.over ? "" : el("div", { class: "order" }, v.players.map((p, i) => el("span", { class: i === v.current_player ? "now" : "" }, i === v.my_seat ? "You" : p))));
}

function renderAction() {
  const v = view;
  $("#action").replaceChildren(...(v.over
    ? [el("button", { class: "primary wide go", onclick: endHand }, `Next hand: ${roundAfter(v.start_value)}|${roundAfter(v.start_value)}`)]
    : v.my_turn ? mySuggestions() : theirPlays()));
}

function mySuggestions() {
  const v = view;
  if (!v.advice.length) return [el("p", {}, "Nothing you have fits, so you pass and your line opens to everyone."), el("button", { class: "primary wide go", onclick: pass }, "Pass")];
  const [best, ...others] = v.advice;
  const number = (x) => (x == null ? "∞" : x.toFixed(Math.abs(x) < 100 ? 1 : 0));
  const worse = (x) => (x == null || best.value == null ? number(x) : `${x < best.value ? "−" : "+"}${number(Math.abs(x - best.value))}`);
  const laid = (o) => touching(o.domino, openValue(o.line));
  const shown = showAll ? others : others.slice(0, 4);
  return [
    pending && el("div", { class: "choices" }, el("p", {}, `Play ${name(pending)} on`),
      linesFor(pending).map((line) => el("button", { class: "primary", onclick: () => play(pending, line) }, lineName(line)))),
    el("button", { class: "best go", onclick: () => play(best.domino, best.line) },
      tile(laid(best), { cls: "huge" }),
      el("span", {}, el("small", {}, "Best play"), el("b", {}, name(best.domino)), `on ${lineName(best.line)}`),
      el("span", { class: "val" }, number(best.value), el("small", {}, v.value_label))),
    others.length > 0 && el("div", { class: "alts" }, shown.map((o) => el("button", { onclick: () => play(o.domino, o.line) },
      tile(laid(o)), el("span", {}, lineName(o.line)), el("span", { class: "val" }, worse(o.value))))),
    others.length > shown.length && el("button", { class: "link", onclick: () => { showAll = true; renderAction(); } }, `Show all ${v.advice.length} plays`),
  ].filter(Boolean);
}

/** What the player whose turn it is could have played: one tap per tile and line. */
function theirPlays() {
  const v = view;
  const who = playerName(v.current_player);
  const lines = v.open_lines.map((o) => o.line).sort((a, b) => (b === v.current_player) - (a === v.current_player) || a - b);
  const groups = lines.map((line) => {
    const plays = v.legal.filter((p) => p.line === line).sort((x, y) => x.ruled_out - y.ruled_out || touching(y.domino, openValue(line))[1] - touching(x.domino, openValue(line))[1]);
    return el("div", { class: "group" }, el("h3", {}, line === v.current_player ? "Own line" : line === DUMMY ? "Dummy" : lineName(line), half(openValue(line))),
      plays.length ? el("div", { class: "options" }, plays.map((p) => tile(touching(p.domino, openValue(line)), {
        cls: classes("upright", p.ruled_out && "unlikely"), onclick: () => play(p.domino, line),
        title: name(p.domino) + (p.ruled_out ? `: unlikely, ${who} passed when it would have fitted` : ""),
      }))) : el("p", { class: "hint" }, "Every tile that fits is played or yours"));
  });
  const stuck = !v.legal.some((p) => !p.ruled_out);
  return [
    el("div", { class: "ask" }, el("h2", {}, stuck ? `${who} should have to pass` : `What did ${who} play?`),
      el("button", { class: classes("pass", stuck && "primary go"), onclick: pass, title: "P" }, "Passed")),
    ...groups,
  ];
}

function renderLines() {
  const v = view;
  const best = v.my_turn && v.advice.length ? v.advice[0] : null;
  const targets = pending ? linesFor(pending) : [];
  const last = v.moves.length ? v.moves[v.moves.length - 1] : null;
  const row = (line, title, tiles, { open, ...rest }) => {
    const offered = best && best.line === line && !pending;
    return el("div", { class: classes("line", rest.cls, targets.includes(line) && "target"), onclick: targets.includes(line) ? () => play(pending, line) : null },
      el("div", { class: "who" }, title, rest.info),
      el("div", { class: "chain" },
        tile([v.start_value, v.start_value], { cls: "root upright" }),
        tiles.map((t, i) => tile(t, { cls: classes(t[0] === t[1] && "upright", last && last.line === line && last.domino && i === tiles.length - 1 && "new") })),
        offered && tile(touching(best.domino, open), { cls: classes("ghost", best.domino[0] === best.domino[1] && "upright"), onclick: () => play(best.domino, line), title: `Play ${name(best.domino)} here` })),
      el("div", { class: "end", role: "img", "aria-label": String(open), title: `Open end: ${open}` }, half(open)));
  };
  $("#lines").replaceChildren(
    ...v.lines.map((l) => row(l.seat, el("b", {}, l.seat === v.my_seat ? "You" : playerName(l.seat)), l.tiles, {
      open: l.open,
      cls: classes(l.seat === v.current_player && "current", !(l.penny_up || l.seat === v.current_player) && "closed"),
      info: el("div", {}, el("button", { class: "count", onclick: openCounts, title: "Tiles left: tap to correct" }, plural(v.hand_sizes[l.seat], "tile")),
        l.penny_up && el("span", { class: "badge", title: "Penny up: anyone can play here" }, "open")),
    })),
    row(DUMMY, el("b", {}, "Dummy"), v.dummy.tiles, {
      open: v.dummy.open, cls: v.dummy.playable ? "" : "closed",
      info: el("div", {}, v.dummy.playable ? el("span", { class: "badge" }, "open") : el("small", {}, "not open yet")),
    }));
  for (const chain of document.querySelectorAll(".chain")) chain.scrollLeft = chain.scrollWidth;
}

function renderMyHand() {
  const v = view;
  const legal = new Set(v.my_turn ? v.legal.map((p) => key(p.domino)) : []);
  const mine = (t, cls) => {
    const fits = legal.has(key(t));
    return tile(t, { cls: classes(cls, fits && "fits", pending && sameTile(pending, t) && "sel"), ...(fits && { onclick: () => chooseMine(t) }) });
  };
  const run = new Set(v.my_run.map(key));
  const rest = v.my_hand.filter((t) => !run.has(key(t))).map(highFirst).sort(byHigh);
  $("#my-hand").replaceChildren(
    el("div", { class: "ask" }, el("h3", {}, "My tiles ", el("span", { class: "muted" }, `${v.my_hand.length} left, ${plural(v.my_pips, "pip")}`)),
      el("button", { class: "link", onclick: () => {
        fixing = true;
        setup.startValue = v.start_value;
        picked = dealtToMe();
        renderHand();
        show("hand");
      } }, "Fix my tiles")),
    v.my_run.length ? el("div", { class: "run" }, el("small", {}, "A good run for your line"),
      el("div", { class: "row" }, v.my_run.map((t) => mine(t, t[0] === t[1] ? "upright" : "")))) : "",
    rest.length ? el("div", { class: "run" }, v.my_run.length ? el("small", {}, "The rest") : null, el("div", { class: "row spaced" }, rest.map((t) => mine(t)))) : "");
}

// a player's tile count is off: set what they really have left
function openCounts(e) {
  e.stopPropagation();
  const left = view.hand_sizes.slice();
  const draw = () => $("#count-rows").replaceChildren(...left.map((n, i) => i === view.my_seat ? "" : el("div", { class: "count-row" }, el("span", {}, playerName(i)),
    el("button", { type: "button", disabled: n <= 1, onclick: () => { left[i] -= 1; draw(); }, "aria-label": `One fewer for ${playerName(i)}` }, "−"),
    el("b", {}, String(n)),
    el("button", { type: "button", onclick: () => { left[i] += 1; draw(); }, "aria-label": `One more for ${playerName(i)}` }, "+"))));
  draw();
  const dialog = $("#counts");
  dialog.returnValue = "";
  dialog.onclose = () => { if (dialog.returnValue === "save") send("/api/correct", { tiles_left: left }); };
  dialog.showModal();
}

// ---------------------------------------------------------------- keyboard
// Enter: the main button. On the table, P: pass, U: undo.
document.addEventListener("click", (e) => { if (e.detail) document.activeElement.closest?.("button")?.blur(); }); // so that Enter doesn't repeat a clicked button
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || document.activeElement !== document.body || waiting) return;
  const screen = document.querySelector(".screen:not([hidden])");
  const onTable = screen.id === "screen-table";
  const button = e.key === "Enter" ? screen.querySelector(".go") : onTable && e.key.toLowerCase() === "p" ? screen.querySelector(".pass") : null;
  if (button) { e.preventDefault(); button.click(); }
  else if (onTable && e.key.toLowerCase() === "u") undo();
});

// ------------------------------------------------------------------ boot
(async function boot() {
  applyColors();
  try {
    config = await api("/api/config");
    view = await api("/api/state");
  } catch (err) { return toast(`Can't reach the server: ${err.message}`); }
  if (view.active) { renderTable(); show("table"); }
  else if (firstVisit) openPlayers();
  else openHand();
})();
