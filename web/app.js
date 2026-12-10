// Browser inference for the two PyTorch models. Mirrors src/text.py and src/models.py exactly.
const D = "model_data/";
const $ = (id) => document.getElementById(id);
let M = {}, stoi = {}, maxLen = 32, examples = [];

// ---------- tokenizer (identical to text.py) ----------
function tokenize(t) {
  const c = String(t).toLowerCase().replace(/[\u2019\u2018]/g, "'").replace(/[^a-z0-9'\s]/g, " ").replace(/\s+/g, " ").trim();
  return c ? c.split(" ") : [];
}
function encode(text) {
  const ids = tokenize(text).slice(0, maxLen).map((w) => (w in stoi ? stoi[w] : 1));
  return ids.length ? ids : [1];
}

// ---------- model loading ----------
function view(buf, man, key) {
  const t = man.tensors[key], n = t.shape.reduce((a, b) => a * b, 1);
  return new Float32Array(buf, t.offset * 4, n);
}
async function loadModel(name, man, E, H) {
  const buf = await (await fetch(D + man.models[name].file)).arrayBuffer();
  const m = man.models[name], g = (k) => view(buf, m, k);
  return { name, E, H, emb: g("emb.weight"), wih: g("rnn.weight_ih_l0"), whh: g("rnn.weight_hh_l0"),
           bih: g("rnn.bias_ih_l0"), bhh: g("rnn.bias_hh_l0"), fcw: g("fc.weight"), fcb: g("fc.bias")[0] };
}

// ---------- forward passes ----------
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
function head(m, h) { let s = m.fcb; for (let j = 0; j < m.H; j++) s += m.fcw[j] * h[j]; return sigmoid(s); }

function runRNN(m, ids) {            // h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)
  const { E, H } = m; let h = new Float32Array(H);
  for (const id of ids) {
    const o = id * E, nh = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      let s = m.bih[j] + m.bhh[j];
      for (let k = 0; k < E; k++) s += m.wih[j * E + k] * m.emb[o + k];
      for (let k = 0; k < H; k++) s += m.whh[j * H + k] * h[k];
      nh[j] = Math.tanh(s);
    }
    h = nh;
  }
  return head(m, h);
}
function runLSTM(m, ids) {           // PyTorch gate order: input, forget, cell(g), output
  const { E, H } = m; let h = new Float32Array(H), c = new Float32Array(H);
  for (const id of ids) {
    const o = id * E, g = new Float32Array(4 * H);
    for (let r = 0; r < 4 * H; r++) {
      let s = m.bih[r] + m.bhh[r];
      for (let k = 0; k < E; k++) s += m.wih[r * E + k] * m.emb[o + k];
      for (let k = 0; k < H; k++) s += m.whh[r * H + k] * h[k];
      g[r] = s;
    }
    const nh = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      const i = sigmoid(g[j]), f = sigmoid(g[H + j]), gg = Math.tanh(g[2 * H + j]), oo = sigmoid(g[3 * H + j]);
      c[j] = f * c[j] + i * gg; nh[j] = oo * Math.tanh(c[j]);
    }
    h = nh;
  }
  return head(m, h);
}
const predict = (text) => { const ids = encode(text); return { rnn: runRNN(M.rnn, ids), lstm: runLSTM(M.lstm, ids) }; };

// ---------- UI ----------
function card(el, title, color, p) {
  const s = p >= 0.5;
  el.innerHTML = `<h3>${title}</h3><div class="verdict">${s ? "Sarcastic" : "Genuine"}</div>
    <div class="muted">P(sarcastic) = ${(p * 100).toFixed(1)}%</div>
    <div class="bar"><div style="width:${(p * 100).toFixed(1)}%;background:${color}"></div></div>`;
}
function compare() {
  const text = $("input").value.trim(); if (!text || !M.lstm) return;
  const p = predict(text); $("result").hidden = false;
  card($("card-rnn"), "Basic RNN", "var(--rnn)", p.rnn); card($("card-lstm"), "LSTM", "var(--lstm)", p.lstm);
}
function setText(t) { $("input").value = t; compare(); window.scrollTo({ top: 0, behavior: "smooth" }); }

function renderExamples(cat) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("on", b.dataset.c === cat));
  const rows = examples.filter((e) => e.category === cat);
  const mark = (p, y) => `<span class="${(p >= .5) === !!y ? "ok" : "bad"}">${p >= .5 ? "sarcastic" : "genuine"} (${(p * 100).toFixed(0)}%)</span>`;
  $("examples").innerHTML = `<tr><th>Headline</th><th>True</th><th>RNN</th><th>LSTM</th></tr>` +
    rows.map((e, i) => `<tr data-i="${i}"><td>${e.headline.replace(/</g, "&lt;")}</td><td>${e.label ? "sarcastic" : "genuine"}</td><td>${mark(e.p_rnn, e.label)}</td><td>${mark(e.p_lstm, e.label)}</td></tr>`).join("");
  $("examples").querySelectorAll("tr[data-i]").forEach((tr) => (tr.onclick = () => setText(rows[tr.dataset.i].headline)));
}

async function init() {
  try {
    const [man, vocab, metrics, ex] = await Promise.all(["manifest", "vocab", "metrics", "web_examples"].map((f) => fetch(`${D}${f}.json`).then((r) => r.json())));
    vocab.itos.forEach((w, i) => (stoi[w] = i)); maxLen = vocab.max_len; examples = ex;
    [M.rnn, M.lstm] = await Promise.all([loadModel("rnn", man, man.emb_dim, man.hidden_dim), loadModel("lstm", man, man.emb_dim, man.hidden_dim)]);
    $("status").textContent = "Models ready (running locally in your browser).";

    const f = (x) => x.toFixed(3);
    $("testnote").textContent = `Evaluated on ${metrics.test_size} held-out headlines never used for training or model selection.`;
    $("metrics").innerHTML = `<tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Params</th><th>Best epoch</th></tr>` +
      ["rnn", "lstm"].map((n) => { const m = metrics[n]; return `<tr><td><b>${n === "rnn" ? "Basic RNN" : "LSTM"}</b></td><td>${f(m.accuracy)}</td><td>${f(m.precision)}</td><td>${f(m.recall)}</td><td>${f(m.f1)}</td><td>${m.params.toLocaleString()}</td><td>${m.best_epoch}</td></tr>`; }).join("");

    const labels = { both_correct: "Both correct", lstm_only: "Only LSTM correct", rnn_only: "Only RNN correct", both_wrong: "Both wrong" };
    $("tabs").innerHTML = Object.entries(labels).map(([c, l]) => `<button class="tab" data-c="${c}">${l}</button>`).join("");
    $("tabs").querySelectorAll(".tab").forEach((b) => (b.onclick = () => renderExamples(b.dataset.c)));
    renderExamples("both_correct");
    const pick = []; for (const c of Object.keys(labels)) pick.push(...examples.filter((e) => e.category === c).slice(0, 2));
    $("chips").innerHTML = pick.map((e, i) => `<button class="chip" data-i="${i}">${e.headline.length > 60 ? e.headline.slice(0, 57) + "…" : e.headline}</button>`).join("");
    $("chips").querySelectorAll(".chip").forEach((b) => (b.onclick = () => setText(pick[b.dataset.i].headline)));
  } catch (err) {
    $("status").textContent = "Could not load model files. Run src/export_web.py first (see README).";
    console.error(err);
  }
}
$("go").onclick = compare;
$("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); compare(); } });
init();
