"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  title: $("article-title"),
  prevVersion: $("prev-version"),
  prevText: $("prev-text"),
  curVersion: $("cur-version"),
  curText: $("cur-text"),
  replies: $("replies"),
  replyTpl: $("reply-tpl"),
  checkBtn: $("check-btn"),
  resetBtn: $("reset-btn"),
  addBtn: $("add-reply-btn"),
  status: $("status"),
  resultsPanel: $("results-panel"),
  results: $("results"),
  summary: $("summary"),
  stale: $("stale"),
  checker: $("checker"),
  checkerNote: $("checker-note"),
};

const VERDICTS = {
  supported: "Supported",
  contradicted: "Contradicted",
  not_addressed: "Not addressed",
  conflicting: "Conflicting",
  depends_on_audience: "Depends on role/plan",
};
const ISSUES = {
  wrong_version: "is from the wrong article version",
  not_retrieved: "wasn't among the passages the model was shown",
  unknown_id: "doesn't exist",
};

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch { /* storage unavailable: not needed to work */ }
  return null;
}

let replyCounter = 0;

function addReply(text = "", id = null) {
  const node = els.replyTpl.content.firstElementChild.cloneNode(true);
  node.dataset.id = id || `reply-${++replyCounter}`;
  const area = node.querySelector("textarea");
  area.value = text;
  node.querySelector(".remove").addEventListener("click", () => { node.remove(); markStale(); });
  els.replies.appendChild(node);
  return area;
}

async function loadSample() {
  setStatus("Loading sample…");
  const res = await fetch("/api/sample");
  const data = await res.json();
  els.title.textContent = data.article_title;
  els.prevVersion.value = data.previous.version;
  els.prevText.value = data.previous.text;
  els.curVersion.value = data.current.version;
  els.curText.value = data.current.text;
  els.replies.replaceChildren();
  replyCounter = 0;
  data.replies.forEach((r) => { addReply(r.text, r.id); replyCounter++; });
  els.resultsPanel.hidden = true;
  setStatus("");
}

async function loadConfig() {
  const res = await fetch("/api/config");
  const cfg = await res.json();
  const remembered = store("checker");
  els.checker.replaceChildren(...cfg.checkers.map((c) => {
    const opt = h("option", { value: c.id, disabled: !c.available },
      c.available ? `${c.label} · ${c.detail}` : `${c.label} (off)`);
    if (!c.available && c.reason) opt.title = c.reason;
    return opt;
  }));
  const usable = cfg.checkers.filter((c) => c.available).map((c) => c.id);
  els.checker.value = usable.includes(remembered) ? remembered : cfg.default;
  const ai = cfg.checkers.find((c) => c.id === "ai");
  updateCheckerNote(ai);
  els.checker.addEventListener("change", () => { store("checker", els.checker.value); updateCheckerNote(ai); markStale(); });
}

function updateCheckerNote(ai) {
  let text = "";
  if (ai && !ai.available) text = ai.reason;
  else if (els.checker.value === "ai") text = `AI check sends the article passages and each reply to ${ai.detail}; each check is a billed API call.`;
  els.checkerNote.textContent = text;
  els.checkerNote.hidden = !text;
}

function collectInput() {
  return {
    checker: els.checker.value,
    previous: { version: els.prevVersion.value.trim() || "Previous", text: els.prevText.value },
    current: { version: els.curVersion.value.trim() || "Current", text: els.curText.value },
    replies: [...els.replies.children].map((li) => ({
      id: li.dataset.id,
      text: li.querySelector("textarea").value,
    })),
  };
}

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

function markStale() {
  if (!els.resultsPanel.hidden) els.stale.hidden = false;
}

async function checkReplies() {
  els.checkBtn.disabled = true;
  setStatus(els.checker.value === "ai" ? "Checking with the model… (a few seconds per reply)" : "Checking…");
  try {
    const res = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectInput()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Server returned ${res.status}`);
    renderResults(data.results);
    setStatus("");
  } catch (err) {
    setStatus(`Check failed: ${err.message}`, true);
  } finally {
    els.checkBtn.disabled = false;
  }
}

// Build an element; children may be strings or nodes.
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("data-")) el.setAttribute(k, v);
    else el[k] = v;
  }
  for (const c of children.flat()) if (c != null) el.append(c);
  return el;
}

// Return a node for `text` with the first case-insensitive match of `needle` wrapped in <mark>.
function highlighted(text, needle) {
  const frag = document.createDocumentFragment();
  const i = needle ? text.toLowerCase().indexOf(needle.toLowerCase()) : -1;
  if (i < 0) { frag.append(text); return frag; }
  frag.append(text.slice(0, i), h("mark", {}, text.slice(i, i + needle.length)), text.slice(i + needle.length));
  return frag;
}

function quote(passage, cls, needle) {
  return h("blockquote", { class: `quote ${cls}` }, highlighted(passage.text, needle));
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = h("textarea", { value: text });
    ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.append(ta); ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}

function citedQuote(p, cls) {
  return h("div", { class: "cited" },
    h("div", { class: "field-label" }, h("span", { class: "pid" }, p.id), ` ${cls === "previous" ? "Previous" : "Current"} · ${p.version}`),
    h("blockquote", { class: `quote ${cls}` }, p.text));
}

function renderClaims(r) {
  const d = r.details;
  const list = h("ol", { class: "claims" }, d.claims.map((c) => {
    const quotes = [];
    if (c.previous.length || c.current.length) {
      quotes.push(h("div", { class: "passages" },
        h("div", {}, c.previous.length ? c.previous.map((p) => citedQuote(p, "previous"))
          : h("div", { class: "field-label muted" }, "No previous passage cited")),
        h("div", {}, c.current.length ? c.current.map((p) => citedQuote(p, "current"))
          : h("div", { class: "field-label muted" }, "No current passage cited")),
      ));
    }
    return h("li", { class: "claim" },
      h("div", { class: "claim-head" },
        h("span", { class: `verdict v-${c.verdict}` }, VERDICTS[c.verdict] || c.verdict),
        h("span", { class: "claim-text" }, c.claim)),
      h("div", { class: "claim-meta" },
        "Reply says it applies to: ", h("b", {}, c.applies_to),
        " · Article says: ", h("b", {}, c.article_audience),
        c.changed_from_previous ? h("span", { class: "changed" }, "changed since previous version") : null),
      c.reason ? h("p", { class: "claim-reason" }, c.reason) : null,
      c.note ? h("p", { class: "claim-note" }, c.note) : null,
      quotes);
  }));
  const extras = [];
  if (d.citation_issues && d.citation_issues.length) {
    extras.push(h("ul", { class: "issues" }, d.citation_issues.map((i) =>
      h("li", {}, `Claim ${i.claim + 1}: the model cited ${i.id}, which ${ISSUES[i.problem] || i.problem}. It was ignored.`))));
  }
  if (d.suggestion_withheld) {
    extras.push(h("p", { class: "claim-note" },
      "The model proposed a rewrite, but it isn't offered because not every claim is confirmed or correctable from the article."));
  }
  const served = d.served_by && d.served_by !== d.model ? ` (answered by ${d.served_by})` : "";
  return [h("div", { class: "field-label" }, `Claims checked by ${d.model}${served}`), list, ...extras];
}

function renderResult(r) {
  const change = (r.details && r.details.changes && r.details.changes[0]) || null;
  const closest = r.details && r.details.passage_role === "closest";
  const isAI = r.details && Array.isArray(r.details.claims);
  const body = h("div", { class: "result-body" }, h("p", { class: "explanation" }, r.explanation));

  if (isAI) {
    if (r.details.claims.length) body.append(...renderClaims(r));
  } else if (r.previous_passage && r.current_passage) {
    body.append(h("div", { class: "passages" },
      h("div", {},
        h("div", { class: "field-label" }, `Previous passage · ${r.previous_passage.version}`),
        quote(r.previous_passage, "previous", change && change.old_path)),
      h("div", {},
        h("div", { class: "field-label" }, `${closest ? "Closest current passage" : "Current passage"} · ${r.current_passage.version}`),
        quote(r.current_passage, "current", change && change.new_path)),
    ));
  } else if (r.current_passage) {
    body.append(
      h("div", { class: "field-label" }, `${closest ? "Closest current passage" : "Current passage"} · ${r.current_passage.version}`),
      quote(r.current_passage, "current"),
    );
  }

  if (r.suggestion) {
    const btn = h("button", { type: "button", class: "copy-btn" }, "Copy suggestion");
    btn.addEventListener("click", async () => {
      const ok = await copyText(r.suggestion);
      btn.textContent = ok ? "Copied ✓" : "Copy failed";
      btn.classList.toggle("copied", ok);
      setTimeout(() => { btn.textContent = "Copy suggestion"; btn.classList.remove("copied"); }, 2000);
    });
    body.append(
      h("div", { class: "field-label" }, "Suggested reply"),
      h("div", { class: "suggestion" },
        h("blockquote", { class: "quote", "data-role": "suggestion" }, highlighted(r.suggestion, change && change.new_path)),
        btn),
    );
  }

  return h("details", { class: "result", "data-reply-id": r.reply_id, "data-status": r.status },
    h("summary", {},
      h("span", { class: `badge ${r.status}` }, r.label),
      h("span", { class: "reply-text", title: r.reply_text }, r.reply_text),
      h("span", { class: "source" }, r.source),
    ),
    body,
  );
}

function renderResults(results) {
  els.results.replaceChildren(...results.map(renderResult));
  const counts = results.reduce((acc, r) => { acc[r.label] = (acc[r.label] || 0) + 1; return acc; }, {});
  els.summary.textContent = results.length
    ? `${results.length} checked · ` + Object.entries(counts).map(([k, v]) => `${v} ${k.toLowerCase()}`).join(" · ")
    : "No replies to check.";
  els.resultsPanel.hidden = false;
  els.stale.hidden = true;
}

els.checkBtn.addEventListener("click", checkReplies);
els.resetBtn.addEventListener("click", loadSample);
els.addBtn.addEventListener("click", () => { addReply().focus(); markStale(); });
document.querySelector("main").addEventListener("input", markStale);

loadConfig().catch((err) => setStatus(`Could not load checker settings: ${err.message}`, true));
loadSample().catch((err) => setStatus(`Could not load sample: ${err.message}`, true));
