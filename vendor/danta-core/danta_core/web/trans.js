"use strict";
// 页面只有这一份状态：当前视图、当前书、书的详情缓存、各 tab 的临时筛选。
const S = { view: "list", bookId: 0, book: null, chapters: [], tab: "outline",
            day: 30, seg: { status: "", risk: "", chapter: "" }, lastExport: "",
            people: [] };

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d) => Number(n || 0).toLocaleString("zh-CN",
  { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 });
// 单段/单本成本常常只有零点几厘，按两位小数显示会全是 0.00
const money = (n) => Number(n || 0).toLocaleString("zh-CN",
  { minimumFractionDigits: 2, maximumFractionDigits: Number(n || 0) < 0.01 ? 4 : 2 });
const pill = (name, value) => `<span class="pill">${esc(name)} <b>${esc(value)}</b></span>`;
const tag = (text, cls) => `<span class="tag ${cls || ""}">${esc(text)}</span>`;

const STATUS = { draft: "草稿", trial: "试译", live: "生产中", done: "已完成", archived: "归档" };
const STATUS_CLASS = { draft: "", trial: "warn", live: "good", done: "good", archived: "" };
const SEG_STATUS = { pool: "待办", claimed: "认领", returned: "退回", accepted: "采纳",
                     escalated: "升级", frozen: "冻结", skipped: "跳过" };
const SEG_CLASS = { pool: "", claimed: "accent", returned: "warn", accepted: "good",
                    escalated: "bad", frozen: "", skipped: "" };
const PROFILE = { rigorous: "严谨", popular: "通俗", author: "作者原味" };
const ACTION = { translate: "翻译", skip: "跳过", merge: "合并" };
const CHECK_ORDER = ["term", "number", "coverage", "name", "leftover"];

// ---------------------------------------------------------------- 基础件

let busyN = 0;
function busy(on) {
  busyN = Math.max(0, busyN + (on ? 1 : -1));
  $("#busy").hidden = busyN === 0;
}

let flashTimer = 0;
function flash(text, kind) {
  $("#flash").innerHTML = `<div class="msg ${kind || ""}">${esc(text)}</div>`;
  clearTimeout(flashTimer);
  if (kind !== "bad") flashTimer = setTimeout(() => { $("#flash").innerHTML = ""; }, 6000);
}

// 所有请求一个口子：JSON 编码、{ok:false,error} 解包、加载态、错误横幅。
async function api(path, opts) {
  opts = opts || {};
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.body !== undefined) {
    init.headers["content-type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  busy(true);
  try {
    const res = await fetch("/api/trans" + path, init);
    let data = null;
    try { data = await res.json(); } catch (e) { /* 非 JSON 错误体 */ }
    if (!res.ok || !data || data.ok === false) {
      throw new Error((data && (data.error || data.detail)) || `HTTP ${res.status} ${res.statusText}`);
    }
    return data;
  } finally {
    busy(false);
  }
}

function statusTag(status) {
  return tag(STATUS[status] || status || "草稿", STATUS_CLASS[status] || "");
}
function segStatusTag(seg) {
  return tag(SEG_STATUS[seg.status] || seg.status, SEG_CLASS[seg.status] || "");
}
function segLabel(seg) {
  return `<b class="mono">【P${seg.chapter_idx}-${seg.idx}】</b>`;
}
function marks(checks) {
  if (!checks || !checks.length) return '<span class="muted small">无检测</span>';
  const ordered = CHECK_ORDER.map((k) => checks.find((c) => c.kind === k)).filter(Boolean);
  return `<span class="marks">${ordered.map((c) => {
    const cls = c.ok === true ? "good" : c.ok === false ? "bad" : "dim";
    const sym = c.ok === true ? "✓" : c.ok === false ? "✗" : "?";
    const why = c.label + (c.detail ? "：" + c.detail : "") + (c.ok === null ? "（未检测）" : "");
    return `<span class="mark ${cls}" title="${esc(why)}">${sym}</span>`;
  }).join("")}</span>`;
}

// 事件委托：按钮只带 data-act，处理函数集中在 ACTS 里，重绘后不用重新绑定。
const ACTS = {};
document.addEventListener("click", (ev) => {
  const tabBtn = ev.target.closest("#tabbar [data-tab]");
  if (tabBtn) { renderTab(tabBtn.dataset.tab).catch((e) => flash(e.message, "bad")); return; }
  const el = ev.target.closest("[data-act]");
  if (!el) return;
  const fn = ACTS[el.dataset.act];
  if (!fn) return;
  ev.preventDefault();
  Promise.resolve(fn(el, ev)).catch((err) => flash(err.message || String(err), "bad"));
});
document.addEventListener("change", (ev) => {
  if (ev.target.classList && ev.target.classList.contains("ol-check")) { olSync(); return; }
  if (ev.target.id === "ol-batch-action") {
    const merge = $("#ol-batch-merge");
    if (merge) merge.disabled = ev.target.value !== "merge";
    return;
  }
  const el = ev.target.closest("[data-filter]");
  if (!el) return;
  S.seg[el.dataset.filter] = el.value;
  renderTab("segs").catch((err) => flash(err.message, "bad"));
});

// ---------------------------------------------------------------- 人 / 负责人

// 群成员没法从 QQ API 枚举，候选人 = 机器人见过的人 ∪ 名单里的人，外加手填 openid 兜底。
async function loadPeople() {
  const data = await api("/people");
  S.people = data.people || [];
  fillOwnerSelects();
}

function ownerOptions(selected) {
  const current = String(selected || "").toLowerCase();
  const known = S.people.some((p) => p.openid === current);
  const rows = S.people.map((p) => `<option value="${esc(p.openid)}"${p.openid === current ? " selected" : ""}>${esc(p.name)}（${esc(p.openid.slice(0, 6))}…）</option>`);
  if (current && !known) rows.unshift(`<option value="${esc(current)}" selected>${esc(current)}（不在名单）</option>`);
  return `<option value=""${current ? "" : " selected"}>— 未指定 —</option>` + rows.join("") +
         `<option value="__manual">手填 openid…</option>`;
}

function fillOwnerSelects() {
  const imp = $("#imp-owner");
  if (imp) {
    const keep = imp.value;
    imp.innerHTML = ownerOptions(keep === "__manual" ? "" : keep);
    if (keep === "__manual") imp.value = "__manual";
  }
  const book = (S.book && S.book.book) || null;
  const sel = $("#owner-sel");
  if (sel && book) {
    const keep = sel.value;
    sel.innerHTML = ownerOptions(keep || book.owner_openid || "");
  }
}

function askManualOpenid() {
  const raw = window.prompt("粘贴 QQ 成员的 openid（32 位十六进制）");
  if (raw == null) return "";
  const clean = String(raw).trim().toLowerCase();
  if (!/^[0-9a-f]{32}$/.test(clean)) { flash("openid 要是 32 位十六进制", "bad"); return ""; }
  return clean;
}

async function saveOwner(openid) {
  const data = await api(`/book/${S.bookId}/owner`, { method: "POST", body: { openid } });
  await refreshBook();
  renderTab(S.tab).catch((err) => flash(err.message || String(err), "bad"));
  flash(data.message || "负责人已更新", "good");
}

async function loadBooks() {
  const data = await api("/books");
  $("#nbooks").textContent = data.books.length;
  $("#costtoday").textContent = money(data.cost_today);
  $("#costcap").textContent = "/ 日上限 " + fmt(data.daily_cost_cny, 2);
  $("#books").innerHTML = data.books.map(bookCard).join("");
  $("#books-empty").hidden = data.books.length > 0;
  S.view = "list";
  $("#listview").hidden = false;
  $("#bookview").hidden = true;
}

function bookCard(b) {
  const st = b.segment_stats || {};
  const total = st.total || 0;
  const bits = [`已采纳 ${st.accepted || 0}`];
  if (st.escalated) bits.push(`升级 ${st.escalated}`);
  if (st.returned) bits.push(`退回 ${st.returned}`);
  return `<div class="bookcard" data-act="open" data-id="${b.id}">
    <div class="spread"><b>${esc(b.title || "未命名")}</b>${statusTag(b.status)}</div>
    <div class="kv">
      <span class="k">读者档位</span><span>${esc(PROFILE[b.reader_profile] || b.reader_profile || "")}</span>
      <span class="k">章节</span><span>${b.chapter_total} 章</span>
      <span class="k">段</span><span>${total} 段 · ${bits.join(" · ")}</span>
      <span class="k">成本</span><span>${money(b.cost)} 元</span>
      <span class="k">更新</span><span class="muted small">${esc(b.updated_at || "")}</span>
    </div>
  </div>`;
}

ACTS.open = (el) => openBook(Number(el.dataset.id));

async function openBook(id) {
  const data = await api(`/book/${id}`);
  S.bookId = id;
  S.book = data;
  S.chapters = data.chapters || [];
  S.view = "book";
  S.tab = "outline";
  $("#listview").hidden = true;
  $("#bookview").hidden = false;
  renderBookHeader();
  await renderTab("outline");
}

async function refreshBook() {
  const data = await api(`/book/${S.bookId}`);
  S.book = data;
  S.chapters = data.chapters || [];
  renderBookHeader();
}

function renderBookHeader() {
  const all = S.book || {};
  const book = all.book || {};
  const st = all.stats || {};
  $("#btitle").textContent = book.title || "未命名";
  $("#bstatus").innerHTML = statusTag(book.status);
  const trial = all.trial;
  $("#bmeta").innerHTML = [
    pill("档位", PROFILE[book.reader_profile] || book.reader_profile || "-"),
    pill("章节", `${S.chapters.length}`),
    pill("段", `${st.total || 0}`),
    pill("采纳", `${st.accepted || 0}`),
    pill("升级", `${st.escalated || 0}`),
    pill("成本", `${money(all.cost)} 元`),
    trial ? tag(`上次试译${trial.verdict === "ok" ? "通过" : "驳回"}`,
                trial.verdict === "ok" ? "good" : "bad") : "",
  ].join(" ");
  const owner = book.owner_openid || "";
  $("#bowner").innerHTML = `<span class="muted">负责人</span>
    <select id="owner-sel" style="min-width:190px">${ownerOptions(owner)}</select>
    <span class="muted small">${owner
      ? `判决人：${esc(book.owner_name || owner)}。群里的 裁 / 重译 / 存案例 / 放行 只认这个人；换人不动已落库的历史判决。`
      : `未指定：起试译前必须选一个——没有负责人，升级段在群里没人能裁定。`}</span>`;
  const sel = $("#owner-sel");
  sel.addEventListener("change", async () => {
    try {
      let target = sel.value;
      if (target === "__manual") {
        target = askManualOpenid();
        if (!target) { fillOwnerSelects(); return; }
      }
      sel.disabled = true;
      await saveOwner(target);
    } catch (err) {
      flash(err.message || String(err), "bad");
    } finally {
      sel.disabled = false;
    }
  });
}

// ---------------------------------------------------------------- tab 分发

async function renderTab(name) {
  S.tab = name;
  $$("#tabbar .tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  const body = $("#tabbody");
  body.innerHTML = '<div class="empty">加载中…</div>';
  try {
    if (name === "outline") body.innerHTML = renderOutline();
    else if (name === "terms") await renderTerms(body);
    else if (name === "trial") await renderTrial(body);
    else if (name === "segs") await renderSegs(body);
    else if (name === "metrics") await renderMetrics(body);
    else if (name === "export") body.innerHTML = renderExport();
  } catch (err) {
    body.innerHTML = `<div class="box bad">${esc(err.message || String(err))}</div>`;
  }
}

// ---------------------------------------------------------------- 目录

function renderOutline() {
  const book = (S.book && S.book.book) || {};
  const rows = S.chapters.map((ch) => `<tr data-idx="${ch.idx}">
    <td class="nowrap"><input type="checkbox" class="ol-check"></td>
    <td class="mono">${ch.idx}</td>
    <td><input class="ol-title" value="${esc(ch.title)}" style="width:100%"></td>
    <td><select class="ol-action">${Object.entries(ACTION).map(([k, v]) =>
      `<option value="${k}"${ch.action === k ? " selected" : ""}>${v}</option>`).join("")}</select></td>
    <td><input class="ol-merge" type="number" min="0" value="${ch.merge_into || 0}" style="width:64px"></td>
    <td><select class="ol-prof">${Object.entries(PROFILE).map(([k, v]) =>
      `<option value="${k}"${(ch.reader_profile || book.reader_profile) === k ? " selected" : ""}>${v}</option>`).join("")}</select></td>
    <td class="num">${fmt(ch.chars)}</td>
    <td class="nowrap"><button class="tiny" data-act="ch-up" title="上移">↑</button><button class="tiny" data-act="ch-down" title="下移">↓</button></td>
    <td class="muted small">${esc(ch.src_head)}</td>
  </tr>`).join("");
  const chapterOptions = S.chapters.map((ch) =>
    `<option value="${ch.idx}">第 ${ch.idx} 章 · ${esc((ch.title || "").slice(0, 24))}</option>`).join("");
  return `<div class="box">
    <div class="spread">
      <div class="row"><b>目录</b><span class="muted">改完点保存；↑/↓ 调顺序；merge 的章节要填「并入」的章号。</span></div>
      <div class="row"><button class="primary" data-act="outline-save">保存目录</button></div>
    </div>
    <div class="spread" style="margin:8px 0">
      <div class="row">
        <button class="tiny" data-act="ol-toggle" id="ol-toggle">全选</button>
        <span class="muted small">已选 <span id="ol-count">0</span> 章 · 批量：</span>
        <select id="ol-batch-action">${Object.entries(ACTION).map(([k, v]) =>
          `<option value="${k}">${v}</option>`).join("")}</select>
        <select id="ol-batch-merge" disabled>${chapterOptions}</select>
        <button data-act="ol-batch">应用到选中</button>
      </div>
      <span class="muted small">批量只改表格里的值，最后仍要点「保存目录」才落库。</span>
    </div>
    <table>
      <thead><tr><th></th><th>#</th><th>标题</th><th>动作</th><th>并入</th><th>档位</th>
        <th class="num">字数</th><th></th><th>开头</th></tr></thead>
      <tbody id="outline-body">${rows || `<tr><td colspan="9" class="empty">没有章节</td></tr>`}</tbody>
    </table>
    <div class="muted small">档位实际存在书上（chapters 表没有 reader_profile 列）：整表选同一个档位才会写进书里。</div>
  </div>`;
}

function olCheckedRows() {
  return $$("#outline-body tr[data-idx]").filter((tr) => tr.querySelector(".ol-check").checked);
}

function olSync() {
  const n = olCheckedRows().length;
  const count = $("#ol-count");
  if (count) count.textContent = String(n);
  const toggle = $("#ol-toggle");
  if (toggle) toggle.textContent = n && n === $$("#outline-body tr[data-idx]").length ? "全不选" : "全选";
}

ACTS["ol-toggle"] = () => {
  const rows = $$("#outline-body tr[data-idx]");
  const allOn = rows.length > 0 && rows.every((tr) => tr.querySelector(".ol-check").checked);
  rows.forEach((tr) => { tr.querySelector(".ol-check").checked = !allOn; });
  olSync();
};

ACTS["ol-batch"] = () => {
  const rows = olCheckedRows();
  if (!rows.length) { flash("先勾选要批量改的章节", "bad"); return; }
  const action = $("#ol-batch-action").value;
  const mergeInto = Number($("#ol-batch-merge").value || 0);
  if (action === "merge" && !mergeInto) { flash("批量合并要先选「并入第几章」", "bad"); return; }
  rows.forEach((tr) => {
    tr.querySelector(".ol-action").value = action;
    tr.querySelector(".ol-merge").value = action === "merge" ? String(mergeInto) : "0";
  });
  flash(`已把 ${rows.length} 章设为「${ACTION[action] || action}」，记得点「保存目录」`, "good");
};

ACTS["ch-up"] = (el) => {
  const tr = el.closest("tr");
  if (tr.previousElementSibling) tr.parentNode.insertBefore(tr, tr.previousElementSibling);
};
ACTS["ch-down"] = (el) => {
  const tr = el.closest("tr");
  if (tr.nextElementSibling) tr.parentNode.insertBefore(tr.nextElementSibling, tr);
};

ACTS["outline-save"] = async () => {
  const rows = $$("#outline-body tr[data-idx]");
  const chapters = rows.map((tr) => ({
    idx: Number(tr.dataset.idx),
    title: tr.querySelector(".ol-title").value,
    action: tr.querySelector(".ol-action").value,
    merge_into: Number(tr.querySelector(".ol-merge").value || 0),
    reader_profile: tr.querySelector(".ol-prof").value,
  }));
  const data = await api(`/book/${S.bookId}/outline`, {
    method: "POST", body: { chapters, order: chapters.map((c) => c.idx) },
  });
  await refreshBook();
  await renderTab("outline");   // 重排后 # 列要按新 idx 重画，不能留着拖动过的 DOM 顺序
  flash(`${data.message}（改了 ${data.changed} 章）${data.note ? " · " + data.note : ""}`,
        data.note ? "warn" : "good");
};

// ---------------------------------------------------------------- 术语

async function renderTerms(body) {
  const data = await api(`/book/${S.bookId}/terms`);
  const counts = data.counts || {};
  body.innerHTML = `<div class="box">
    <div class="spread">
      <div class="row"><b>术语</b>
        ${pill("待审", counts.pending || 0)}${pill("已通过", counts.approved || 0)}${pill("已驳回", counts.rejected || 0)}
        <span class="muted">AI 抽出来先待审，通过后才进提示词。</span></div>
      <div class="row"><button class="primary" data-act="terms-extract">AI 抽术语</button></div>
    </div>
    <table><thead><tr><th>原文</th><th>译名</th><th>状态</th><th>说明</th><th>操作人</th><th></th></tr></thead>
      <tbody>${data.terms.map(termRow).join("") ||
        `<tr><td colspan="6" class="empty">还没有术语，点「AI 抽术语」。</td></tr>`}</tbody></table>
  </div>`;
}

function termRow(t) {
  const st = { pending: ["待审", "warn"], approved: ["通过", "good"], rejected: ["驳回", "bad"] }[t.status]
             || [t.status, ""];
  return `<tr data-term="${t.id}">
    <td class="mono">${esc(t.src)}</td>
    <td class="mono">${esc(t.dst)}</td>
    <td>${tag(st[0], st[1])}</td>
    <td>${esc(t.note)}</td>
    <td class="muted">${esc(t.actor)}</td>
    <td class="nowrap">
      <button class="tiny" data-act="term-approve">通过</button>
      <button class="tiny" data-act="term-reject">驳回</button>
      <button class="tiny" data-act="term-edit">改译名</button>
    </td></tr>`;
}

async function applyTerm(el, action, extra) {
  const tr = el.closest("tr");
  const id = tr.dataset.term;
  const data = await api(`/term/${id}`, { method: "POST", body: Object.assign({ action }, extra || {}) });
  await renderTab("terms");
  flash(`${data.message}：${tr.querySelector("td").textContent}`, "good");
}

ACTS["term-approve"] = (el) => applyTerm(el, "approve");
ACTS["term-reject"] = (el) => {
  const note = window.prompt("驳回原因（可空）") || "";
  return applyTerm(el, "reject", { note });
};
ACTS["term-edit"] = (el) => {
  const tr = el.closest("tr");
  const current = tr.querySelectorAll("td")[1].textContent;
  const dst = window.prompt("新的译名", current);
  if (dst == null) return undefined;
  return applyTerm(el, "edit", { dst: dst.trim() });
};
ACTS["terms-extract"] = async (el) => {
  // 全书正文 6 万字，模型要跑几秒到几十秒；按钮必须给出「在干活」的反馈，否则像没反应。
  const btn = el || null;
  if (btn) { btn.disabled = true; btn.textContent = "抽取中…"; }
  try {
    const data = await api(`/book/${S.bookId}/terms/extract`, { method: "POST", body: {} });
    await renderTab("terms");
    flash(data.message || "抽完了", data.count ? "good" : "warn");
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "AI 抽术语"; }
  }
};

// ---------------------------------------------------------------- 试译

async function renderTrial(body) {
  const target = S.chapters.find((c) => (c.action || "translate") === "translate") || S.chapters[0];
  const trial = (S.book && S.book.trial) || null;
  const hasOwner = !!((S.book && S.book.book && S.book.book.owner_openid) || "").trim();
  let segs = [];
  if (target) {
    const data = await api(`/book/${S.bookId}/segments?chapter=${target.idx}&limit=200`);
    segs = data.segments || [];
  }
  const reviewBox = target ? `<div class="row" style="margin-top:6px">
      <textarea id="trial-note" rows="2" placeholder="驳回原因（通过可空）：哪句文风不对、哪个术语错，下一轮照着改"></textarea></div>
    <div class="row" style="margin-top:6px">
      <button data-act="trial-ok">通过（转「生产中」）</button>
      <button class="danger" data-act="trial-reject">驳回（回「草稿」）</button>
      <span class="muted small">判定是整本书的：通过后这本书才进入批量生产。</span>
    </div>` : '<div class="empty">这本书还没有可翻译的章节。</div>';
  body.innerHTML = `<div class="box">
    <div class="spread">
      <div class="row"><b>试译</b><span class="muted">只生成第一章的候选，用它检验文风与术语。</span></div>
      <button class="primary" data-act="trial-start"${target && hasOwner ? "" : " disabled"}>起试译${target ? `（第 ${target.idx} 章）` : ""}</button>
    </div>
    ${hasOwner ? "" : `<div class="warn" style="margin-top:6px">还没有负责人：先在书详情页的「负责人」里选一个，再起试译。</div>`}
    ${trial ? `<div class="row" style="margin-top:5px">上次试译 ${tag(trial.verdict === "ok" ? "通过" : "驳回",
      trial.verdict === "ok" ? "good" : "bad")}<span class="muted">${esc(trial.note || "")}</span>
      <span class="muted small">${esc(trial.ts || "")}</span></div>` : ""}
    ${reviewBox}
  </div>
  ${segs.length ? segs.map((seg) => trialSegCard(seg)).join("")
                : '<div class="empty">第一章还没有段：点「起试译」，或先去「目录」检查章节切分。</div>'}`;
}

function trialSegCard(seg) {
  const cands = seg.candidates.map((c) => `<div class="cand">
      <div class="row"><b>候选 ${c.no}</b>${tag("第" + c.gen + "代", "")}
        <span class="muted">${money(c.cost_cny)} 元</span>${marks(c.checks)}</div>
      ${c.diff ? `<div class="diff">${esc(c.diff)}</div>` : ""}
      <pre>${esc(c.text)}</pre></div>`).join("");
  return `<div class="box seg" data-seg="${seg.id}">
    <div class="spread">
      <div class="row">${segLabel(seg)}${segStatusTag(seg)}${seg.risk ? tag("风险", "warn") : ""}
        <span class="muted">${fmt(seg.chars)} 字</span></div>
      <div class="muted small">${esc((seg.risk_flags || []).join("、"))}</div>
    </div>
    <pre class="src">${esc(seg.src_text)}</pre>
    ${cands || '<div class="empty">还没有候选。起试译后这里会出现第 1 代候选。</div>'}
  </div>`;
}

ACTS["trial-start"] = async (el) => {
  // 第一章可能上百段，每段一次模型调用：必须先把按钮锁住，避免连点重复计费。
  if (el) { el.disabled = true; el.textContent = "生成中…"; }
  try {
    const data = await api(`/book/${S.bookId}/trial/start`, { method: "POST", body: {} });
    await refreshBook();
    await renderTab("trial");
    const errs = (data.errors || []).length;
    flash(`第 ${data.chapter} 章：${data.segments} 段，生成 ${data.generated} 段候选` +
          (errs ? `，${errs} 段失败（见 console）` : ""), errs ? "warn" : "good");
    if (errs) console.warn("试译生成失败", data.errors);
  } finally {
    if (el) { el.disabled = false; el.textContent = "起试译"; }
  }
};

async function trialReview(verdict) {
  const note = (($("#trial-note") && $("#trial-note").value) || "").trim();
  if (verdict === "reject" && !note) throw new Error("驳回要写原因");
  const data = await api(`/book/${S.bookId}/trial/review`, { method: "POST", body: { verdict, note } });
  await refreshBook();
  await renderTab("trial");
  flash(`${data.message}（书状态 ${STATUS[data.status] || data.status}）`, "good");
}
ACTS["trial-ok"] = () => trialReview("ok");
ACTS["trial-reject"] = () => trialReview("reject");

// ---------------------------------------------------------------- 段

async function renderSegs(body) {
  const params = new URLSearchParams();
  if (S.seg.status) params.set("status", S.seg.status);
  if (S.seg.risk !== "") params.set("risk", S.seg.risk);
  if (S.seg.chapter) params.set("chapter", S.seg.chapter);
  params.set("limit", "200");
  const data = await api(`/book/${S.bookId}/segments?${params.toString()}`);
  const stats = data.stats || {};
  const statusOpts = [["", "全部状态"]].concat(Object.entries(SEG_STATUS));
  const chapterOpts = [["", "全部章节"]].concat(S.chapters.map((c) => [String(c.idx), `第 ${c.idx} 章`]));
  const optHtml = (opts, current) => opts.map(([v, label]) =>
    `<option value="${esc(v)}"${String(current) === String(v) ? " selected" : ""}>${esc(label)}</option>`).join("");
  body.innerHTML = `<div class="box">
    <div class="spread">
      <div class="row"><b>段</b>
        ${pill("总", stats.total || 0)}${pill("待办", stats.pool || 0)}${pill("采纳", stats.accepted || 0)}
        ${pill("退回", stats.returned || 0)}${pill("升级", stats.escalated || 0)}</div>
      <span class="muted small">展开一段看候选与 5 项检测；裁定是对升级段的最终处理。${
        data.total > (data.segments || []).length
          ? ` 当前显示前 ${(data.segments || []).length} 段，共 ${data.total} 段。`
          : ""}</span>
    </div>
    <div class="filters" style="margin-top:8px">
      <label>状态</label><select data-filter="status">${optHtml(statusOpts, S.seg.status)}</select>
      <label>风险</label><select data-filter="risk">
        <option value=""${S.seg.risk === "" ? " selected" : ""}>全部</option>
        <option value="1"${S.seg.risk === "1" ? " selected" : ""}>只有风险</option>
        <option value="0"${S.seg.risk === "0" ? " selected" : ""}>只有普通</option>
      </select>
      <label>章节</label><select data-filter="chapter">${optHtml(chapterOpts, S.seg.chapter)}</select>
    </div>
  </div>
  ${(data.segments || []).map(segCard).join("") || '<div class="empty">这个筛选下没有段。</div>'}`;
}

function segCard(seg) {
  const cands = seg.candidates.map((c) => `<div class="cand">
      <label class="row" style="cursor:pointer">
        <input type="radio" name="cand-${seg.id}" value="${c.no}">
        <b>候选 ${c.no}</b>${tag("第" + c.gen + "代", "")}
        <span class="muted">${money(c.cost_cny)} 元</span>${marks(c.checks)}</label>
      ${c.diff ? `<div class="diff">${esc(c.diff)}</div>` : ""}
      <pre>${esc(c.text)}</pre></div>`).join("");
  const older = (seg.older_gens || []).map((g) => `第 ${g.gen} 代 ×${g.count}`).join("、");
  return `<details class="box seg" data-seg="${seg.id}">
    <summary><span class="segrow">${segLabel(seg)}${segStatusTag(seg)}
      ${seg.risk ? tag("风险", "warn") : ""}<span class="muted">${fmt(seg.chars)} 字</span>
      ${seg.claimed_by ? `<span class="muted">· ${esc(seg.claimed_by)}</span>` : ""}
      <span class="muted">· 采纳 ${seg.accepted_candidate || 0} · 返工 ${seg.rework_count}</span></span></summary>
    <pre class="src">${esc(seg.src_text)}</pre>
    ${cands || '<div class="empty">还没有候选。</div>'}
    ${older ? `<div class="muted small">更早：${esc(older)}</div>` : ""}
    <div class="row" style="margin-top:6px">
      <input class="gen-constraint" placeholder="再生成时的约束（可空）" style="flex:1">
      <button data-act="seg-gen">生成候选</button>
    </div>
    <div class="row" style="margin-top:6px;border-top:1px solid var(--line);padding-top:6px">
      <span class="muted">裁定：</span>
      <input class="adj-num" type="number" min="1" placeholder="候选号 N" style="width:100px">
      <button data-act="seg-adopt">采纳 N</button>
      <input class="adj-constraint" placeholder="重译约束 / 案例说明" style="flex:1">
      <button data-act="seg-rework">重译约束</button>
      <button data-act="seg-case">存案例</button>
    </div>
  </details>`;
}

ACTS["seg-gen"] = async (el) => {
  const box = el.closest(".seg");
  const constraint = (box.querySelector(".gen-constraint").value || "").trim();
  el.disabled = true;
  el.textContent = "生成中…";
  try {
    const data = await api(`/segment/${box.dataset.seg}/candidates`,
      { method: "POST", body: constraint ? { constraint } : {} });
    await refreshBook();
    await renderTab("segs");
    flash(`第 ${data.gen} 代候选生成完：${data.message}`, "good");
  } finally {
    el.disabled = false;
    el.textContent = "生成候选";
  }
};

async function adjudicate(el, decision) {
  const box = el.closest(".seg");
  const num = (box.querySelector(".adj-num").value || "").trim();
  const note = (box.querySelector(".adj-constraint").value || "").trim();
  let body;
  if (decision === "adopt") {
    if (!num) throw new Error("先在「候选号 N」里填要采纳的编号");
    body = { decision, constraint: num };
  } else if (decision === "rework") {
    if (!note) throw new Error("重译要写约束：哪里不对、要改成什么");
    body = { decision, constraint: note };
  } else {
    body = { decision, constraint: note };
  }
  const data = await api(`/segment/${box.dataset.seg}/decide`, { method: "POST", body });
  await refreshBook();
  await renderTab("segs");
  flash(data.message || "裁完了", "good");
}
ACTS["seg-adopt"] = (el) => adjudicate(el, "adopt");
ACTS["seg-rework"] = (el) => adjudicate(el, "rework");
ACTS["seg-case"] = (el) => adjudicate(el, "case");

// ---------------------------------------------------------------- 指标

async function renderMetrics(body) {
  const data = await api(`/metrics?days=${S.day}`);
  const cal = await api("/calibration?limit=30");
  const rep = data.report || {};
  const people = rep.people || [];
  const booksList = rep.books || [];
  const rate = (v) => (v == null ? "" : (Number(v) * 100).toFixed(1) + "%");
  const checklist = (c) => Object.entries(c || {}).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")
    || '<span class="muted">-</span>';
  const peopleRows = people.map((p) => `<tr>
    <td class="mono">${esc(p.openid)}${p.alert ? tag("偏差", "bad") : ""}</td>
    <td class="num">${p.judged || 0}</td><td class="num">${p.accepted || 0}</td>
    <td class="num">${p.returned || 0}</td><td class="num">${p.escalated || 0}</td>
    <td class="num">${p.auto_missed || 0}</td>
    <td class="num">${rate(p.return_rate)}</td><td class="num">${rate(p.auto_miss_rate)}</td>
    <td class="small">${checklist(p.checklist)}</td></tr>`).join("");
  const bookRows = booksList.map((b) => `<tr><td class="mono">${b.id}</td><td>${esc(b.title)}</td>
    <td>${statusTag(b.status)}</td><td class="num">${(b.stats || {}).total || 0}</td>
    <td class="num">${(b.stats || {}).accepted || 0}</td>
    <td class="num">${(b.stats || {}).escalated || 0}</td></tr>`).join("");
  const calRows = (cal.segments || []).map((c) => `<tr>
    <td class="mono">${c.segment_idx}</td>
    <td class="small">${esc((c.src_text || "").slice(0, 60))}</td>
    <td class="small">${esc(c.expected || "")}</td><td>${esc(c.status || "")}</td>
    <td class="muted small">${esc(c.ts || "")}</td></tr>`).join("");
  const calResultRows = (cal.results || []).slice(0, 20).map((r) => `<tr>
    <td class="mono">${esc(r.openid)}</td><td class="mono">${r.segment_id}</td>
    <td>${esc(r.verdict)}</td><td>${r.correct ? tag("对", "good") : tag("错", "bad")}</td>
    <td class="muted small">${esc(r.ts || "")}</td></tr>`).join("");
  body.innerHTML = `<div class="box">
    <div class="spread"><div class="row"><b>指标</b>
        ${pill("今日成本", money(rep.cost_today) + " 元")}
        ${pill("日上限", fmt(rep.daily_cost_cny, 2) + " 元")}
        ${pill("人数", people.length)}</div>
      <div class="row"><label class="muted">天数</label>
        <input id="metrics-days" type="number" min="1" max="365" value="${S.day}" style="width:78px">
        <button data-act="metrics-refresh">刷新</button></div></div>
    <div class="muted small">生成于 ${esc(rep.generated_at || "")}。退回率/漏检率是比例；偏差 = 与其他人比超过 2σ（样本 ≥20 才算）。</div>
  </div>
  <div class="box"><h3>按人</h3>
    <table><thead><tr><th>操作人</th><th class="num">判定</th><th class="num">采纳</th><th class="num">退回</th>
      <th class="num">升级</th><th class="num">自动漏检</th><th class="num">退回率</th><th class="num">漏检率</th>
      <th>逐项分布</th></tr></thead>
      <tbody>${peopleRows || '<tr><td colspan="9" class="empty">还没有判定数据。</td></tr>'}</tbody></table>
  </div>
  <div class="box"><h3>按书</h3>
    <table><thead><tr><th>id</th><th>书名</th><th>状态</th><th class="num">段</th><th class="num">采纳</th>
      <th class="num">升级</th></tr></thead>
      <tbody>${bookRows || '<tr><td colspan="6" class="empty">没有书。</td></tr>'}</tbody></table>
  </div>
  <div class="box"><h3>校准样本</h3>
    <table><thead><tr><th>段号</th><th>原文</th><th>期望</th><th>状态</th><th>时间</th></tr></thead>
      <tbody>${calRows || '<tr><td colspan="5" class="empty">没有校准样本。</td></tr>'}</tbody></table>
    <h3 style="margin-top:10px">校准结果</h3>
    <table><thead><tr><th>操作人</th><th>段</th><th>判定</th><th>对错</th><th>时间</th></tr></thead>
      <tbody>${calResultRows || '<tr><td colspan="5" class="empty">还没有校准结果。</td></tr>'}</tbody></table>
  </div>`;
}

ACTS["metrics-refresh"] = async () => {
  const input = $("#metrics-days");
  S.day = Math.max(1, Math.min(365, Number(input.value || 30)));
  await renderTab("metrics");
};

// ---------------------------------------------------------------- 导出

function renderExport() {
  return `<div class="box">
    <div class="spread"><div class="row"><b>导出</b>
      <span class="muted">把已采纳的段拼成书。路径由 export.py 决定，产物路径显示在下面。</span></div>
      <div class="row">
        <button class="primary" data-act="export" data-fmt="epub">导出 epub</button>
        <button data-act="export" data-fmt="md">导出 md</button>
        <button data-act="export" data-fmt="pdf">导出 pdf</button>
      </div></div>
    <div id="export-result" style="margin-top:8px">${S.lastExport ? `<pre>${esc(S.lastExport)}</pre>` : ""}</div>
  </div>`;
}

ACTS["export"] = async (el) => {
  const fmtName = el.dataset.fmt;
  el.disabled = true;
  try {
    const data = await api(`/book/${S.bookId}/export`, { method: "POST", body: { format: fmtName } });
    const where = data.path || data.artifact || data.file || data.result || "";
    S.lastExport = where ? String(where) : JSON.stringify(data, null, 2);
    const box = $("#export-result");
    if (box) box.innerHTML = `<pre>${esc(S.lastExport)}</pre>`;
    flash(`${data.message || ("已导出 " + fmtName)}`, "good");
  } finally {
    el.disabled = false;
  }
};

// ---------------------------------------------------------------- 入口

$("#btn-refresh").addEventListener("click", () => {
  const job = S.view === "book" && S.bookId
    ? refreshBook().then(() => renderTab(S.tab))
    : loadBooks();
  job.catch((err) => flash(err.message || String(err), "bad"));
});
$("#btn-back").addEventListener("click", () => {
  loadBooks().catch((err) => flash(err.message || String(err), "bad"));
});
$("#imp-go").addEventListener("click", async () => {
  const path = $("#imp-path").value.trim();
  const title = $("#imp-title").value.trim();
  if (!path) { flash("先填文件路径", "bad"); return; }
  let owner = $("#imp-owner").value;
  if (owner === "__manual") owner = askManualOpenid();
  if (!owner) { flash("先选负责人（导入后起试译必须有负责人）", "bad"); return; }
  $("#imp-go").disabled = true;
  try {
    const data = await api("/books", { method: "POST", body: { path, title, owner } });
    $("#imp-title").value = "";
    await loadBooks();
    flash(`${data.message}：书 id=${data.book_id}`, "good");
    if (data.book_id) await openBook(Number(data.book_id));
  } catch (err) {
    flash(err.message || String(err), "bad");
  } finally {
    $("#imp-go").disabled = false;
  }
});

loadBooks()
  .then(() => loadPeople())
  .catch((err) => flash("加载失败：" + (err.message || err), "bad"));
