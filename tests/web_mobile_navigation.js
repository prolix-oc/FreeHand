// Behavioral regression tests for mobile and desktop web navigation (subagents.js and timeline.js).
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = process.argv[2];
if (!webDir) throw new Error("Usage: node web_mobile_navigation.js <path-to-web-dir>");

class Element {
  constructor(tag, className = "") {
    this.tagName = tag.toUpperCase();
    this.className = className;
    this.id = "";
    this.hidden = false;
    this.title = "";
    this.type = "";
    this.tabIndex = 0;
    this.textContent = "";
    this.dataset = {};
    this.style = {};
    this.scrollTop = 0;
    this.scrollHeight = 1000;
    this.clientHeight = 500;
    this.offsetTop = 0;
    this.offsetHeight = 16;
    this.isConnected = true;
    this.attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this.listeners = new Map();
    this._rect = { top: 0, left: 0, right: 390, bottom: 500, width: 390, height: 500 };
    this.classList = {
      add: (...cs) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        cs.forEach((c) => set.add(c));
        this.className = [...set].join(" ");
      },
      remove: (...cs) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        cs.forEach((c) => set.delete(c));
        this.className = [...set].join(" ");
      },
      contains: (c) => this.className.split(/\s+/).includes(c),
      toggle: (c, force) => {
        const on = force === undefined ? !this.classList.contains(c) : Boolean(force);
        if (on) this.classList.add(c); else this.classList.remove(c);
        return on;
      },
    };
  }
  append(...nodes) {
    for (const node of nodes) {
      if (!node) continue;
      if (typeof node === "string") { this.textContent += node; continue; }
      if (node.parentNode) node.remove();
      node.parentNode = this;
      this.children.push(node);
    }
  }
  before(node) {
    if (!this.parentNode || !node) return;
    if (node.parentNode) node.remove();
    const idx = this.parentNode.children.indexOf(this);
    node.parentNode = this.parentNode;
    this.parentNode.children.splice(idx, 0, node);
  }
  after(...nodes) {
    if (!this.parentNode) return;
    let idx = this.parentNode.children.indexOf(this) + 1;
    for (const node of nodes) {
      if (!node) continue;
      if (node.parentNode) node.remove();
      node.parentNode = this.parentNode;
      this.parentNode.children.splice(idx++, 0, node);
    }
  }
  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.textContent = "";
    this.append(...nodes);
  }
  setAttribute(name, value) { this.attrs.set(name, String(value)); }
  getAttribute(name) { return this.attrs.has(name) ? this.attrs.get(name) : null; }
  removeAttribute(name) { this.attrs.delete(name); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatch(type, extra = {}) {
    const ev = {
      type,
      target: this,
      defaultPrevented: false,
      stopPropagation() {},
      stopImmediatePropagation() {},
      preventDefault() { this.defaultPrevented = true; },
      ...extra,
    };
    for (const fn of this.listeners.get(type) || []) fn(ev);
    return ev;
  }
  click() { return this.dispatch("click"); }
  focus() { if (this._doc) this._doc.activeElement = this; this.dispatch("focus"); }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) if (cur === this) return true;
    return false;
  }
  closest(sel) {
    for (let cur = this; cur; cur = cur.parentNode) if (cur.matchesSimple(sel)) return cur;
    return null;
  }
  getBoundingClientRect() { return this._rect; }
  matches() { return false; }
  matchesSimple(sel) {
    for (const part of sel.split(",").map((s) => s.trim())) {
      if (part === ".sub-row-group[data-root-session]") {
        if (this.classList.contains("sub-row-group") && "rootSession" in this.dataset) return true;
        continue;
      }
      if (part === ".sub-side-tree .sub-node") {
        if (this.classList.contains("sub-node") && this.closest(".sub-side-tree")) return true;
        continue;
      }
      if (part.startsWith(".")) {
        const classes = part.slice(1).split(".");
        if (classes.every((c) => this.classList.contains(c))) return true;
        continue;
      }
      if (part.startsWith("#")) {
        if (this.id === part.slice(1)) return true;
        continue;
      }
      if (this.tagName.toLowerCase() === part.toLowerCase()) return true;
    }
    return false;
  }
  querySelectorAll(sel) {
    if (sel.startsWith(":scope > ")) {
      const rest = sel.slice(":scope > ".length).trim();
      if (rest === ".you:not(.queued)") {
        return this.children.filter((c) => c.classList.contains("you") && !c.classList.contains("queued"));
      }
      return this.children.filter((c) => c.matchesSimple(rest));
    }
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (c.matchesSimple(sel)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

async function testSubagentsMobileNavigation() {
  const byId = new Map();
  const rootEl = new Element("div");
  const appEl = new Element("div");
  appEl.id = "app";
  const headEl = new Element("header");
  headEl.id = "head";
  const headTools = new Element("div", "head-tools");
  const crumbEl = new Element("span");
  crumbEl.id = "crumb";
  headEl.append(crumbEl, headTools);
  const sessionsEl = new Element("nav");
  sessionsEl.id = "sessions";
  const drawerBody = new Element("div");
  drawerBody.id = "drawer-body";
  const logEl = new Element("div");
  logEl.id = "log";
  const findWrap = new Element("label");
  findWrap.hidden = true;
  const findEl = new Element("input");
  findEl.id = "find";
  findWrap.append(findEl);
  rootEl.append(appEl, headEl, sessionsEl, drawerBody, logEl, findWrap);
  for (const node of [appEl, headEl, crumbEl, sessionsEl, drawerBody, logEl, findEl]) byId.set(node.id, node);

  const doc = {
    activeElement: null,
    querySelector: (sel) => {
      if (sel === "#head .head-tools") return headTools;
      return rootEl.querySelector(sel);
    },
    querySelectorAll: (sel) => rootEl.querySelectorAll(sel),
  };
  const makeEl = (tag, cls = "", text = "") => {
    const node = new Element(tag, cls);
    node._doc = doc;
    if (text) node.textContent = text;
    return node;
  };

  const tree = {
    session_id: "root-1",
    root_id: "root-1",
    ancestors: [],
    counts: { direct: 1, total: 2, running: 0, failed: 0 },
    tree: {
      id: "root-1", title: "Root", depth: 0, status: "done", busy: false,
      subagent_counts: { direct: 1, total: 2, running: 0, failed: 0 },
      children: [{
        id: "child-1", title: "Child", depth: 1, status: "done", busy: false,
        subagent_counts: { direct: 1, total: 1, running: 0, failed: 0 },
        children: [{
          id: "leaf-1", title: "Leaf", depth: 2, status: "done", busy: false,
          subagent_counts: { direct: 0, total: 0, running: 0, failed: 0 },
          children: [],
        }],
      }],
    },
  };

  const view = {
    session: "root-1",
    drawer: null,
    state: {
      id: "root-1",
      subagent_counts: tree.counts,
      ancestors: [],
    },
    overview: { no_project: { sessions: [] } },
  };
  const events = [];
  let pendingOpenResolve = null;

  const ctx = {
    window: {},
    document: doc,
    innerWidth: 390,
    $: (id) => byId.get(id) || null,
    el: makeEl,
    icon: (name) => makeEl("span", `i ${name}`),
    guard: (fn) => fn,
    view,
    log: logEl,
    api: async () => tree,
    panelEmpty: () => makeEl("div", "panel-empty"),
    modelLabel: (m) => m,
    plural: (n, w) => `${n} ${w}`,
    tokens: (n) => String(n),
    drawSideButtons: (opts) => events.push({ type: "drawSideButtons", nav: appEl.classList.contains("nav"), opts }),
    openDrawer: (kind, _title, _tools, body) => {
      view.drawer = kind;
      drawerBody.replaceChildren(...body);
      events.push({ type: "openDrawer", kind });
    },
    closeDrawer: () => {
      view.drawer = null;
      events.push({ type: "closeDrawer" });
    },
    __openSession: async (id) => {
      events.push({ type: "session-open:start", id, nav: appEl.classList.contains("nav") });
      await new Promise((resolve) => { pendingOpenResolve = resolve; });
      view.session = id;
      view.drawer = null; // mirrors app.js openSession() calling closeDrawer() on switch
      events.push({ type: "session-open:done", id });
    },
    setTimeout, clearTimeout, setInterval, clearInterval,
    Date, Map, Set, Array, Object, String, Number, Boolean, Math, JSON,
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext("function openSession(id) { return __openSession(id); }", ctx);
  vm.runInContext(fs.readFileSync(path.join(webDir, "subagents.js"), "utf8"), ctx);

  // 1. Mobile drawer tap: must NOT re-open full-screen drawer over the target session.
  ctx.window.freehandSubagents.onSessionOpened({ state: view.state });
  await new Promise((r) => setTimeout(r, 20));
  ctx.window.freehandSubagents.openDrawer();
  assert.equal(view.drawer, "subagents");
  const childNode = drawerBody.querySelectorAll(".sub-node").find((n) => n.dataset.subagentNode === "child-1");
  assert.ok(childNode, "child-1 node should render in drawer");

  events.length = 0;
  appEl.classList.add("nav");
  childNode.click();
  // Mobile sidebar must dismiss BEFORE openSession() finishes loading.
  assert.equal(appEl.classList.contains("nav"), false, "mobile nav should close immediately on subagent tap");
  assert.equal(events[1].type, "session-open:start");
  assert.equal(events[1].nav, false);
  pendingOpenResolve();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(view.session, "child-1");
  assert.equal(view.drawer, null, "mobile full-screen subagents drawer must stay closed after navigating");

  // 2. Tapping the already-open session in the mobile Subagents drawer closes the drawer instead of dead-tapping.
  ctx.window.freehandSubagents.openDrawer();
  assert.equal(view.drawer, "subagents");
  const sameNode = drawerBody.querySelectorAll(".sub-node").find((n) => n.dataset.subagentNode === "child-1");
  sameNode.click();
  assert.equal(view.drawer, null, "tapping current session in mobile subagents drawer should close drawer");

  // 3. On desktop (> 760px), Subagents drawer stays open when navigating between nodes.
  ctx.innerWidth = 1280;
  ctx.window.freehandSubagents.openDrawer();
  const leafNode = drawerBody.querySelectorAll(".sub-node").find((n) => n.dataset.subagentNode === "leaf-1");
  leafNode.click();
  pendingOpenResolve();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(view.session, "leaf-1");
  assert.equal(view.drawer, "subagents", "desktop split subagents drawer should stay open on navigate");

  // 4. Deep ancestor breadcrumbs collapse middle items and header chip splits count + word for mobile CSS.
  view.state = {
    id: "deep-3",
    subagent_counts: { total: 0, running: 0, failed: 0 },
    ancestors: [
      { id: "root-1", title: "Root" },
      { id: "child-1", title: "Middle" },
      { id: "leaf-1", title: "Parent" },
    ],
  };
  ctx.window.freehandSubagents.drawHeader();
  assert.ok(crumbEl.querySelector(".crumb-mid"), "middle ancestor should be marked .crumb-mid");
  assert.ok(crumbEl.querySelector(".crumb-ellipsis"), "collapsed ellipsis button should be rendered");
  const headerBtn = headEl.querySelector("#subagents-btn");
  assert.ok(headerBtn.querySelector(".sub-chip-count"), "header chip should have .sub-chip-count");
  assert.ok(headerBtn.querySelector(".sub-chip-word"), "header chip should have .sub-chip-word");

  // 5. Sidebar keyboard ArrowDown/ArrowUp moves between .row and expanded .sub-node items.
  const sideRow = makeEl("div", "row");
  const wrapped = ctx.window.freehandSubagents.decorateSidebarRow(sideRow, {
    id: "root-1",
    subagent_counts: { direct: 1, total: 2, running: 0, failed: 0 },
  }, "projects");
  sessionsEl.append(wrapped);
  wrapped.querySelector(".sub-badge").click();
  await new Promise((r) => setTimeout(r, 20));
  const subNodes = sessionsEl.querySelectorAll(".sub-side-tree .sub-node");
  assert.ok(subNodes.length >= 2, "expanded sidebar should show child and leaf subagent nodes");
  subNodes[0].focus();
  subNodes[0].dispatch("keydown", { key: "ArrowDown" });
  assert.equal(doc.activeElement, subNodes[1], "ArrowDown in sidebar subagent tree moves to next subagent");
  subNodes[0].dispatch("keydown", { key: "ArrowUp" });
  assert.equal(doc.activeElement, sideRow, "ArrowUp from first subagent moves back to parent session row");
}

async function testTimelineTouchGroupNavigation() {
  const main = new Element("main");
  const log = new Element("div");
  log.id = "log";
  log._rect = { top: 62, left: 0, right: 390, bottom: 580, width: 390, height: 518 };
  // Create 30 turns so timeline folds earlier turns into .group bars.
  for (let i = 0; i < 30; i++) {
    const turn = new Element("div", "you");
    turn.dataset.n = String(i);
    turn.dataset.at = String(1732500000000 + i * 60000);
    turn._rect = { top: 62 + i * 120, left: 0, right: 390, bottom: 162 + i * 120, width: 390, height: 100 };
    const text = new Element("div", "text");
    text.textContent = `Turn number ${i + 1}`;
    turn.append(text);
    log.append(turn);
  }
  main.append(log);

  const doc = {
    activeElement: null,
    createElement: (tag) => {
      const el = new Element(tag);
      el._doc = doc;
      return el;
    },
    addEventListener: () => {},
  };
  let jumpedCount = 0;
  let rafQueue = [];
  const ctx = {
    window: {},
    document: doc,
    visualViewport: { offsetTop: 0, height: 320 },
    freehandI18n: {
      dateLocale: () => "en-US",
      translate: (s) => s,
      tr: (s, ...args) => args.reduce((acc, v, idx) => acc.replace(`$${idx + 1}`, String(v)), s),
    },
    matchMedia: () => ({ matches: true }),
    requestAnimationFrame: (fn) => { rafQueue.push(fn); return rafQueue.length; },
    cancelAnimationFrame: () => {},
    performance: { now: () => 0 },
    ResizeObserver: class { observe() {} },
    MutationObserver: class { observe() {} },
    setTimeout, clearTimeout, Date, Math, Number, String, Array, Object,
  };
  ctx.window = ctx;
  ctx.window.addEventListener = () => {};
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(webDir, "timeline.js"), "utf8"), ctx);

  ctx.conversationTimeline(log, () => { jumpedCount += 1; }, async () => true);
  while (rafQueue.length) { const fn = rafQueue.shift(); fn(); }

  const preview = main.querySelector("#timeline-preview");
  const groupMark = main.querySelector(".timeline-mark.group");
  assert.ok(groupMark, "long conversation should produce folded .timeline-mark.group bars");
  assert.equal(preview.hidden, true);

  // Touch tap on a folded group bar opens the preview list instead of jumping directly to turn 1.
  groupMark.dispatch("pointerdown", { pointerType: "touch" });
  groupMark.focus();
  assert.equal(preview.hidden, true, "touch focus must not pre-open before click toggles preview");
  groupMark.click();
  assert.equal(preview.hidden, false, "first touch tap on group bar must open preview list");
  assert.equal(jumpedCount, 0, "first touch tap on group bar must not jump immediately");
  const rows = preview.querySelectorAll(".timeline-row");
  assert.ok(rows.length >= 2, "preview list should expose all turns inside the folded group");
  // Preview maxHeight should respect reduced visualViewport (mobile keyboard open).
  assert.ok(parseInt(preview.style.maxHeight, 10) <= 242, `preview maxHeight ${preview.style.maxHeight} should fit visualViewport`);

  // Tapping an intermediate turn inside the preview jumps and hides preview.
  rows[1].click();
  assert.equal(jumpedCount, 1);
  assert.equal(preview.hidden, true);

  // Tapping the group bar twice toggles preview open then closed.
  groupMark.dispatch("pointerdown", { pointerType: "touch" });
  groupMark.click();
  assert.equal(preview.hidden, false);
  groupMark.dispatch("pointerdown", { pointerType: "touch" });
  groupMark.click();
  assert.equal(preview.hidden, true);

  // Mouse click on a group bar still jumps directly as on desktop.
  groupMark.dispatch("pointerdown", { pointerType: "mouse" });
  groupMark.click();
  assert.equal(jumpedCount, 2);
}

(async () => {
  await testSubagentsMobileNavigation();
  await testTimelineTouchGroupNavigation();
  console.log("web_mobile_navigation: ok");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
