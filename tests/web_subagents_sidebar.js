// Regression test for independent sidebar subagent expansion across Pinned and Projects sections.
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const scriptPath = process.argv[2];
if (!scriptPath) throw new Error("Usage: node web_subagents_sidebar.js <path-to-subagents.js>");

// Minimal DOM supporting the subset of APIs used by web/subagents.js.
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
    this.attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this.listeners = new Map();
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
      if (typeof node === "string") {
        this.textContent += node;
        continue;
      }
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
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  click() {
    const ev = { stopPropagation() {}, preventDefault() {}, target: this };
    for (const fn of this.listeners.get("click") || []) fn(ev);
  }
  matchesSimple(sel) {
    let s = sel.trim();
    if (s === ".sub-row-group[data-root-session]") {
      return this.classList.contains("sub-row-group") && "rootSession" in this.dataset;
    }
    if (s.startsWith(".")) return this.classList.contains(s.slice(1));
    return this.tagName.toLowerCase() === s.toLowerCase();
  }
  querySelector(sel) {
    if (sel.startsWith(":scope > ")) {
      const parts = sel.slice(":scope > ".length).split(" > ").map((p) => p.trim());
      let cur = [this];
      for (const part of parts) {
        cur = cur.flatMap((n) => n.children.filter((c) => c.matchesSimple(part)));
      }
      return cur[0] || null;
    }
    return this.querySelectorAll(sel)[0] || null;
  }
  querySelectorAll(sel) {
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
}

const rootDoc = new Element("div");
const headTools = new Element("div", "head-tools");
rootDoc.append(headTools);
const sidebar = new Element("div", "sidebar");
rootDoc.append(sidebar);

const treePayload = {
  session_id: "root-1",
  root_id: "root-1",
  ancestors: [],
  depth: 0,
  counts: { direct: 2, total: 2, running: 0, failed: 0 },
  tree: {
    id: "root-1",
    title: "IT and LLM Resume",
    depth: 0,
    status: "replied",
    busy: false,
    subagent_counts: { direct: 2, total: 2, running: 0, failed: 0 },
    children: [
      { id: "child-1", title: "Resume strategy", depth: 1, status: "replied", busy: false, children: [] },
      { id: "child-2", title: "ATS audit", depth: 1, status: "replied", busy: false, children: [] },
    ],
  },
};

const childTreePayload = {
  ...treePayload,
  session_id: "child-1",
  ancestors: [{ id: "root-1", title: "IT and LLM Resume" }],
  depth: 1,
};

let pendingResolves = [];
const sandbox = {
  window: {},
  document: {
    querySelector: (sel) => (sel === "#head .head-tools" ? headTools : rootDoc.querySelector(sel)),
    querySelectorAll: (sel) => rootDoc.querySelectorAll(sel),
  },
  view: { session: "root-1", state: null, drawer: null, overview: null, replaying: false },
  log: new Element("div"),
  $: () => null,
  el: (tag, cls = "", text = "") => {
    const node = new Element(tag, cls);
    if (text) node.textContent = text;
    return node;
  },
  icon: (name) => new Element("svg", `i i-${name}`),
  api: (url) => new Promise((resolve) => {
    pendingResolves.push(() => resolve(url.includes("child-1") ? childTreePayload : treePayload));
  }),
  guard: (fn) => fn,
  openDrawer: () => {},
  closeDrawer: () => {},
  panelEmpty: () => new Element("div"),
  step: () => new Element("details"),
  plural: (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`,
  tokens: (n) => String(n),
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  Date,
  console,
};
sandbox.window = sandbox;

vm.createContext(sandbox);
vm.runInContext("function openSession() {}", sandbox);
vm.runInContext(fs.readFileSync(scriptPath, "utf8"), sandbox, { filename: scriptPath });
const sub = sandbox.window.freehandSubagents;

const sessionSummary = {
  id: "root-1",
  title: "IT and LLM Resume",
  pinned: true,
  subagent_counts: { direct: 2, total: 2, running: 0, failed: 0 },
};

function makeSidebarRows() {
  sidebar.replaceChildren();
  const makeRow = () => {
    const row = new Element("div", "row pinned");
    row.append(new Element("span", "name"), new Element("span", "meta"));
    return row;
  };
  const pinnedWrap = sub.decorateSidebarRow(makeRow(), sessionSummary, "pinned");
  const projectWrap = sub.decorateSidebarRow(makeRow(), sessionSummary, "projects");
  sidebar.append(pinnedWrap, projectWrap);
  return { pinnedWrap, projectWrap };
}

async function flushApi() {
  while (pendingResolves.length) {
    const batch = pendingResolves.splice(0);
    batch.forEach((fn) => fn());
    await new Promise((r) => setImmediate(r));
  }
}

function stateOf(wrap) {
  const toggle = wrap.querySelector(":scope > .row > .sub-badge");
  const tree = wrap.querySelector(":scope > .sub-side-tree");
  return {
    ariaExpanded: toggle.getAttribute("aria-expanded"),
    hasTree: Boolean(tree),
    childCount: tree ? tree.children.length : 0,
    toggle,
  };
}

(async () => {
  // 1. Expanding the Projects copy must open ONLY Projects, not Pinned (even after loadTree finishes).
  let { pinnedWrap, projectWrap } = makeSidebarRows();
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");

  stateOf(projectWrap).toggle.click();
  await flushApi();
  assert.deepEqual(
    { p: stateOf(pinnedWrap).ariaExpanded, pt: stateOf(pinnedWrap).hasTree },
    { p: "false", pt: false },
    "Expanding Projects row must not expand Pinned row",
  );
  assert.deepEqual(
    { j: stateOf(projectWrap).ariaExpanded, jt: stateOf(projectWrap).hasTree, n: stateOf(projectWrap).childCount },
    { j: "true", jt: true, n: 2 },
  );

  // 2. Expanding Pinned too opens both independently.
  stateOf(pinnedWrap).toggle.click();
  await flushApi();
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "true");
  assert.equal(stateOf(pinnedWrap).childCount, 2);
  assert.equal(stateOf(projectWrap).ariaExpanded, "true");
  assert.equal(stateOf(projectWrap).childCount, 2);

  // 3. Closing Projects collapses ONLY Projects; Pinned stays open with matching aria-expanded across re-renders.
  stateOf(projectWrap).toggle.click();
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "true");
  assert.equal(stateOf(pinnedWrap).childCount, 2);

  ({ pinnedWrap, projectWrap } = makeSidebarRows());
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "true");
  assert.equal(stateOf(pinnedWrap).childCount, 2);

  // 4. Closing Pinned collapses Pinned cleanly and never re-opens Projects or desyncs its chevron.
  stateOf(pinnedWrap).toggle.click();
  await flushApi();
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "false");
  assert.equal(stateOf(pinnedWrap).hasTree, false);
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);

  // 5. Navigating to a child subagent while Pinned is open does NOT force-open Projects.
  stateOf(pinnedWrap).toggle.click();
  await flushApi();
  sandbox.view.session = "child-1";
  sub.onSessionOpened({ state: { id: "child-1", ancestors: [{ id: "root-1", title: "IT and LLM Resume" }] } });
  await flushApi();
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "true");
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);

  // 6. Navigating directly to a child subagent when neither is open expands only Projects (not Pinned),
  //    and collapsing Projects stays collapsed even after subsequent tree refreshes.
  stateOf(pinnedWrap).toggle.click();
  sandbox.view.session = "root-1";
  sub.onSessionOpened({ state: { id: "root-1", ancestors: [] } });
  await flushApi();
  sandbox.view.session = "child-1";
  sub.onSessionOpened({ state: { id: "child-1", ancestors: [{ id: "root-1", title: "IT and LLM Resume" }] } });
  await flushApi();
  assert.equal(stateOf(projectWrap).ariaExpanded, "true");
  assert.equal(stateOf(projectWrap).childCount, 2);
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "false");
  assert.equal(stateOf(pinnedWrap).hasTree, false);

  stateOf(projectWrap).toggle.click();
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);
  // Simulate live refresh while still viewing child-1: must stay collapsed.
  sub.onSessionOpened({ state: { id: "child-1", ancestors: [{ id: "root-1", title: "IT and LLM Resume" }] } });
  await flushApi();
  assert.equal(stateOf(projectWrap).ariaExpanded, "false");
  assert.equal(stateOf(projectWrap).hasTree, false);
  assert.equal(stateOf(pinnedWrap).ariaExpanded, "false");
  assert.equal(stateOf(pinnedWrap).hasTree, false);

  process.stdout.write("ok\n");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
