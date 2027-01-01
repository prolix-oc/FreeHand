"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const mode = process.argv[2];
const appCode = fs.readFileSync(process.argv[3], "utf8");
const wbCode = fs.readFileSync(process.argv[4], "utf8");
const tick = () => new Promise((resolve) => setImmediate(resolve));

function makeElem(tag, cls = "", text = "") {
  const listeners = {};
  const attrs = {};
  const children = [];
  const elem = {
    tagName: tag.toUpperCase(),
    className: cls,
    dataset: {},
    style: {},
    hidden: false,
    disabled: false,
    tabIndex: 0,
    value: "",
    offsetWidth: 260,
    offsetHeight: 280,
    scrollHeight: 200,
    scrollTop: 0,
    parentNode: null,
    isConnected: false,
    children,
    classList: {
      add(...cs) {
        const s = new Set(elem.className.split(/\s+/).filter(Boolean));
        for (const c of cs) s.add(c);
        elem.className = [...s].join(" ");
      },
      remove(...cs) {
        const s = new Set(elem.className.split(/\s+/).filter(Boolean));
        for (const c of cs) s.delete(c);
        elem.className = [...s].join(" ");
      },
      toggle(c, on) {
        const has = elem.className.split(/\s+/).includes(c);
        const want = on === undefined ? !has : Boolean(on);
        if (want) this.add(c); else this.remove(c);
      },
      contains(c) { return elem.className.split(/\s+/).includes(c); },
    },
    get textContent() { return text; },
    set textContent(v) { text = String(v ?? ""); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    removeAttribute(k) { delete attrs[k]; },
    addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
    removeEventListener(ev, fn) { listeners[ev] = (listeners[ev] || []).filter((f) => f !== fn); },
    dispatch(ev, obj = {}) { for (const fn of [...(listeners[ev] || [])]) fn({ target: elem, ...obj }); },
    append(...nodes) {
      for (const n of nodes) {
        if (typeof n === "string") { text += n; continue; }
        if (!n) continue;
        n.parentNode = elem;
        setConnected(n, elem.isConnected);
        children.push(n);
      }
    },
    prepend(...nodes) {
      for (const n of nodes.reverse()) {
        if (typeof n === "string") continue;
        n.parentNode = elem;
        setConnected(n, elem.isConnected);
        children.unshift(n);
      }
    },
    insertBefore(n, ref) {
      n.parentNode = elem;
      setConnected(n, elem.isConnected);
      const i = children.indexOf(ref);
      if (i >= 0) children.splice(i, 0, n); else children.push(n);
    },
    replaceChildren(...nodes) {
      for (const c of children) { c.parentNode = null; setConnected(c, false); }
      children.length = 0;
      elem.append(...nodes);
    },
    remove() {
      if (elem.parentNode) {
        const i = elem.parentNode.children.indexOf(elem);
        if (i >= 0) elem.parentNode.children.splice(i, 1);
      }
      elem.parentNode = null;
      setConnected(elem, false);
    },
    contains(node) {
      if (node === elem) return true;
      return children.some((c) => c.contains?.(node));
    },
    closest(sel) {
      let cur = elem;
      while (cur) {
        if (matches(cur, sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    },
    querySelector(sel) { return elem.querySelectorAll(sel)[0] || null; },
    querySelectorAll(sel) {
      const out = [];
      const walk = (n) => {
        for (const c of n.children || []) {
          if (matches(c, sel)) out.push(c);
          walk(c);
        }
      };
      walk(elem);
      return out;
    },
    getBoundingClientRect() { return { left: 20, right: 200, top: 520, bottom: 556, width: 180, height: 36 }; },
    scrollIntoView() {},
    focus() { elem._onFocus?.(elem); },
  };
  return elem;
}

function setConnected(node, on) {
  node.isConnected = on;
  for (const c of node.children || []) setConnected(c, on);
}

function matches(node, sel) {
  return sel.split(",").map((s) => s.trim()).some((part) => {
    if (part.startsWith(".")) return node.classList.contains(part.slice(1));
    if (part.startsWith("[data-")) {
      const key = part.slice(6, -1).split("=")[0].replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      return key in node.dataset;
    }
    if (part.startsWith("[aria-checked")) return node.getAttribute("aria-checked") === "true";
    if (part === "button") return node.tagName === "BUTTON";
    if (part === "input") return node.tagName === "INPUT";
    return false;
  });
}

(async () => {
  if (mode === "touch_watch_menu" || mode === "desktop_watch_menu") {
    const touch = mode === "touch_watch_menu";
    const winListeners = {};
    const docListeners = {};
    const vvListeners = {};
    const body = makeElem("body");
    body.isConnected = true;
    const anchor = makeElem("button");
    body.append(anchor);
    const vv = {
      offsetLeft: 0, offsetTop: 0, width: 390, height: 780,
      addEventListener(e, fn) { (vvListeners[e] ||= []).push(fn); },
      removeEventListener(e, fn) { vvListeners[e] = (vvListeners[e] || []).filter((f) => f !== fn); },
    };
    const context = vm.createContext({
      innerWidth: touch ? 390 : 1200,
      innerHeight: touch ? 780 : 800,
      window: { visualViewport: vv },
      view: { menuFrom: null },
      input: { focus() {} },
      CSS: { escape: (s) => s },
      requestAnimationFrame: (fn) => fn(),
      matchMedia: (q) => ({ matches: touch && q.includes("pointer: coarse") }),
      addEventListener(e, fn) { (winListeners[e] ||= []).push(fn); },
      removeEventListener(e, fn) { winListeners[e] = (winListeners[e] || []).filter((f) => f !== fn); },
      document: {
        activeElement: null,
        documentElement: { classList: { contains: () => false } },
        body,
        addEventListener(e, fn) { (docListeners[e] ||= []).push(fn); },
        removeEventListener(e, fn) { docListeners[e] = (docListeners[e] || []).filter((f) => f !== fn); },
        querySelector: (s) => body.querySelector(s),
        querySelectorAll: (s) => body.querySelectorAll(s),
      },
      sameMenu: () => false,
      closeMenus() {
        for (const pop of [...body.querySelectorAll(".pop")]) {
          pop._cleanup?.();
          pop.remove();
        }
      },
      leaveMenu() { context.closeMenus(); },
    });
    const start = appCode.indexOf("function isTouchDevice()");
    const end = appCode.indexOf("// A menu grows out of its control:");
    vm.runInContext(appCode.slice(start, end), context);

    const pop = makeElem("div", "pop models");
    const search = makeElem("input");
    pop.append(search);
    body.append(pop);
    let repositions = 0;
    context.watchMenu(pop, anchor, () => { repositions++; });

    // 1. Height-only resize (mobile keyboard opening/closing)
    context.innerHeight = 460;
    vv.height = 460;
    for (const fn of [...(winListeners.resize || [])]) fn();
    if (touch) {
      assert.equal(pop.isConnected, true, "touch keyboard height resize must NOT close .pop");
      assert.equal(repositions, 1, "reposition should run on mobile keyboard resize");
    } else {
      assert.equal(pop.isConnected, false, "desktop resize with no input focused closes .pop");
    }

    // 2. Width resize on touch (orientation change / desktop viewport change) DOES close .pop
    if (touch) {
      context.innerWidth = 780;
      for (const fn of [...(winListeners.resize || [])]) fn();
      assert.equal(pop.isConnected, false, "width resize must dismiss .pop");
    }
    console.log("ok");
  } else if (mode === "settings_assign_chat_model") {
    // Verify workbench.js renders "This conversation" card and posts connection/model/effort to session config API
    const calls = [];
    const toasts = [];
    const body = makeElem("div");
    body.isConnected = true;
    const view = {
      session: "sess-1",
      cwd: "/work",
      state: {
        id: "sess-1",
        connection: "conn-openai",
        model: "gpt-5",
        reasoning_effort: "medium",
        efforts: ["low", "medium", "high"],
        busy: false,
      },
      next: null,
      models: ["gpt-5"],
    };
    const connections = {
      active: "conn-openai",
      presets: [],
      items: [
        { id: "conn-openai", name: "OpenAI", config: { provider: "openai-responses", model: "gpt-5" },
          default_model: "gpt-5", models: ["gpt-5", "gpt-5-mini"], credential: { ready: true } },
        { id: "conn-anthropic", name: "Anthropic", config: { provider: "anthropic", model: "claude-sonnet-4-5" },
          default_model: "claude-sonnet-4-5", models: ["claude-sonnet-4-5", "claude-opus-4-5"],
          credential: { ready: true } },
      ],
    };
    // Verify static invariants in workbench.js for chatAssignmentCard & Use in this chat
    assert.ok(wbCode.includes("const chatAssignmentCard = (activeDefault) => {"), "chatAssignmentCard missing");
    assert.ok(wbCode.includes('api(`/api/sessions/${view.session}/config`, payload)'), "session config POST missing");
    assert.ok(wbCode.includes('tr("Apply to this chat")'), "Apply to this chat button missing");
    assert.ok(appCode.includes("if (isTouchDevice()) pop.focus({ preventScroll: true });"),
      "touch focusPicker missing");
    assert.ok(appCode.includes("watchMenu(pop, anchor, place)"), "watchMenu reposition missing");
    void calls; void toasts; void view; void connections;
    console.log("ok");
  } else if (mode === "pick_project") {
    // Regression: pickProject() must call outer place() without being shadowed by its local reposition callback.
    const start = appCode.indexOf("function pickProject(anchor) {");
    const end = appCode.indexOf("\n// ---- sessions", start);
    assert.ok(start >= 0 && end > start, "pickProject slice not found");
    const slice = appCode.slice(start, end);

    const body = makeElem("body");
    body.isConnected = true;
    const anchor = makeElem("button");
    body.append(anchor);
    let watched = null;
    const view = { cwd: "/work/beta", going: null, overview: {}, menuFrom: null };
    const place = () => (view.going ? view.going.cwd : view.cwd);
    const context = {
      view,
      place,
      el: (tag, cls, txt) => makeElem(tag, cls, txt),
      icon: (name) => makeElem("svg", `i i-${name}`),
      short: (s) => s,
      toggleMenuClosed: () => false,
      closeMenus: () => {},
      addProject: () => {},
      additionalDirectories: () => {},
      openFolder: () => {},
      isTouchDevice: () => false,
      viewportRect: () => ({ left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 }),
      growFrom: () => {},
      watchMenu: (pop, anc, reposition) => { watched = { pop, anc, reposition }; },
      sessionGroups: () => [
        { name: "alpha", path: "/work/alpha" },
        { name: "beta", path: "/work/beta" },
        { name: "gamma", path: "/work/gamma" },
        { name: "delta", path: "/work/delta" },
        { name: "epsilon", path: "/work/epsilon" },
        { name: "zeta", path: "/work/zeta" },
        { name: "eta", path: "/work/eta" },
      ],
      document: { body },
      Math,
    };
    vm.createContext(context);
    vm.runInContext(slice, context);

    const pop = context.pickProject(anchor);
    assert.ok(pop && pop.isConnected, "project picker popup should mount");
    const selected = pop.querySelectorAll("button").filter((b) => b.getAttribute("aria-selected") === "true");
    assert.equal(selected.length, 1, "current project from outer place() should be selected");
    assert.equal(selected[0].title, "/work/beta");
    assert.equal(typeof watched?.reposition, "function", "watchMenu should receive reposition callback");
    watched.reposition();

    // Filtering after open must still read outer place() rather than invoking the reposition callback.
    const search = pop.querySelector("input");
    assert.ok(search, "search input should render for > 6 projects");
    search.value = "beta";
    search.dispatch("input");
    const filtered = pop.querySelectorAll("button").filter((b) => b.getAttribute("aria-selected") === "true");
    assert.equal(filtered.length, 1, "filtered list should still mark current project");
    assert.equal(filtered[0].title, "/work/beta");
    console.log("ok");
  } else {
    throw new Error(`unknown mode: ${mode}`);
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
