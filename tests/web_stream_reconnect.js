"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const mode = process.argv[2];
const app = fs.readFileSync(process.argv[3], "utf8");
const tick = () => new Promise((resolve) => setImmediate(resolve));

function createHarness() {
  const requests = [], streams = [], shown = [], draws = [];
  const view = {
    session: null, cwd: "/work", images: [], files: [], commands: [], sidebar: null, state: null,
    stream: null, overview: null, userMessages: new Set(), tool: null, lastSeq: null,
    lastStreamAt: 0, streamWatch: null, assetTicket: "", assetTimer: null, reconnecting: false,
  };
  let visible = [];
  const classList = { add() {}, remove() {}, toggle() {} };
  const input = { value: "", focus() {} };
  const node = { focus() {}, classList, querySelectorAll: () => [] };
  const ES = class {
    constructor(url) {
      this.url = url;
      this.closed = false;
      this.readyState = 1;
      this._listeners = {};
      streams.push(this);
    }
    addEventListener(name, fn) { (this._listeners[name] ||= []).push(fn); }
    fire(name, payload = {}) { for (const fn of this._listeners[name] || []) fn(payload); }
    close() { this.closed = true; this.readyState = 2; }
    emit(event) { this.onmessage({ data: JSON.stringify(event) }); }
  };
  ES.CONNECTING = 0;
  ES.OPEN = 1;
  ES.CLOSED = 2;

  const context = vm.createContext({
    view, input, console, setTimeout, clearTimeout, AbortController, changedTimer: 0,
    window: { freehandAuthHeaders: () => ({}) },
    authURL: (path) => `${path}${path.includes("?") ? "&" : "?"}ticket=${view.assetTicket || "t1"}`,
    scheduleAssetTicket() {},
    localStorage: { getItem() { return null; }, setItem() {} },
    $: (id) => (id === "input" ? input : node),
    api(url) { return new Promise((resolve, reject) => requests.push({ url, resolve, reject, done: false })); },
    EventSource: ES,
    history: { replaceState() {}, pushState() {} },
    location: { pathname: "/", hash: "" },
    log: {
      classList,
      replaceChildren(...nodes) { visible = nodes[0]?.children || nodes; },
      append(...nodes) { visible.push(...nodes); },
      querySelector() { return null; }, querySelectorAll() { return []; },
    },
    welcome: () => "welcome", drawThumbs() {}, grow() {}, setWorking() {}, closeDrawer() {}, hidePopup() {},
    markSeen() {}, drawSessions() {}, refreshChanged() {}, applyTheme() {}, drawModel() {}, drawRetry() {},
    drawProjectName() {}, clearRetry() {}, atWork: (s) => Boolean(s && (s.busy || s.elsewhere)),
    URLSearchParams, closeBlocks() {}, endGroup() {}, foldTurn() {}, foldPart() {}, toBottom() {},
    ensureLive() {}, foldLive() {}, nearBottom: () => true, syncLatest() {}, syncOutbox() {},
    removeWaiting() {}, pendingAttachments: () => [], add(n) { visible.push(n); return n; },
    userNode(e) { return { ...e, dataset: {}, classList }; },
    setState(s) { view.state = s; }, syncModels() {}, setChanges(d) { view.changes = d; },
    setStopping() {}, findAgain() {},
    drawHistory(events) {
      draws.push(events);
      visible = Array.from(events);
      const last = events.at(-1);
      view.tool = last?.type === "tool" && !last.done ? { live: "", output: { textContent: "" } } : null;
    },
    show(ev) {
      shown.push(ev);
      if (ev.type === "user" && ev.n != null) view.userMessages.add(ev.n);
      if (ev.type === "tool_output" && view.tool) {
        view.tool.live += ev.delta;
        view.tool.output.textContent = view.tool.live;
      }
      if (ev.state && !ev._snapshotApplied) view.state = ev.state;
    },
    document: { hidden: false, querySelector() { return null; }, createDocumentFragment: () => ({ children: [] }) },
    dialog: { open: false }, notice() {}, guard: (fn) => (...args) => fn(...args),
    addEventListener() {}, backlog: { at: -1 }, clipTitle: (t) => String(t || ""),
    freshly() {}, settle: (fn) => fn(), pickerName: () => "", loadCommands() {}, prefetchModels() {},
    queueMicrotask, dispatchEvent() {}, Event: class {},
  });

  const sessionStatus = app.indexOf("const seen =");
  vm.runInContext(app.slice(app.indexOf("const place ="), app.indexOf("const locationBody =")), context);
  vm.runInContext(app.slice(app.indexOf("const recall ="), app.indexOf("view.folded =")), context);
  vm.runInContext(app.slice(app.indexOf("async function loadOverview("), sessionStatus), context);
  vm.runInContext(app.slice(app.indexOf("function hasDraft("), app.indexOf("function sessionRow(")), context);
  vm.runInContext(app.slice(app.indexOf("// ---- sessions"), app.indexOf("// ---- the composer")), context);
  vm.runInContext(app.slice(app.indexOf("function resumeStream("), app.indexOf("// Back to the page:")), context);

  function req(prefix) {
    const r = requests.find((e) => e.url.startsWith(prefix) && !e.done);
    assert.ok(r, `missing request starting with ${prefix}; got ${requests.map((e) => e.url)}`);
    r.done = true;
    return r;
  }
  return { context, view, requests, streams, shown, draws, req };
}

(async () => {
  if (mode === "mid_stream_connect") {
    const h = createHarness();
    const opening = h.context.openSession("s1");
    await tick();
    h.req("/api/sessions/s1?history=recent").resolve({
      state: { id: "s1", cwd: "/work", busy: true },
      history: [{ type: "user", text: "hi", n: 0 }, { type: "tool", name: "bash", done: false }],
      said: "answer so far",
      said_turn: 1,
      live: {
        turn: 1,
        blocks: [
          { type: "reasoning", text: "thinking part 1", done: true },
          { type: "text", text: "answer so far", done: false },
        ],
        tool_output: "line 1\nline 2\n",
        user: null,
      },
      seq: 12,
      asset_ticket: "t1",
    });
    await tick();
    assert.equal(h.view.lastSeq, 12);
    assert.deepEqual(
      h.shown.map((e) => [e.type, e.delta || null, Boolean(e.buffered)]),
      [
        ["reasoning", "thinking part 1", true],
        ["block_end", null, false],
        ["text", "answer so far", true],
        ["tool_output", "line 1\nline 2\n", false],
      ],
    );
    assert.equal(h.view.tool.live, "line 1\nline 2\n");
    h.streams[0].emit({ type: "hello", resumed: true, seq: 12, state: { id: "s1", cwd: "/work", busy: true } });
    await opening;
    h.streams[0].emit({ type: "tool_output", delta: "line 3\n", seq: 13 });
    assert.equal(h.view.tool.live, "line 1\nline 2\nline 3\n");
    assert.equal(h.view.lastSeq, 13);
  } else if (mode === "closed_reconnect_preserves_dom") {
    const h = createHarness();
    const opening = h.context.openSession("s1");
    await tick();
    h.req("/api/sessions/s1?history=recent").resolve({
      state: { id: "s1", cwd: "/work", busy: true },
      history: [{ type: "user", text: "hi", n: 0 }],
      said: "", seq: 3, asset_ticket: "t1",
    });
    await tick();
    h.streams[0].emit({ type: "hello", resumed: true, seq: 3, state: { id: "s1", cwd: "/work", busy: true } });
    await opening;
    h.streams[0].emit({ type: "reasoning", delta: "step 1", seq: 4 });
    h.streams[0].emit({ type: "text", delta: "hello ", seq: 5 });
    assert.equal(h.draws.length, 1);
    assert.equal(h.view.lastSeq, 5);

    // Simulate mobile sleep closing the EventSource, then waking back up via resumeStream().
    h.streams[0].close();
    h.context.resumeStream();
    assert.equal(h.streams.length, 2);
    assert.ok(h.streams[1].url.includes("?after=5"), h.streams[1].url);
    assert.equal(h.draws.length, 1, "DOM must not be wiped when resuming from lastSeq");
    assert.equal(h.requests.filter((r) => r.url.startsWith("/api/sessions/s1?")).length, 1);

    // Server replays seq 6..7 after hello(seq=7, resumed=true), plus a duplicate seq 5 that must be ignored.
    h.streams[1].emit({ type: "hello", resumed: true, seq: 7, state: { id: "s1", cwd: "/work", busy: true } });
    h.streams[1].emit({ type: "text", delta: "DUPLICATE", seq: 5 });
    h.streams[1].emit({ type: "reasoning", delta: " step 2", seq: 6 });
    h.streams[1].emit({ type: "text", delta: "world", seq: 7 });
    h.streams[1].emit({ type: "text", delta: "!", seq: 8 });
    const deltas = h.shown.filter((e) => e.type === "text" || e.type === "reasoning")
      .map((e) => [e.type, e.delta, Boolean(e.buffered)]);
    assert.deepEqual(deltas, [
      ["reasoning", "step 1", false],
      ["text", "hello ", false],
      ["reasoning", " step 2", true],
      ["text", "world", true],
      ["text", "!", false],
    ]);
    assert.equal(h.view.lastSeq, 8);
  } else if (mode === "overflow_snapshot_hydrates_live") {
    const h = createHarness();
    const opening = h.context.openSession("s1");
    await tick();
    h.req("/api/sessions/s1?history=recent").resolve({
      state: { id: "s1", cwd: "/work", busy: true },
      history: [{ type: "user", text: "hi", n: 0 }],
      said: "", seq: 2, asset_ticket: "t1",
    });
    await tick();
    h.streams[0].emit({ type: "hello", resumed: true, seq: 2, state: { id: "s1", cwd: "/work", busy: true } });
    await opening;
    h.streams[0].close();
    h.context.resumeStream();
    h.shown.length = 0;

    // Server buffer overflowed -> hello sends full snapshot including in-flight reasoning & text.
    h.streams[1].emit({
      type: "hello",
      resumed: false,
      seq: 5000,
      state: { id: "s1", cwd: "/work", busy: true },
      snapshot: {
        history: [{ type: "user", text: "hi", n: 0 }],
        said: "halfway ",
        said_turn: 1,
        live: {
          turn: 1,
          blocks: [
            { type: "reasoning", text: "deep thought", done: true },
            { type: "text", text: "halfway ", done: false },
          ],
          tool_output: "",
          user: null,
        },
        seq: 5000,
      },
    });
    h.streams[1].emit({ type: "text", delta: "done", seq: 5001 });
    assert.equal(h.view.lastSeq, 5001);
    assert.deepEqual(
      h.shown.filter((e) => e.type === "reasoning" || e.type === "text" || e.type === "block_end")
        .map((e) => [e.type, e.delta || null, Boolean(e.buffered)]),
      [
        ["reasoning", "deep thought", true],
        ["block_end", null, false],
        ["text", "halfway ", true],
        ["text", "done", false],
      ],
    );
  } else if (mode === "stale_zombie_socket_reconnects") {
    const h = createHarness();
    const opening = h.context.openSession("s1");
    await tick();
    h.req("/api/sessions/s1?history=recent").resolve({
      state: { id: "s1", cwd: "/work", busy: true },
      history: [{ type: "user", text: "hi", n: 0 }],
      said: "", seq: 10, asset_ticket: "t1",
    });
    await tick();
    h.streams[0].emit({ type: "hello", resumed: true, seq: 10, state: { id: "s1", cwd: "/work", busy: true } });
    await opening;
    // Ping keeps socket fresh -> resumeStream does NOT reconnect.
    h.view.lastStreamAt = Date.now() - 40000;
    h.streams[0].fire("ping");
    h.context.resumeStream();
    assert.equal(h.streams.length, 1);

    // Without ping for > 25s (zombie-OPEN after mobile wake) -> resumeStream reconnects non-destructively.
    h.view.lastStreamAt = Date.now() - 30000;
    h.context.resumeStream();
    assert.equal(h.streams.length, 2);
    assert.equal(h.streams[0].closed, true);
    assert.ok(h.streams[1].url.includes("?after=10"));
  } else {
    throw new Error(`unknown mode: ${mode}`);
  }
  console.log("ok");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
