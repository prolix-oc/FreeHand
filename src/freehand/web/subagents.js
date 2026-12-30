// Subagent navigation, recursive tree drawer, inline spawn cards, and sidebar tree sync.
"use strict";
(() => {
  const TOOL_NAMES = new Set(["spawn_subagent", "list_subagents", "wait_subagent", "stop_subagent", "set_system_prompt"]);
  const cache = new Map();       // root_id or session_id -> tree payload
  const expanded = new Set();     // "${scope}:${sid}" entries expanded in the sidebar
  const autoExpanded = new Set(); // subagent session IDs whose root was already revealed on open
  const pending = new Map();      // sid -> in-flight promise

  const expandKey = (sid, scope = "list") => `${scope || "list"}:${sid}`;

  function hasExpandedInstance(sid) {
    const suffix = `:${sid}`;
    for (const key of expanded) {
      if (key.endsWith(suffix)) return true;
    }
    return false;
  }

  function defaultScopeFor(rootId) {
    const loose = view.overview?.no_project?.sessions;
    if (Array.isArray(loose) && loose.some((s) => s.id === rootId)) return "conversations";
    return "projects";
  }

  function autoExpandRoot(rootId, activeSid) {
    if (!rootId || (activeSid && autoExpanded.has(activeSid))) return;
    if (activeSid) autoExpanded.add(activeSid);
    if (hasExpandedInstance(rootId)) return;
    // Prefer the project/conversation row over the Pinned duplicate when revealing an active subagent.
    const wraps = [...document.querySelectorAll(".sub-row-group[data-root-session]")]
      .filter((wrap) => wrap.dataset.rootSession === rootId);
    const primary = wraps.find((wrap) => wrap.dataset.expandScope !== "pinned") || wraps[0];
    expanded.add(primary?.dataset.expandKey || expandKey(rootId, defaultScopeFor(rootId)));
  }
  let refreshTimer = 0;
  let clockTimer = 0;
  let lastSession = null;

  const label = (text) => (window.freehandI18n ? window.freehandI18n.translate(text) : text);

  const shortClock = (since) => {
    const t = Math.max(0, Math.floor(Date.now() / 1000 - since));
    const pad = (n) => String(n).padStart(2, "0");
    return t < 60 ? `${t}s` : t < 3600 ? `${Math.floor(t / 60)}:${pad(t % 60)}`
      : `${Math.floor(t / 3600)}:${pad(Math.floor(t / 60) % 60)}:${pad(t % 60)}`;
  };

  const statusKind = (node) => {
    if (!node) return "idle";
    if (node.busy || node.status === "running") return "working";
    if (["error", "failed", "interrupted", "timeout"].includes(node.status)) return "failed";
    if (["replied", "done"].includes(node.status)) return "done";
    return "idle";
  };

  const statusLabel = (node) => {
    const st = node?.busy ? "running" : (node?.status || "idle");
    return ({
      running: label("Running"),
      replied: label("Done"),
      done: label("Done"),
      error: label("Failed"),
      failed: label("Failed"),
      interrupted: label("Stopped"),
      timeout: label("Timed out"),
      idle: label("Idle"),
    })[st] || st.replace(/_/g, " ");
  };

  const previewText = (item) => {
    if (!item) return "";
    if (item.last_turn?.text) return String(item.last_turn.text);
    if (item.busy && item.doing) {
      return String(item.doing.label || item.doing.text || item.doing.kind || label("Working…"));
    }
    return "";
  };

  const flattenTree = (node, out = new Map()) => {
    if (!node || !node.id) return out;
    out.set(node.id, node);
    for (const child of node.children || []) flattenTree(child, out);
    return out;
  };

  const storeTree = (data) => {
    if (!data) return;
    if (data.root_id) cache.set(data.root_id, data);
    if (data.session_id) cache.set(data.session_id, data);
    if (data.tree) {
      for (const id of flattenTree(data.tree).keys()) cache.set(id, data);
    }
  };

  const currentTree = (sid = view.session) => (sid ? cache.get(sid) || null : null);

  const nodeById = (id, sid = view.session) => {
    const data = currentTree(sid) || cache.get(id);
    if (!data?.tree) return null;
    return flattenTree(data.tree).get(id) || null;
  };

  const makeDot = (kind) => {
    const dot = el("span", `sub-dot ${kind}`);
    if (kind === "working") dot.style.animationDelay = `-${(Date.now() % 5200) / 1000}s`;
    dot.setAttribute("role", "img");
    dot.setAttribute("aria-label", statusLabel({ status: kind === "working" ? "running" : kind }));
    return dot;
  };

  // ---- header button + ancestor breadcrumb ------------------------------------------------------------------------
  const headerBtn = el("button", "subagents-chip");
  headerBtn.id = "subagents-btn";
  headerBtn.type = "button";
  headerBtn.hidden = true;
  headerBtn.addEventListener("click", () => {
    if (view.drawer === "subagents") closeDrawer();
    else openDrawerView();
  });
  const headTools = document.querySelector("#head .head-tools");
  if (headTools) headTools.before(headerBtn);

  const isOverlayDrawer = () => typeof innerWidth === "number" && innerWidth <= 760;

  async function navigate(id, { preserveDrawer = false } = {}) {
    const same = !id || id === view.session;
    const appEl = $("app");
    if (appEl?.classList.contains("nav")) {
      appEl.classList.remove("nav");
      if (typeof drawSideButtons === "function") drawSideButtons({ navigating: !same });
    }
    if (same) {
      if (isOverlayDrawer() && view.drawer === "subagents" && typeof closeDrawer === "function") closeDrawer();
      return;
    }
    // Never keep a full-screen mobile drawer covering the conversation the person just navigated to.
    const keepDrawer = preserveDrawer && !isOverlayDrawer();
    await guard(openSession)(id);
    if (keepDrawer) openDrawerView();
  }

  function drawHeader() {
    const st = view.state;
    const counts = st?.subagent_counts || currentTree()?.counts || { total: 0, running: 0, failed: 0 };
    const ancestors = Array.isArray(st?.ancestors) ? st.ancestors : [];
    const rootTree = currentTree()?.tree;
    const rootTotal = rootTree?.subagent_counts?.total ?? counts.total ?? 0;
    const rootRunning = rootTree?.subagent_counts?.running ?? counts.running ?? 0;
    const showBtn = Boolean(st && (rootTotal > 0 || ancestors.length > 0));
    headerBtn.hidden = !showBtn;
    if (showBtn) {
      headerBtn.replaceChildren();
      if (rootRunning > 0) headerBtn.append(makeDot("working"));
      else headerBtn.append(icon("agents"));
      if (rootRunning > 0) {
        headerBtn.append(el("span", "sub-chip-count", `${rootRunning}/${rootTotal}`));
      } else {
        const word = rootTotal === 1 ? "subagent" : "subagents";
        const text = el("span", "sub-chip-label");
        text.append(el("span", "sub-chip-count", String(rootTotal)), el("span", "sub-chip-word", ` ${word}`));
        headerBtn.append(text);
      }
      headerBtn.classList.toggle("active", view.drawer === "subagents");
      headerBtn.setAttribute("aria-pressed", String(view.drawer === "subagents"));
      headerBtn.title = "Browse subagent tree and live previews";
    }

    const crumb = $("crumb");
    if (!crumb) return;
    if (ancestors.length > 0) {
      crumb.classList.add("subagent-crumbs");
      crumb.classList.remove("raw");
      crumb.replaceChildren();
      const collapse = ancestors.length > 2;
      ancestors.forEach((anc, i) => {
        const mid = collapse && i > 0 && i < ancestors.length - 1;
        if (collapse && i === 1) {
          const dots = el("button", "crumb-ellipsis", "…");
          dots.type = "button";
          dots.title = "Show full subagent lineage";
          dots.setAttribute("aria-label", dots.title);
          dots.addEventListener("click", openDrawerView);
          crumb.append(dots, el("span", "crumb-sep crumb-ellipsis", "›"));
        }
        const link = el("button", `crumb-link raw${mid ? " crumb-mid" : ""}`, anc.title || anc.id);
        link.type = "button";
        link.title = `Open ${anc.title || anc.id}`;
        link.addEventListener("click", () => navigate(anc.id));
        crumb.append(link, el("span", `crumb-sep${mid ? " crumb-mid" : ""}`, "›"));
      });
      const badge = el("span", "subagent-depth", ancestors.length > 1
        ? `Subagent · L${ancestors.length}`
        : "Subagent");
      crumb.append(badge);
    } else {
      crumb.classList.remove("subagent-crumbs");
    }
  }

  // ---- fetching + live sync ---------------------------------------------------------------------------------------
  async function loadTree(sid, { force = false } = {}) {
    if (!sid) return null;
    if (!force && pending.has(sid)) return pending.get(sid);
    const req = api(`/api/sessions/${sid}/subagents`)
      .then((data) => {
        storeTree(data);
        if (sid === view.session && data.root_id && data.ancestors?.length) autoExpandRoot(data.root_id, sid);
        if (sid === view.session) {
          if (data.usage && view.state && view.state.id === sid) {
            view.state = { ...view.state, usage: data.usage };
            if (typeof drawMeter === "function") drawMeter();
          }
          drawHeader();
          syncInlineCards();
          if (view.drawer === "subagents") drawDrawer();
        }
        drawSidebarTrees();
        return data;
      })
      .catch(() => null)
      .finally(() => {
        if (pending.get(sid) === req) pending.delete(sid);
      });
    pending.set(sid, req);
    return req;
  }

  function invalidate(sid = view.session) {
    if (!sid) return;
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      loadTree(sid, { force: true });
    }, 100);
  }

  function onSessionOpened(data) {
    const sid = data?.state?.id;
    if (!sid) return;
    if (lastSession !== sid) {
      lastSession = sid;
      autoExpanded.delete(sid);
      if (data.state?.ancestors?.length) {
        autoExpandRoot(data.state.ancestors[0].id, sid);
      }
    }
    drawHeader();
    if (data.state?.subagent_counts?.total > 0 || data.state?.ancestors?.length > 0 || data.state?.subagent) {
      loadTree(sid, { force: true });
    }
  }

  function onEvent(ev) {
    if (!ev) return;
    if (ev.type === "subagents_changed") {
      if (view.state) {
        const patch = {};
        if (ev.counts && (!ev.source || ev.source !== view.session || ev.counts.total >= 0)) {
          patch.subagent_counts = ev.counts;
        }
        if (ev.usage) patch.usage = ev.usage;
        if (Object.keys(patch).length) view.state = { ...view.state, ...patch };
      }
      if (typeof drawMeter === "function") drawMeter();
      if (typeof refreshContextDrawer === "function") refreshContextDrawer();
      invalidate(view.session);
      if (typeof pollOverview === "function") pollOverview(true);
    } else if (ev.type === "idle" || ev.type === "turn_end") {
      if (view.state?.subagent_counts?.total > 0 || view.state?.ancestors?.length > 0) {
        invalidate(view.session);
      }
    }
  }

  // ---- drawer: recursive tree explorer ----------------------------------------------------------------------------
  function stopSubagent(targetId, includeDescendants = true) {
    const owner = currentTree()?.root_id || view.session || targetId;
    return api(`/api/sessions/${owner}/subagents/stop`, {
      id: targetId,
      include_descendants: includeDescendants,
    }).then(() => {
      invalidate(view.session || owner);
      if (typeof pollOverview === "function") pollOverview(true);
    });
  }

  function treeNodeEl(node, { depth = 0, compact = false, preserveDrawer = true } = {}) {
    const wrap = el("div", `sub-tree-item${compact ? " compact" : ""}`);
    const row = el("div", `sub-node${node.id === view.session ? " current" : ""}`);
    row.setAttribute("role", "button");
    row.tabIndex = 0;
    if (node.id === view.session) row.setAttribute("aria-current", "page");
    row.dataset.subagentNode = node.id;

    const kind = statusKind(node);
    const head = el("div", "sub-node-head");
    const title = el("span", "sub-node-title", node.title || node.id);
    const side = el("span", "sub-node-side");
    if (node.busy && node.since) {
      const clock = el("span", "sub-clock", shortClock(node.since));
      clock.dataset.since = String(node.since);
      side.append(clock);
    } else if (node.depth === 0) {
      side.append(el("span", "sub-pill", "Root"));
    } else {
      side.append(el("span", `sub-status ${kind}`, statusLabel(node)));
    }
    head.append(makeDot(kind), title, side);

    const metaParts = [];
    if (node.model && typeof modelLabel === "function") metaParts.push(modelLabel(node.model));
    if (node.depth > 0 && node.prompt_source === "self") {
      metaParts.push(`Self-prompt: ${node.prompt_label || "Custom"}`);
    } else if (node.depth > 0 && node.prompt_source === "parent") {
      metaParts.push(`Prompt: ${node.prompt_label || "Custom"}`);
    }
    if (node.turns) metaParts.push(plural(node.turns, "turn"));
    if (node.context_tokens) {
      metaParts.push(node.context_window ? `${tokens(node.context_tokens)}/${tokens(node.context_window)}`
        : `${tokens(node.context_tokens)} ctx`);
    }
    if (node.cost != null && node.cost > 0) {
      metaParts.push(node.cost < 0.01 ? `$${node.cost.toFixed(4)}` : `$${node.cost.toFixed(2)}`);
    }
    const descCount = node.subagent_counts?.total || 0;
    if (descCount > 0) {
      const running = node.subagent_counts?.running || 0;
      metaParts.push(running > 0
        ? `${running}/${descCount} child running`
        : `${descCount} child`);
    }
    const meta = metaParts.length && !compact ? el("div", "sub-node-meta", metaParts.join(" · ")) : null;

    const preview = previewText(node);
    const prevEl = preview ? el("div", `sub-node-preview ${kind}`, preview) : null;

    const body = el("div", "sub-node-body");
    body.append(head);
    if (meta) body.append(meta);
    if (prevEl) body.append(prevEl);
    row.append(body);

    if (node.busy && !compact) {
      const stop = el("button", "icon sub-stop");
      stop.type = "button";
      stop.title = "Stop subagent";
      stop.setAttribute("aria-label", stop.title);
      stop.append(icon("stop"));
      stop.addEventListener("click", guard(async (event) => {
        event.stopPropagation();
        stop.disabled = true;
        await stopSubagent(node.id, true);
      }));
      row.append(stop);
    }

    const go = () => navigate(node.id, { preserveDrawer });
    row.addEventListener("click", (event) => {
      if (!event.target.closest("button")) go();
    });
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        go();
      } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        const scope = compact ? $("sessions") : $("drawer-body");
        if (!scope) return;
        const sel = compact ? ".row, .sub-side-tree .sub-node" : ".sub-node";
        const nodes = [...scope.querySelectorAll(sel)];
        const at = nodes.indexOf(row);
        if (at < 0) return;
        event.preventDefault();
        const next = nodes[at + (event.key === "ArrowDown" ? 1 : -1)];
        if (next) next.focus();
        else if (compact && event.key === "ArrowUp") {
          const findInput = $("find");
          if (findInput && !findInput.parentNode?.hidden) findInput.focus();
        }
      }
    });

    wrap.append(row);
    if (Array.isArray(node.children) && node.children.length > 0) {
      const kids = el("div", "sub-children");
      for (const child of node.children) {
        kids.append(treeNodeEl(child, { depth: depth + 1, compact, preserveDrawer }));
      }
      wrap.append(kids);
    }
    return wrap;
  }

  function startClock() {
    if (clockTimer) return;
    clockTimer = setInterval(() => {
      if (view.drawer !== "subagents") {
        clearInterval(clockTimer);
        clockTimer = 0;
        return;
      }
      for (const node of $("drawer-body").querySelectorAll(".sub-clock[data-since]")) {
        node.textContent = shortClock(Number(node.dataset.since));
      }
    }, 1000);
  }

  function drawDrawer() {
    const data = currentTree();
    const tools = [];
    const refresh = el("button", "icon");
    refresh.type = "button";
    refresh.title = "Refresh subagents";
    refresh.setAttribute("aria-label", refresh.title);
    refresh.append(icon("refresh"));
    refresh.addEventListener("click", () => loadTree(view.session, { force: true }));
    tools.push(refresh);

    const rootRunning = data?.tree?.subagent_counts?.running || 0;
    if (rootRunning > 0 && data?.root_id) {
      const stopAll = el("button", "quiet", "Stop all");
      stopAll.type = "button";
      stopAll.addEventListener("click", guard(async () => {
        stopAll.disabled = true;
        await stopSubagent("", true);
      }));
      tools.push(stopAll);
    }

    const wrap = el("div", "sub-drawer");
    if (!data) {
      wrap.append(el("div", "empty", "Loading subagents…"));
    } else if (!data.tree || (!data.tree.children?.length && !data.ancestors?.length)) {
      wrap.append(panelEmpty("agents", "No subagents yet",
        "Subagents spawned by this session or its children appear here with live previews."));
    } else {
      const counts = data.tree.subagent_counts || { total: 0, running: 0, failed: 0 };
      const summary = el("div", "sub-summary", [
        `${counts.total} total`,
        counts.running ? `${counts.running} running` : "",
        counts.failed ? `${counts.failed} failed` : "",
      ].filter(Boolean).join(" · "));
      wrap.append(summary, treeNodeEl(data.tree, { preserveDrawer: true }));
    }
    const scrollTop = view.drawer === "subagents" ? $("drawer-body").scrollTop : 0;
    openDrawer("subagents", "Subagents", tools, [wrap]);
    $("drawer-body").scrollTop = scrollTop;
    if (rootRunning > 0) startClock();
  }

  function openDrawerView() {
    drawDrawer();
    if (view.session) loadTree(view.session, { force: true });
  }

  // ---- inline tool cards in #log ----------------------------------------------------------------------------------
  function buildTool(name, args) {
    const box = step("tool", "running subagent-step");
    const run = box.parentNode;
    if (!run.classList.contains("cmds")) {
      run.classList.add("cmds");
      run.open = true;
    }
    const summary = el("summary");
    const title = name === "spawn_subagent"
      ? (args?.title || String(args?.task || "").split("\n")[0].slice(0, 72) || "Subagent")
      : name === "wait_subagent" ? "Wait for subagent"
      : name === "stop_subagent" ? "Stop subagent"
      : name === "set_system_prompt" ? (args?.preset && !args?.system_prompt
        ? `Set system prompt (${args.preset})` : "Set tailored system prompt")
      : "List subagents";
    const labelWrap = el("span", "cmd description sub-tool-label");
    labelWrap.append(icon("agents"), el("span", "sub-tool-title", title));
    const status = el("span", "status", "running");
    summary.append(labelWrap, status);
    box.append(summary);

    const card = el("div", "sub-inline-card");
    const cardHead = el("div", "sub-inline-head");
    const cardPreview = el("div", "sub-inline-preview");
    const cardMeta = el("div", "sub-inline-meta");
    card.append(cardHead, cardPreview, cardMeta);
    card.hidden = true;
    box.append(card);

    const output = el("pre", "tool-output");
    output.tabIndex = 0;
    output.setAttribute("aria-label", "Subagent tool output");
    box.append(output);
    box.open = false;

    return {
      box, output, status, args, name, subagentTool: true, card, cardHead, cardPreview, cardMeta,
      labelWrap, command: title, started: Date.now(), at: view.clock, live: "",
    };
  }

  function fillCard(box, result) {
    if (!box) return;
    const card = box.querySelector(".sub-inline-card");
    if (!card) return;
    const targetId = result?.id || box.dataset.subagentId || "";
    const live = targetId ? nodeById(targetId) : null;
    const merged = live ? { ...result, ...live } : result;
    if (!merged || (!targetId && box.dataset.subagentTool !== "list_subagents")) {
      card.hidden = true;
      return;
    }
    if (targetId) box.dataset.subagentId = targetId;
    card.hidden = false;
    const head = card.querySelector(".sub-inline-head");
    const prev = card.querySelector(".sub-inline-preview");
    const meta = card.querySelector(".sub-inline-meta");

    head.replaceChildren();
    if (targetId) {
      const kind = statusKind(merged);
      head.append(makeDot(kind), el("span", "sub-inline-title", merged.title || targetId));
      const openBtn = el("button", "sub-open-btn", "Open →");
      openBtn.type = "button";
      openBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        navigate(targetId);
      });
      head.append(openBtn);
      const statusEl = box.querySelector(":scope > summary .status");
      if (statusEl) statusEl.textContent = statusLabel(merged);
      box.classList.toggle("running", Boolean(merged.busy));
      box.classList.toggle("failed", kind === "failed");
    } else if (Array.isArray(merged.subagents)) {
      head.append(el("span", "sub-inline-title", "Subagents snapshot"));
    }

    const preview = previewText(merged) || (merged.reply ? String(merged.reply).slice(0, 220) : "");
    prev.textContent = preview;
    prev.hidden = !preview;

    const parts = [];
    if (merged.model && typeof modelLabel === "function") parts.push(modelLabel(merged.model));
    if (merged.depth) parts.push(`L${merged.depth}`);
    const desc = merged.subagent_counts?.total || (Array.isArray(merged.children) ? merged.children.length : 0);
    if (desc > 0) {
      const running = merged.subagent_counts?.running || 0;
      parts.push(running > 0
        ? `↳ ${running}/${desc} subagents running`
        : `↳ ${desc} subagents`);
    }
    meta.textContent = parts.join(" · ");
    meta.hidden = !parts.length;
  }

  function finishTool(tool, data) {
    tool.box.dataset.subagentTool = tool.name;
    tool.box.classList.remove("running");
    const stopped = data.status === "stopped";
    tool.box.classList.toggle("stopped", stopped);
    tool.box.classList.toggle("failed", data.ok === false && !stopped);
    tool.status.textContent = data.status || "";
    const parsed = data.subagent_result || null;
    if (parsed && (tool.name === "spawn_subagent" || tool.name === "wait_subagent" || tool.name === "stop_subagent")) {
      const id = parsed.id || tool.args?.id || "";
      if (id) tool.box.dataset.subagentId = id;
      fillCard(tool.box, parsed);
      tool.box.open = data.ok === false;
      if (data.ok !== false && !view.replaying) {
        invalidate(view.session);
      }
    } else if (parsed && tool.name === "list_subagents") {
      fillCard(tool.box, parsed);
      tool.box.open = data.ok === false;
    } else if (parsed && tool.name === "set_system_prompt") {
      if (tool.card && data.ok !== false) {
        tool.card.hidden = false;
        tool.cardHead.replaceChildren(
          el("span", "sub-inline-title", `Adopted ${parsed.prompt_label || "Custom"} system prompt`),
        );
        const reason = String(parsed.reason || "").trim();
        tool.cardPreview.textContent = reason;
        tool.cardPreview.hidden = !reason;
        tool.cardMeta.textContent = parsed.chars ? `${parsed.chars.toLocaleString()} chars · self-assigned` : "self-assigned";
        tool.cardMeta.hidden = false;
      }
      tool.box.open = data.ok === false;
      if (data.ok !== false && !view.replaying) {
        invalidate(view.session);
      }
    } else if (data.ok === false) {
      tool.box.open = true;
    }
    tool.output.textContent = data.output || (data.done === false ? "" : "(no output)");
  }

  function syncInlineCards() {
    for (const box of log.querySelectorAll(".subagent-step[data-subagent-id]")) {
      const id = box.dataset.subagentId;
      const node = nodeById(id);
      if (node) fillCard(box, node);
    }
  }

  // ---- sidebar expandable subagent trees --------------------------------------------------------------------------
  function decorateSidebarRow(row, s, scope = "list") {
    const preview = previewText(s);
    if (preview) {
      const line = el("span", "preview", preview);
      line.title = preview;
      row.append(line);
    }
    const counts = s.subagent_counts;
    if (counts && counts.total > 0) {
      const key = expandKey(s.id, scope);
      const wrap = el("div", "sub-row-group");
      wrap.dataset.rootSession = s.id;
      wrap.dataset.expandScope = scope || "list";
      wrap.dataset.expandKey = key;
      const toggle = el("button", `sub-badge${counts.running > 0 ? " running" : ""}`);
      toggle.type = "button";
      const isOpen = expanded.has(key);
      toggle.setAttribute("aria-expanded", String(isOpen));
      toggle.title = "Toggle subagents";
      const badgeLabel = counts.running > 0 ? `${counts.running}/${counts.total}` : String(counts.total);
      toggle.append(icon("chev"), el("span", "", badgeLabel));
      toggle.addEventListener("click", (event) => {
        event.stopPropagation();
        if (expanded.has(key)) expanded.delete(key);
        else {
          expanded.add(key);
          loadTree(s.id, { force: true });
        }
        renderSidebarTreeFor(wrap, s.id, key);
      });
      const meta = row.querySelector(".meta");
      if (meta) meta.before(toggle);
      else row.append(toggle);
      wrap.append(row);
      if (isOpen) {
        if (!cache.has(s.id)) loadTree(s.id);
        renderSidebarTreeFor(wrap, s.id, key);
      }
      return wrap;
    }
    return row;
  }

  function renderSidebarTreeFor(wrap, sid, key = wrap.dataset.expandKey || expandKey(sid)) {
    const isOpen = expanded.has(key);
    const toggle = wrap.querySelector(":scope > .row > .sub-badge");
    if (toggle) toggle.setAttribute("aria-expanded", String(isOpen));
    wrap.querySelector(":scope > .sub-side-tree")?.remove();
    if (!isOpen) return;
    const data = cache.get(sid);
    const box = el("div", "sub-side-tree");
    if (!data?.tree?.children?.length) {
      if (!data) box.append(el("div", "sub-side-empty", label("Loading…")));
      else return;
    } else {
      for (const child of data.tree.children) {
        box.append(treeNodeEl(child, { compact: true, preserveDrawer: false }));
      }
    }
    wrap.append(box);
  }

  function drawSidebarTrees() {
    for (const wrap of document.querySelectorAll(".sub-row-group[data-root-session]")) {
      const sid = wrap.dataset.rootSession;
      const key = wrap.dataset.expandKey || expandKey(sid);
      renderSidebarTreeFor(wrap, sid, key);
    }
  }

  window.freehandSubagents = {
    isTool: (name) => TOOL_NAMES.has(name),
    buildTool,
    finishTool,
    drawHeader,
    onSessionOpened,
    onEvent,
    invalidate,
    decorateSidebarRow,
    openDrawer: openDrawerView,
    navigate,
  };
})();
