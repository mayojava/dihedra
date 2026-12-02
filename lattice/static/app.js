"use strict";
(() => {
  const root = document.getElementById("lattice-app");
  const $ = (s) => root.querySelector(s),
    $$ = (s) => [...root.querySelectorAll(s)];
  const n = (x) => Number(x).toLocaleString("en-US"),
    val = (x) => (x == null ? "—" : Number(x).toPrecision(6)),
    signed = (x) => (x == null ? "nonfinite" : (x >= 0 ? "+" : "") + val(x));
  const S = {
    models: [],
    model: null,
    tensors: [],
    tensor: null,
    layer: null,
    view: "explore",
    display: "map",
    prefix: [],
    row: 0,
    col: 0,
    r0: 0,
    c0: 0,
    tile: null,
    page: 0,
    total: 0,
    run: null,
    tokens: [],
    tokenIndex: -1,
    source: null,
    seq: 0,
    compare: null,
    guided: true,
    runtime: null,
  };
  let tileVersion = 0,
    modelVersion = 0,
    scalarVersion = 0,
    queryVersion = 0,
    compareVersion = 0,
    downloadTimer = null,
    toastTimer = null,
    modalFocus = null;
  const busy = () =>
    S.run &&
    !["completed", "failed", "cancelled", "interrupted"].includes(S.run.status);
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function error(id, message) {
    const el = $(id);
    el.textContent = message || "";
    el.hidden = !message;
  }
  function toast(message) {
    $("#toast").textContent = message;
    $("#toast").hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => ($("#toast").hidden = true), 8000);
  }
  async function api(path, body, options = {}) {
    const response = await fetch("/api" + path, {
      credentials: "same-origin",
      ...options,
      ...(body === undefined
        ? {}
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }),
    });
    let data;
    try {
      data = await response.json();
    } catch {
      throw Error(`Server returned ${response.status}`);
    }
    if (!response.ok)
      throw Error(
        typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail || data),
      );
    return data;
  }
  const canonical = (t) => t.canonical_name || t.name;
  function deviceOptions() {
    const gguf = S.model?.format === "gguf";
    const metal = S.runtime?.gguf?.metal;
    for (const option of $("#device").options) {
      option.hidden = gguf
        ? !["auto", "cpu", "metal"].includes(option.value)
        : option.value === "metal";
      option.disabled =
        option.hidden ||
        (option.value === "metal" && metal?.available === false);
      if (option.value === "auto")
        option.textContent =
          gguf && metal?.available ? "Automatic · Metal" : "Automatic";
    }
    if ($("#device").selectedOptions[0].disabled) $("#device").value = "auto";
    devicePreview();
  }
  function devicePreview() {
    const gguf = S.model?.format === "gguf";
    $("#runtime-info").hidden = !gguf;
    if (!gguf) return;
    const metal = S.runtime?.gguf?.metal;
    const gpu = $("#device").value !== "cpu" && metal?.available;
    $("#runtime-info").dataset.accelerated = String(Boolean(gpu));
    $("#runtime-title").textContent = gpu
      ? `${metal.description} · Metal`
      : "Native CPU inference";
    $("#runtime-detail").textContent = gpu
      ? "Quantized inference on your GPU. Real attention maps remain available."
      : $("#device").value === "cpu"
        ? "CPU selected. Real attention maps remain available."
        : metal?.reason ||
          "Automatic checks for Metal when loading; CPU is available as a fallback.";
  }
  function runDevice(manifest) {
    if (!manifest) return;
    const label =
      { metal: "Metal", cpu: "CPU", mps: "MPS", cuda: "CUDA" }[
        manifest.device
      ] || manifest.device;
    $("#engine-status").textContent =
      `${label} · ${manifest.dtype.replace("torch.", "")}`;
    $("#engine-status").title = manifest.hardware?.description || label;
    $("#device-fallback").hidden = !manifest.fallback_reason;
    $("#device-fallback").textContent = manifest.fallback_reason
      ? `Running on CPU · ${manifest.fallback_reason}`
      : "";
  }
  const attention = new window.LatticeAttention({
    root,
    api,
    getModel: () => S.model,
    getLayer: () => S.layer,
    generate: () => navigate("playground"),
  });
  function persist() {
    try {
      localStorage.setItem(
        "lattice.selection",
        JSON.stringify({
          model: S.model?.id,
          tensor: S.tensor?.id,
          guided: S.guided,
          run: S.run?.id,
        }),
      );
    } catch {}
  }
  function saved() {
    try {
      return JSON.parse(localStorage.getItem("lattice.selection") || "{}");
    } catch {
      return {};
    }
  }
  function modal(open) {
    if (open) {
      modalFocus = document.activeElement;
      $("#model-modal").hidden = false;
      $("#model-path").focus();
      renderLibrary();
    } else {
      $("#model-modal").hidden = true;
      modalFocus?.focus();
    }
  }
  function renderLibrary() {
    const list = $("#library");
    list.replaceChildren();
    if (!S.models.length)
      list.append(
        node(
          "p",
          "Your library is empty. Open a file or folder above.",
          "la-small la-muted",
        ),
      );
    for (const m of S.models) {
      const b = node("button", null, "la-button la-full");
      b.append(
        node("strong", m.name),
        node(
          "span",
          `${n(m.tensor_count)} tensors · ${m.inference_ready ? "Inference ready" : "Inspection only"}`,
          "la-small la-muted",
        ),
      );
      b.onclick = () =>
        setModel(m.id)
          .then(() => modal(false))
          .catch((e) => error("#import-error", e.message));
      list.append(b);
    }
  }
  async function refreshModels() {
    S.models = await api("/models");
    const picker = $("#model-picker");
    picker.replaceChildren();
    if (!S.models.length) {
      const opt = node("option", "No model loaded");
      opt.value = "";
      picker.append(opt);
    }
    for (const m of S.models) {
      const opt = node("option", m.name);
      opt.value = m.id;
      picker.append(opt);
    }
    if (S.model) picker.value = S.model.id;
    renderLibrary();
  }
  async function setModel(id, preferred) {
    if (busy() && S.model?.id !== id)
      throw Error("Stop the active run before switching models.");
    const version = ++modelVersion;
    tileVersion++;
    scalarVersion++;
    queryVersion++;
    compareVersion++;
    const m = S.models.find((m) => m.id === id);
    if (!m) return;
    let tensors = [],
      offset = 0;
    do {
      const page = await api(
        `/models/${id}/tensors?limit=1000&offset=${offset}`,
      );
      if (version !== modelVersion) return;
      tensors.push(...page.items);
      offset += page.items.length;
      if (offset >= page.total || !page.items.length) break;
      if (offset >= 10000) {
        toast(
          "The layer browser shows the first 10,000 tensors. The Query workspace searches the full catalog.",
        );
        break;
      }
    } while (true);
    S.model = m;
    S.tensors = tensors;
    S.compare = null;
    S.page = 0;
    if (S.run && S.run.model_id !== id) {
      S.source?.close();
      S.source = null;
      S.run = null;
      S.tokens = [];
      S.tokenIndex = -1;
      $("#response").textContent = "";
      $("#metrics").replaceChildren();
      $("#manifest").textContent = "";
      $("#run-status").textContent = "No run selected for this model.";
      $("#engine-status").textContent =
        m.format === "gguf" ? "Native GGUF" : "Local inference";
      $("#device-fallback").hidden = true;
      $("#export").hidden = true;
      error("#run-error", "");
      attention.reset(null);
      renderTrace();
    }
    $("#model-picker").value = id;
    $("#model-dtype").textContent =
      m.format === "gguf" ? `GGUF · ${m.quantization}` : m.dtypes.join(" / ");
    $("#format-note").hidden = m.format !== "gguf";
    $("#format-note").textContent =
      "Quantized GGUF · Values are dequantized from stored blocks. A separate output head can increase the stored-element count.";
    $("#capture").disabled = m.format === "gguf";
    if (m.format === "gguf") $("#capture").checked = false;
    deviceOptions();
    $("#welcome").hidden = true;
    $("#workspaces").hidden = false;
    const config = m.config;
    $("#metadata").replaceChildren();
    for (const [v, label] of [
      [n(m.parameters), "stored parameters"],
      [n(m.tensor_count), "tensors"],
      [m.layers.length, "blocks"],
      [config.hidden_size || "—", "hidden size"],
      [
        config.num_attention_heads
          ? `${config.num_attention_heads} Q / ${config.num_key_value_heads || config.num_attention_heads} KV`
          : "—",
        "heads",
      ],
    ]) {
      const span = node("span");
      span.append(
        node("strong", String(v)),
        document.createTextNode(" " + label),
      );
      $("#metadata").append(span);
    }
    $("#footer-model").textContent =
      `${m.family} · ${(m.storage_bytes / 1024 ** 3).toFixed(2)} GiB on disk`;
    $("#inference-notice").textContent = m.inference_ready
      ? m.format === "gguf"
        ? "Standalone GGUF · native quantized inference with embedded tokenizer and real attention capture."
        : "Complete local checkpoint · weights are loaded into the inference worker on the first run."
      : m.inference_reasons.join(" ");
    $("#run").disabled = !m.inference_ready || busy();
    $("#model-picker").disabled = busy();
    const t =
      tensors.find((t) => t.id === preferred) ||
      tensors.find((t) =>
        canonical(t).includes("layers.3.mlp.up_proj.weight"),
      ) ||
      tensors.find((t) => t.component === "mlp") ||
      tensors[0];
    $("#layer-filter").value = "";
    $("#search").value = "";
    $("#family").value = "";
    await selectTensor(t);
    await refreshHistory();
    renderComparePicker();
    if (S.view === "attention") await attention.load(S.run);
    persist();
  }
  function renderBlocks() {
    const blocks = $("#blocks"),
      trace = $("#trace-layers");
    blocks.replaceChildren();
    trace.replaceChildren();
    const groups = [...S.model.layers];
    if (S.tensors.some((t) => t.layer === null)) groups.push(null);
    blocks.style.gridTemplateColumns = `repeat(${Math.min(24, Math.max(1, groups.length), Math.max(4, Math.floor(blocks.clientWidth / 32)))},minmax(0,1fr))`;
    for (const layer of groups) {
      const b = node(
        "button",
        layer === null ? "∗" : String(layer).padStart(2, "0"),
        "la-block",
      );
      b.setAttribute(
        "aria-label",
        layer === null ? "Other tensors" : `Block ${layer}`,
      );
      b.setAttribute("aria-pressed", String(layer === S.layer));
      b.onclick = () => {
        const suffix = canonical(S.tensor).replace(
          /^.*?(?:layers|h|blocks)\.\d+\./,
          "",
        );
        selectTensor(
          S.tensors.find(
            (t) => t.layer === layer && canonical(t).endsWith(suffix),
          ) ||
            S.tensors.find(
              (t) => t.layer === layer && canonical(t).includes("mlp.up_proj"),
            ) ||
            S.tensors.find((t) => t.layer === layer),
        ).catch((e) => toast(e.message));
      };
      blocks.append(b);
      if (layer !== null) {
        const tb = node("button", String(layer).padStart(2, "0"));
        tb.dataset.layer = layer;
        tb.setAttribute("aria-label", `Inspect captured block ${layer}`);
        tb.setAttribute("aria-pressed", String(layer === S.layer));
        tb.onclick = () => {
          S.layer = layer;
          renderTrace();
        };
        trace.append(tb);
      }
    }
    const flow = $("#flow");
    flow.replaceChildren();
    const family = S.model.family;
    if (["qwen2", "qwen3"].includes(family) && S.tensor.layer !== null) {
      flow.append(node("span", `Block ${S.tensor.layer}`, "la-mono"));
      for (const [label, part] of [
        ["RMSNorm", "input_layernorm.weight"],
        ["Attention", "self_attn.q_proj.weight"],
        ["⊕ Residual", null],
        ["RMSNorm", "post_attention_layernorm.weight"],
        ["SwiGLU MLP", "mlp.up_proj.weight"],
        ["⊕ Residual", null],
      ]) {
        flow.append(node("span", "→"));
        if (part) {
          const b = node("button", label);
          b.setAttribute(
            "aria-pressed",
            String(
              canonical(S.tensor).endsWith(part) ||
                (label === "Attention" && S.tensor.component === "attention") ||
                (label === "SwiGLU MLP" && S.tensor.component === "mlp"),
            ),
          );
          b.onclick = () =>
            selectTensor(
              S.tensors.find(
                (t) =>
                  t.layer === S.tensor.layer && canonical(t).endsWith(part),
              ),
            ).catch((e) => toast(e.message));
          flow.append(b);
        } else flow.append(node("span", label));
      }
    } else
      flow.append(node("span", `Stored tensor · ${S.tensor.name}`, "la-mono"));
  }
  async function selectTensor(t, coords) {
    if (!t) return;
    S.tensor = t;
    S.layer = t.layer;
    S.prefix = Array(Math.max(0, t.shape.length - 2)).fill(0);
    S.row = coords?.row || 0;
    S.col = coords?.col || 0;
    S.r0 = S.row;
    S.c0 = S.col;
    S.tile = null;
    S.compare = null;
    renderBlocks();
    const picker = $("#tensor-picker");
    picker.replaceChildren();
    for (const item of S.tensors.filter((x) => x.layer === t.layer)) {
      const opt = node(
        "option",
        item.name.replace(/^model\.layers\.\d+\./, ""),
      );
      opt.value = item.id;
      picker.append(opt);
    }
    if (!S.tensors.some((x) => x.id === t.id)) {
      const opt = node("option", t.name);
      opt.value = t.id;
      picker.append(opt);
    }
    picker.value = t.id;
    $("#tensor-name").textContent = t.name.replace(/^model\.layers\.\d+\./, "");
    $("#tensor-sub").textContent =
      `${t.name} · [${t.shape.map(n).join(" × ") || "scalar"}] · ${n(t.numel)} elements · ${t.dtype}`;
    $("#matrix-provenance").textContent = t.quantized
      ? `Dequantized ${t.dtype} · contiguous tile`
      : "Exact file values · contiguous tile";
    $("#analysis-name").textContent = t.name;
    $("#analysis-results").replaceChildren();
    $("#analysis-status").textContent = "";
    error("#analysis-error", "");
    $("#row").max = Math.max(0, t.rows - 1);
    $("#col").max = Math.max(0, t.cols - 1);
    $("#row").value = S.row;
    $("#col").value = S.col;
    const prefix = $("#prefix");
    prefix.replaceChildren();
    S.prefix.forEach((v, i) => {
      const label = node("label", `Axis ${i} index`);
      const input = node("input");
      input.type = "number";
      input.min = 0;
      input.max = t.shape[i] - 1;
      input.value = 0;
      input.onchange = () => {
        S.prefix[i] = Math.max(
          0,
          Math.min(t.shape[i] - 1, Math.floor(+input.value || 0)),
        );
        input.value = S.prefix[i];
        loadTile().catch((e) => error("#tile-error", e.message));
      };
      label.append(input);
      prefix.append(label);
    });
    let text =
      t.component === "mlp"
        ? "The feed-forward network transforms each token independently. Up and gate projections expand the hidden representation; the down projection returns it to the residual stream."
        : t.component === "attention"
          ? "These learned coefficients belong to an attention projection. Their values stay fixed during inference; activations depend on the prompt."
          : t.component === "normalization"
            ? "These learned normalization parameters help control the scale of the representation."
            : t.component === "embedding"
              ? "Each row maps a vocabulary token to a learned vector. A single coordinate is not a readable fact."
              : "These values are read directly from the selected tensor in your local file.";
    $("#explanation").replaceChildren(
      node("strong", "What you are looking at."),
      document.createTextNode(text),
    );
    $("#trace-layer").textContent =
      S.layer == null ? "No block selected" : `Block ${S.layer}`;
    persist();
    await loadTile();
    if (S.view === "compare") await loadComparison();
  }
  async function loadTile() {
    if (!S.tensor) return;
    const version = ++tileVersion,
      t = S.tensor;
    error("#tile-error", "");
    $("#window-label").textContent = "Reading model file…";
    try {
      const tile = await api(`/tensors/${t.id}/tile`, {
        row: S.r0,
        col: S.c0,
        rows: S.display === "values" ? 8 : 16,
        cols: S.display === "values" ? 6 : 24,
        prefix: S.prefix,
      });
      if (version !== tileVersion) return;
      S.tile = tile;
      drawMain();
      $("#window-label").textContent =
        `Rows ${tile.row}–${tile.row + tile.rows - 1} / ${n(t.rows)} · cols ${tile.col}–${tile.col + tile.cols - 1} / ${n(t.cols)}`;
      $("#mean").textContent = val(tile.stats.mean);
      $("#std").textContent = val(tile.stats.std);
      $("#count").textContent =
        `${n(tile.stats.finite)} / ${n(tile.stats.count)}`;
      $("#hist").replaceChildren();
      const max = Math.max(1, ...tile.histogram);
      for (const count of tile.histogram) {
        const b = node("b");
        b.style.height = `${Math.max(2, (count / max) * 100)}%`;
        $("#hist").append(b);
      }
      const table = $("#value-table");
      table.replaceChildren();
      const head = node("tr");
      head.append(node("th", "Row / col"));
      for (let c = 0; c < tile.cols; c++)
        head.append(node("th", String(tile.col + c)));
      table.append(head);
      tile.values.forEach((values, r) => {
        const tr = node("tr");
        const th = node("th", String(tile.row + r));
        th.scope = "row";
        tr.append(th);
        values.forEach((v, c) => {
          const td = node("td");
          const b = node("button", v === null ? "nonfinite" : String(v));
          b.onclick = () => selectCell(tile.row + r, tile.col + c);
          td.append(b);
          tr.append(td);
        });
        table.append(tr);
      });
      $$("[data-pan]").forEach(
        (b) =>
          (b.disabled = {
            left: S.c0 <= 0,
            right: S.c0 + tile.cols >= t.cols,
            up: S.r0 <= 0,
            down: S.r0 + tile.rows >= t.rows,
          }[b.dataset.pan]),
      );
      await loadScalar();
    } catch (e) {
      if (version === tileVersion) {
        S.tile = null;
        clearCanvas($("#matrix"));
        $("#window-label").textContent = "";
        error("#tile-error", e.message);
      }
    }
  }
  async function loadScalar() {
    if (!S.tensor) return;
    const version = ++scalarVersion;
    try {
      const x = await api(`/tensors/${S.tensor.id}/scalar`, {
        row: S.row,
        col: S.col,
        prefix: S.prefix,
      });
      if (version !== scalarVersion) return;
      $("#weight").textContent = signed(x.value);
      $("#weight-position").textContent =
        `[${x.indices.join(", ")}] · ${x.dtype}`;
      $("#full-value").textContent =
        x.quantization_block && !x.stored_bytes_little_endian
          ? `${x.display} · dequantized ${x.dtype} · block ${x.quantization_block.block_index}, element ${x.quantization_block.index_in_block}/${x.quantization_block.elements_per_block} · block bytes: ${x.quantization_block.block_bytes_hex}`
          : `${x.display} · bytes (little endian): ${x.stored_bytes_little_endian || "unavailable"}`;
    } catch (e) {
      if (version === scalarVersion) error("#tile-error", e.message);
    }
  }
  function selectCell(row, col) {
    S.row = row;
    S.col = col;
    $("#row").value = row;
    $("#col").value = col;
    drawMain();
    loadScalar();
    persist();
  }
  function prepare(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width) return null;
    const ratio = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    return { ctx, w: rect.width, h: rect.height };
  }
  function rgb(css) {
    const span = node("span");
    span.style.color = css;
    span.hidden = true;
    root.append(span);
    const out = getComputedStyle(span)
      .color.match(/[\d.]+/g)
      .slice(0, 3)
      .map(Number);
    span.remove();
    return out;
  }
  function colors() {
    const st = getComputedStyle(root);
    return {
      zero: rgb(st.getPropertyValue("--la-gridzero")),
      neg: rgb(st.getPropertyValue("--la-gridneg")),
      pos: rgb(st.getPropertyValue("--la-gridpos")),
      ink: st.color,
    };
  }
  function fill(v, p, scale) {
    if (v === null) return "rgb(125,125,125)";
    const ratio = Math.min(1, Math.abs(v) / Math.max(scale, 1e-20)),
      target = v < 0 ? p.neg : p.pos;
    return `rgb(${p.zero.map((z, i) => Math.round(z + (target[i] - z) * ratio)).join(",")})`;
  }
  function clearCanvas(canvas) {
    const x = prepare(canvas);
    if (x) x.ctx.clearRect(0, 0, x.w, x.h);
  }
  function draw(canvas, values, scale, selected, showValues = false) {
    const x = prepare(canvas);
    if (!x || !values.length || !values[0].length) return;
    const { ctx, w, h } = x,
      p = colors(),
      nr = values.length,
      nc = values[0].length,
      cw = w / nc,
      ch = h / nr;
    for (let r = 0; r < nr; r++)
      for (let c = 0; c < nc; c++) {
        const v = values[r][c];
        ctx.fillStyle = fill(v, p, scale);
        ctx.fillRect(
          c * cw + 1,
          r * ch + 1,
          Math.max(1, cw - 2),
          Math.max(1, ch - 2),
        );
        if (showValues) {
          ctx.fillStyle = p.ink;
          ctx.font = "9px ui-monospace,monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(
            v === null ? "NaN" : v.toFixed(3),
            c * cw + cw / 2,
            r * ch + ch / 2,
          );
        }
      }
    if (
      selected &&
      selected.r >= 0 &&
      selected.r < nr &&
      selected.c >= 0 &&
      selected.c < nc
    ) {
      ctx.strokeStyle = p.ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(
        selected.c * cw + 1.5,
        selected.r * ch + 1.5,
        cw - 3,
        ch - 3,
      );
    }
  }
  function drawMain() {
    if (S.view !== "explore" || !S.tile) return;
    const t = S.tile,
      absolute = t.values
        .flat()
        .filter((v) => v !== null)
        .map(Math.abs)
        .sort((a, b) => a - b),
      percentile = $("#scale-mode").value === "p99",
      scale =
        percentile && absolute.length
          ? Math.max(1e-12, absolute[Math.floor((absolute.length - 1) * 0.99)])
          : t.scale,
      clipped = absolute.filter((v) => v > scale).length;
    $("#scale-label").textContent =
      `±${val(scale)} · ${percentile ? "p99" : "maximum"}${clipped ? " · " + clipped + " clipped" : ""}`;
    draw(
      $("#matrix"),
      t.values,
      scale,
      { r: S.row - t.row, c: S.col - t.col },
      S.display === "values",
    );
    $("#xaxis").replaceChildren(
      node("span", String(t.col)),
      node("span", "column index →"),
      node("span", String(t.col + t.cols - 1)),
    );
    $("#yaxis").replaceChildren(
      node("span", String(t.row)),
      node("span", String(t.row + t.rows - 1)),
    );
  }
  const titles = {
    explore: [
      "The model observatory",
      "A model. Made visible.",
      "Follow the structure. Inspect the numbers. Run an experiment.",
    ],
    playground: [
      "The prompt laboratory",
      "From a prompt to a prediction.",
      "Real local generation, linked to the tensors you inspect.",
    ],
    attention: [
      "The attention observatory",
      "See context connect.",
      "Explore real token-to-token attention, one layer and one head at a time.",
    ],
    compare: [
      "The comparison workspace",
      "Make the differences visible.",
      "Align a tensor. Compare the values. Inspect the change.",
    ],
    query: [
      "The parameter catalog",
      "Find the numbers that matter.",
      "Query real tensor metadata and inspect numerical outliers.",
    ],
  };
  async function navigate(view) {
    S.view = view;
    const t = titles[view];
    $("#kicker").textContent = t[0];
    $("#title").textContent = t[1];
    $("#subtitle").textContent = t[2];
    $$("[data-nav]").forEach((b) =>
      b.dataset.nav === view
        ? b.setAttribute("aria-current", "page")
        : b.removeAttribute("aria-current"),
    );
    $$("[data-view]").forEach((el) => (el.hidden = el.dataset.view !== view));
    if (!S.model) return;
    if (view === "explore") drawMain();
    if (view === "query") await query();
    if (view === "playground") renderTrace();
    if (view === "compare") await loadComparison();
    if (view === "attention") await attention.load(S.run);
  }
  function queryParams(extra = {}) {
    const p = new URLSearchParams({
      contains: $("#search").value,
      component: $("#family").value,
      sort: $("#order").value,
      offset: S.page * 8,
      limit: 8,
      ...extra,
    });
    if ($("#layer-filter").value !== "")
      p.set("layer", $("#layer-filter").value);
    return p;
  }
  async function query() {
    if (!S.model) return;
    const version = ++queryVersion;
    try {
      error("#query-error", "");
      const result = await api(
        `/models/${S.model.id}/tensors?${queryParams()}`,
      );
      if (version !== queryVersion) return;
      S.total = result.total;
      $("#query-meta").textContent =
        `${n(result.total)} matching tensors · ${n(result.elements)} stored elements · metadata read from files`;
      const body = $("#results");
      body.replaceChildren();
      for (const t of result.items) {
        const tr = node("tr"),
          name = node("td"),
          shape = node(
            "td",
            `${t.shape.map(n).join(" × ") || "scalar"} / ${t.dtype}`,
          ),
          count = node("td", n(t.numel), "la-num"),
          b = node("button", t.name);
        b.onclick = async () => {
          await selectTensor(t);
          navigate("explore");
        };
        name.append(b);
        tr.append(name, shape, count);
        body.append(tr);
      }
      if (!result.items.length) {
        const td = node(
          "td",
          "No matching tensors. Adjust the filters.",
          "la-empty",
        );
        td.colSpan = 3;
        const tr = node("tr");
        tr.append(td);
        body.append(tr);
      }
      $("#page-info").textContent =
        `Page ${S.page + 1} of ${Math.max(1, Math.ceil(result.total / 8))}`;
      $("#prev").disabled = S.page === 0;
      $("#next").disabled = (S.page + 1) * 8 >= result.total;
    } catch (e) {
      if (version === queryVersion) error("#query-error", e.message);
    }
  }
  async function analyze() {
    if (!S.tensor) return;
    const t = S.tensor,
      prefix = [...S.prefix];
    $("#analyze").disabled = true;
    $("#analysis-status").textContent = "Scanning actual tensor values…";
    error("#analysis-error", "");
    try {
      const result = await api(`/tensors/${t.id}/analyze`, {
        top_k: 10,
        prefix,
      });
      if (S.tensor.id !== t.id) return;
      $("#analysis-status").textContent =
        `${result.provenance} · ${result.scope} · ${n(result.finite)} finite / ${n(result.elements)} elements`;
      const box = $("#analysis-results");
      box.replaceChildren();
      const summary = node("div", null, "la-results-summary");
      for (const [label, value] of [
        ["Mean", result.mean],
        ["Std", result.std],
        ["Min", result.min],
        ["Max", result.max],
      ])
        summary.append(node("span", `${label} ${val(value)}`));
      box.append(summary);
      const table = node("table", null, "la-table"),
        head = node("tr");
      for (const text of ["Coordinate", "Value", "Inspect"])
        head.append(node("th", text));
      table.append(head);
      for (const v of result.top_abs) {
        const row = node("tr"),
          link = node("button", "Open weight →", "la-button");
        link.onclick = async () => {
          S.row = v.row;
          S.col = v.col;
          S.r0 = v.row;
          S.c0 = v.col;
          $("#row").value = S.row;
          $("#col").value = S.col;
          await navigate("explore");
          await loadTile();
        };
        const td = node("td");
        td.append(link);
        row.append(
          node("td", `[${[...prefix, v.row, v.col].join(", ")}]`),
          node("td", String(v.value), "la-mono"),
          td,
        );
        table.append(row);
      }
      box.append(table);
    } catch (e) {
      error("#analysis-error", e.message);
      $("#analysis-status").textContent = "";
    } finally {
      $("#analyze").disabled = false;
    }
  }
  function renderComparePicker() {
    const picker = $("#compare-model"),
      previous = picker.value;
    picker.replaceChildren();
    const empty = node("option", "Choose checkpoint B");
    empty.value = "";
    picker.append(empty);
    for (const m of S.models) {
      const option = node(
        "option",
        m.name + (m.id === S.model?.id ? " (same checkpoint)" : ""),
      );
      option.value = m.id;
      picker.append(option);
    }
    if (S.models.some((m) => m.id === previous)) picker.value = previous;
  }
  async function loadComparison() {
    if (!S.model || !S.tensor) return;
    const version = ++compareVersion;
    S.compare = null;
    $("#compare-content").hidden = true;
    error("#compare-error", "");
    $("#compare-path").textContent =
      `${S.tensor.name} · tile at [${S.r0}, ${S.c0}]`;
    const id = $("#compare-model").value;
    if (!id) {
      $("#compare-path").textContent +=
        " · Open another checkpoint, then select it above.";
      return;
    }
    try {
      const found = await api(
          `/models/${id}/tensors?${new URLSearchParams({ contains: S.tensor.name, limit: 1000 })}`,
        ),
        other = found.items.find((t) => t.name === S.tensor.name);
      if (!other)
        throw Error("The selected checkpoint has no tensor with this name.");
      const result = await api("/comparisons", {
        a: S.tensor.id,
        b: other.id,
        region: { row: S.r0, col: S.c0, rows: 16, cols: 16, prefix: S.prefix },
      });
      if (version !== compareVersion) return;
      S.compare = result;
      $("#compare-row").value = result.a.row;
      $("#compare-row").min = result.a.row;
      $("#compare-row").max = result.a.row + result.a.rows - 1;
      $("#compare-col").value = result.a.col;
      $("#compare-col").min = result.a.col;
      $("#compare-col").max = result.a.col + result.a.cols - 1;
      $("#compare-content").hidden = false;
      $("#mad").textContent = val(result.mean_abs_delta);
      $("#max-delta").textContent = val(result.max_abs_delta);
      $("#compare-count").textContent = n(result.count);
      drawComparison();
    } catch (e) {
      if (version === compareVersion) error("#compare-error", e.message);
    }
  }
  function drawComparison() {
    if (!S.compare || S.view !== "compare") return;
    const x = S.compare,
      scale = Math.max(x.a.scale, x.b.scale),
      delta = Math.max(x.max_abs_delta || 0, 1e-12);
    draw($("#compare-a"), x.a.values, scale);
    draw($("#compare-b"), x.b.values, scale);
    draw($("#compare-d"), x.delta, delta);
    $("#compare-a-scale").textContent = `Common scale ±${val(scale)}`;
    $("#compare-b-scale").textContent = `Common scale ±${val(scale)}`;
    $("#compare-d-scale").textContent =
      x.max_abs_delta === 0
        ? "All finite values are identical"
        : `Difference scale ±${val(delta)}`;
  }
  function renderTrace() {
    const box = $("#tokens");
    box.replaceChildren();
    S.tokens.forEach((t, i) => {
      const b = node("button", t.token.replace(/\n/g, "↵"));
      b.setAttribute("aria-pressed", String(i === S.tokenIndex));
      b.setAttribute(
        "aria-label",
        `Output position ${t.position}, token ID ${t.token_id}: ${t.token}`,
      );
      b.onclick = () => {
        S.tokenIndex = i;
        renderTrace();
      };
      box.append(b);
    });
    $("#token-count").textContent = `${S.tokens.length} output tokens`;
    const event = S.tokens[S.tokenIndex];
    $("#trace-layer").textContent =
      S.layer === null ? "No block selected" : `Block ${S.layer}`;
    $$("#trace-layers button").forEach((b) =>
      b.setAttribute("aria-pressed", String(+b.dataset.layer === S.layer)),
    );
    $("#phase").textContent = event
      ? `${event.phase} / ${event.position}`
      : "—";
    $("#context-position").textContent = event
      ? String(event.context_position)
      : "—";
    const activation = event?.activations.find((a) => a.layer === S.layer);
    $("#rms").textContent = activation
      ? val(activation.rms)
      : event
        ? "Not captured"
        : "—";
    $("#activation-mean").textContent = activation ? val(activation.mean) : "—";
    const probs = $("#probabilities");
    probs.replaceChildren();
    if (event) {
      for (const candidate of [
        ...event.candidates,
        { text: "Other", probability: event.other_probability },
      ]) {
        const row = node("div", null, "la-prob"),
          label = node("span", candidate.text),
          track = node("span", null, "la-probtrack"),
          bar = node("b");
        bar.style.width = `${Math.max(0, Math.min(100, candidate.probability * 100))}%`;
        track.append(bar);
        row.append(
          label,
          track,
          node("span", `${(candidate.probability * 100).toFixed(2)}%`),
        );
        probs.append(row);
      }
    } else
      probs.append(
        node(
          "p",
          "Generate a response to inspect its real token probabilities.",
          "la-small la-muted",
        ),
      );
  }
  function runEvent(event) {
    if (event.run_id !== S.run?.id || event.seq <= S.seq) return;
    S.seq = event.seq;
    if (event.type === "status") {
      S.run.status = event.status;
      $("#run-status").textContent = event.message;
    }
    if (event.type === "started") {
      S.run.status = "running";
      S.run.manifest = event.manifest;
      attention.reset(S.run);
      $("#manifest").textContent = JSON.stringify(event.manifest, null, 2);
      runDevice(event.manifest);
      $("#run-status").textContent =
        `Generating · ${n(event.prompt_tokens)} prompt tokens`;
    }
    if (event.type === "attention" && S.view === "attention")
      attention.schedule(S.run);
    if (event.type === "token") {
      S.tokens.push(event);
      S.tokenIndex = S.tokens.length - 1;
      S.run.response = event.response;
      $("#response").textContent = event.response;
      renderTrace();
    }
    if (
      ["completed", "cancelled", "failed", "interrupted"].includes(event.type)
    ) {
      S.run.status = event.type;
      if (event.response !== undefined)
        $("#response").textContent = event.response;
      $("#run-status").textContent =
        event.type === "completed"
          ? `Complete · ${event.finish_reason}`
          : event.type;
      error("#run-error", event.type === "failed" ? event.message : "");
      if (event.metrics) renderMetrics(event.metrics);
      S.source?.close();
      S.source = null;
      $("#run").disabled = !S.model?.inference_ready;
      $("#stop").disabled = true;
      $("#model-picker").disabled = false;
      refreshHistory();
      if (S.view === "attention") attention.schedule(S.run);
      persist();
    }
  }
  function renderMetrics(metrics) {
    $("#metrics").replaceChildren();
    for (const text of [
      `${metrics.output_tokens} output tokens`,
      `${metrics.tokens_per_second.toFixed(2)} tok/s`,
      `${metrics.generation_seconds.toFixed(2)}s generation`,
      metrics.first_token_seconds == null
        ? ""
        : `${metrics.first_token_seconds.toFixed(2)}s to first token`,
    ])
      if (text) $("#metrics").append(node("span", text));
  }
  async function attachRun(run) {
    S.source?.close();
    S.run = run;
    attention.reset(run);
    S.tokens = [];
    S.tokenIndex = -1;
    S.seq = 0;
    $("#prompt").value = run.prompt;
    $("#response").textContent = run.response || "";
    $("#metrics").replaceChildren();
    $("#manifest").textContent = JSON.stringify(run.manifest || {}, null, 2);
    $("#device-fallback").hidden = true;
    runDevice(run.manifest);
    $("#export").href = `/api/runs/${run.id}/export`;
    $("#export").hidden = false;
    error("#run-error", run.error || "");
    $("#run-status").textContent = run.status;
    $("#run").disabled = busy() || !S.model?.inference_ready;
    $("#stop").disabled = !busy();
    $("#model-picker").disabled = busy();
    const source = new EventSource(`/api/runs/${run.id}/events`);
    S.source = source;
    source.onmessage = (event) => {
      try {
        runEvent(JSON.parse(event.data));
      } catch (e) {
        error("#run-error", e.message);
      }
    };
    source.onerror = async () => {
      try {
        const status = await api(`/runs/${run.id}`);
        if (
          ["completed", "cancelled", "failed", "interrupted"].includes(
            status.status,
          )
        ) {
          source.close();
          if (S.source === source) {
            S.run = status;
            $("#run").disabled = !S.model?.inference_ready;
            $("#stop").disabled = true;
            $("#model-picker").disabled = false;
            $("#run-status").textContent = status.status;
          }
        } else
          $("#run-status").textContent =
            "Connection interrupted · reconnecting…";
      } catch (e) {
        error("#run-error", e.message);
      }
    };
    persist();
    if (S.view === "attention") attention.load(run);
  }
  async function generate() {
    if (!S.model) return;
    $("#run").disabled = true;
    error("#run-error", "");
    try {
      const run = await api("/runs", {
        model_id: S.model.id,
        prompt: $("#prompt").value,
        temperature: +$("#temperature").value,
        top_p: +$("#top-p").value,
        max_new_tokens: +$("#max-tokens").value,
        seed: +$("#seed").value,
        device: $("#device").value,
        chat: $("#chat").checked,
        trace_layers:
          $("#capture").checked && S.layer !== null && S.model.format !== "gguf"
            ? [S.layer]
            : [],
        capture_attention: $("#capture-attention").checked,
      });
      await attachRun(run);
    } catch (e) {
      error("#run-error", e.message);
      $("#run").disabled = !S.model.inference_ready;
    }
  }
  async function refreshHistory() {
    const runs = await api("/runs"),
      select = $("#run-history");
    select.replaceChildren();
    const option = node("option", "Select a saved run");
    option.value = "";
    select.append(option);
    for (const run of runs) {
      const option = node(
        "option",
        `${run.model_name} · ${new Date(run.created_at * 1000).toLocaleString()} · ${run.status}`,
      );
      option.value = run.id;
      select.append(option);
    }
    if (S.run) select.value = S.run.id;
    return runs;
  }
  async function download(format = "safetensors") {
    modal(true);
    $("#download-qwen").disabled = true;
    $("#download-qwen-gguf").disabled = true;
    error("#import-error", "");
    try {
      await api("/downloads/qwen", { format });
      pollDownload();
    } catch (e) {
      error("#import-error", e.message);
      $("#download-qwen").disabled = false;
      $("#download-qwen-gguf").disabled = false;
    }
  }
  async function pollDownload() {
    clearTimeout(downloadTimer);
    try {
      const status = await api("/downloads/qwen");
      if (status.status === "downloading") {
        $("#download-status").textContent =
          `Downloading official checkpoint… ${Math.floor(Date.now() / 1000 - status.started_at)}s elapsed`;
        $("#download-qwen").disabled = true;
        $("#download-qwen-gguf").disabled = true;
        downloadTimer = setTimeout(pollDownload, 1500);
      } else {
        $("#download-qwen").disabled = false;
        $("#download-qwen-gguf").disabled = false;
        if (status.status === "completed") {
          $("#download-status").textContent =
            "Download complete. Model is ready.";
          await refreshModels();
          if (!busy()) {
            await setModel(status.model_id);
            modal(false);
          }
        }
        if (status.status === "failed")
          $("#download-status").textContent =
            `Download failed: ${status.error}`;
      }
    } catch (e) {
      $("#download-status").textContent = e.message;
      $("#download-qwen").disabled = false;
      $("#download-qwen-gguf").disabled = false;
    }
  }
  async function imported(model) {
    await refreshModels();
    if (busy()) {
      toast("Model imported. Stop the active run before switching to it.");
      return;
    }
    await setModel(model.id);
    modal(false);
    toast(`Opened ${model.name}: ${n(model.tensor_count)} real tensors.`);
  }
  function upload(files) {
    if (!files.length) return;
    error("#import-error", "");
    $("#import-status").textContent = "Uploading files to local storage…";
    $("#upload-progress").hidden = false;
    $("#upload-progress").value = 0;
    const data = new FormData();
    for (const file of files) {
      if (
        file.name.startsWith(".") ||
        file.webkitRelativePath.split("/").some((p) => p.startsWith(".")) ||
        !/\.(gguf|json|safetensors|txt|model|jinja|tiktoken)$/i.test(file.name)
      )
        continue;
      data.append("files", file, file.webkitRelativePath || file.name);
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/models/upload");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        $("#upload-progress").value = (e.loaded / e.total) * 100;
        if (e.loaded === e.total)
          $("#import-status").textContent =
            "Files copied. Validating and indexing…";
      }
    };
    xhr.onload = async () => {
      try {
        const model = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) throw Error(model.detail || "Import failed");
        $("#import-status").textContent = "Model indexed.";
        await imported(model);
      } catch (e) {
        error("#import-error", e.message);
      } finally {
        $("#upload-progress").hidden = true;
      }
    };
    xhr.onerror = () => {
      error("#import-error", "Upload connection failed.");
      $("#upload-progress").hidden = true;
    };
    xhr.send(data);
  }
  $$("[data-nav]").forEach(
    (b) =>
      (b.onclick = () =>
        navigate(b.dataset.nav).catch((e) => toast(e.message))),
  );
  $$("[data-mode]").forEach(
    (b) =>
      (b.onclick = () => {
        S.guided = b.dataset.mode === "true";
        root.dataset.guided = S.guided;
        $$("[data-mode]").forEach((x) =>
          x.setAttribute(
            "aria-pressed",
            String((x.dataset.mode === "true") === S.guided),
          ),
        );
        persist();
      }),
  );
  $("#model-picker").onchange = (e) =>
    setModel(e.target.value).catch((err) => toast(err.message));
  $("#device").onchange = devicePreview;
  $("#open-model").onclick = () => modal(true);
  $("#welcome-open").onclick = () => modal(true);
  $("#close-modal").onclick = () => modal(false);
  $("#model-modal").onclick = (e) => {
    if (e.target === $("#model-modal")) modal(false);
  };
  root.addEventListener("keydown", (e) => {
    if ($("#model-modal").hidden) return;
    if (e.key === "Escape") modal(false);
    if (e.key === "Tab") {
      const focusable = [
        ...$("#model-modal").querySelectorAll("button,input,select"),
      ].filter((el) => !el.hidden && !el.disabled && el.offsetParent);
      if (!focusable.length) return;
      const first = focusable[0],
        last = focusable.at(-1);
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });
  $("#import-path").onclick = async () => {
    error("#import-error", "");
    $("#import-path").disabled = true;
    $("#import-status").textContent = "Validating model files…";
    try {
      await imported(await api("/models", { path: $("#model-path").value }));
      $("#import-status").textContent = "Model indexed.";
    } catch (e) {
      error("#import-error", e.message);
      $("#import-status").textContent = "";
    } finally {
      $("#import-path").disabled = false;
    }
  };
  $("#model-path").onkeydown = (e) => {
    if (e.key === "Enter") $("#import-path").click();
  };
  $("#choose-files").onclick = () => $("#file-input").click();
  $("#choose-folder").onclick = () => $("#folder-input").click();
  $("#file-input").onchange = (e) => upload([...e.target.files]);
  $("#folder-input").onchange = (e) => upload([...e.target.files]);
  $("#download-qwen").onclick = () => download("safetensors");
  $("#download-qwen-gguf").onclick = () => download("gguf");
  $("#welcome-download").onclick = () => download("safetensors");
  $("#tensor-picker").onchange = (e) =>
    selectTensor(S.tensors.find((t) => t.id === e.target.value)).catch((err) =>
      toast(err.message),
    );
  $$("[data-display]").forEach(
    (b) =>
      (b.onclick = () => {
        S.display = b.dataset.display;
        $$("[data-display]").forEach((x) =>
          x.setAttribute("aria-pressed", String(x === b)),
        );
        loadTile();
      }),
  );
  $$("[data-pan]").forEach(
    (b) =>
      (b.onclick = () => {
        if (!S.tile) return;
        const t = S.tile;
        if (b.dataset.pan === "left") S.c0 = Math.max(0, S.c0 - t.cols);
        if (b.dataset.pan === "right")
          S.c0 = Math.min(S.tensor.cols - 1, S.c0 + t.cols);
        if (b.dataset.pan === "up") S.r0 = Math.max(0, S.r0 - t.rows);
        if (b.dataset.pan === "down")
          S.r0 = Math.min(S.tensor.rows - 1, S.r0 + t.rows);
        S.row = S.r0;
        S.col = S.c0;
        $("#row").value = S.row;
        $("#col").value = S.col;
        loadTile();
      }),
  );
  for (const id of ["row", "col"])
    $("#" + id).onchange = () => {
      if (!S.tensor) return;
      S.row = Math.max(
        0,
        Math.min(S.tensor.rows - 1, Math.floor(+$("#row").value || 0)),
      );
      S.col = Math.max(
        0,
        Math.min(S.tensor.cols - 1, Math.floor(+$("#col").value || 0)),
      );
      $("#row").value = S.row;
      $("#col").value = S.col;
      S.r0 = S.row;
      S.c0 = S.col;
      loadTile();
    };
  $("#scale-mode").onchange = drawMain;
  $("#matrix").onclick = (e) => {
    if (!S.tile) return;
    const rect = e.currentTarget.getBoundingClientRect(),
      t = S.tile;
    selectCell(
      t.row +
        Math.min(
          t.rows - 1,
          Math.floor(((e.clientY - rect.top) / rect.height) * t.rows),
        ),
      t.col +
        Math.min(
          t.cols - 1,
          Math.floor(((e.clientX - rect.left) / rect.width) * t.cols),
        ),
    );
  };
  $("#trace-prompt").onclick = () => navigate("playground");
  $("#back-to-weights").onclick = () => {
    const target =
      S.tensors.find(
        (t) =>
          t.layer === S.layer && canonical(t).endsWith("mlp.up_proj.weight"),
      ) || S.tensors.find((t) => t.layer === S.layer);
    if (target) selectTensor(target).then(() => navigate("explore"));
  };
  $("#inspect-attention").onclick = async () => {
    await navigate("attention");
    const event = S.tokens[S.tokenIndex];
    if (event) await attention.selectQuery(event.context_position);
  };
  $("#run").onclick = generate;
  $("#stop").onclick = async () => {
    if (!S.run) return;
    $("#stop").disabled = true;
    try {
      await api(`/runs/${S.run.id}/cancel`, {});
      $("#run-status").textContent =
        "Stopping after the current load or forward pass…";
    } catch (e) {
      error("#run-error", e.message);
    }
  };
  $("#run-history").onchange = async (e) => {
    if (!e.target.value) return;
    if (busy()) return toast("Stop the active run before opening a saved run.");
    $("#run-status").textContent = "Loading saved run…";
    try {
      const run = await api(`/runs/${e.target.value}`);
      if (run.model_id !== S.model?.id) await setModel(run.model_id);
      await attachRun(run);
    } catch (e) {
      error("#run-error", e.message);
    }
  };
  let debounce;
  for (const id of ["search", "family", "layer-filter", "order"])
    $("#" + id).addEventListener(
      ["search", "layer-filter"].includes(id) ? "input" : "change",
      () => {
        clearTimeout(debounce);
        S.page = 0;
        debounce = setTimeout(query, 180);
      },
    );
  $("#largest").onclick = () => {
    $("#order").value = "size";
    S.page = 0;
    query();
  };
  $("#clear-filters").onclick = () => {
    $("#search").value = "";
    $("#family").value = "";
    $("#layer-filter").value = "";
    $("#order").value = "name";
    S.page = 0;
    query();
  };
  $("#prev").onclick = () => {
    S.page = Math.max(0, S.page - 1);
    query();
  };
  $("#next").onclick = () => {
    S.page++;
    query();
  };
  $("#analyze").onclick = analyze;
  $("#inspect-stats").onclick = async () => {
    await navigate("query");
    await analyze();
  };
  $("#compare-model").onchange = loadComparison;
  $("#compare-inspect").onclick = () => {
    if (!S.compare) return;
    const x = S.compare,
      r = +$("#compare-row").value - x.a.row,
      c = +$("#compare-col").value - x.a.col;
    if (
      !Number.isInteger(r) ||
      !Number.isInteger(c) ||
      r < 0 ||
      c < 0 ||
      r >= x.a.rows ||
      c >= x.a.cols
    )
      return toast("Choose a coordinate in the visible comparison tile.");
    $("#compare-cell").textContent =
      `[${x.a.row + r}, ${x.a.col + c}] · A ${signed(x.a.values[r][c])} · B ${signed(x.b.values[r][c])} · Δ ${signed(x.delta[r][c])}`;
  };
  for (const id of ["compare-a", "compare-b", "compare-d"])
    $("#" + id).onclick = (e) => {
      if (!S.compare) return;
      const x = S.compare,
        rect = e.currentTarget.getBoundingClientRect(),
        r = Math.min(
          x.a.rows - 1,
          Math.floor(((e.clientY - rect.top) / rect.height) * x.a.rows),
        ),
        c = Math.min(
          x.a.cols - 1,
          Math.floor(((e.clientX - rect.left) / rect.width) * x.a.cols),
        );
      $("#compare-cell").textContent =
        `[${x.a.row + r}, ${x.a.col + c}] · A ${signed(x.a.values[r][c])} · B ${signed(x.b.values[r][c])} · Δ ${signed(x.delta[r][c])}`;
    };
  let frame;
  new ResizeObserver(() => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const blocks = $("#blocks");
      if (S.model) {
        const count =
          S.model.layers.length +
          (S.tensors.some((t) => t.layer === null) ? 1 : 0);
        blocks.style.gridTemplateColumns = `repeat(${Math.min(24, Math.max(1, count), Math.max(4, Math.floor(blocks.clientWidth / 32)))},minmax(0,1fr))`;
      }
      drawMain();
      drawComparison();
      attention.draw();
    });
  }).observe(root);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    drawMain();
    drawComparison();
    attention.draw();
    attention.renderRow();
  });
  async function boot() {
    try {
      const prefs = saved();
      const requested = new URLSearchParams(location.search);
      const requestedRun = requested.get("run");
      const requestedView = requested.get("view");
      S.guided = prefs.guided !== false;
      root.dataset.guided = S.guided;
      try {
        S.runtime = await api("/runtime");
      } catch {
        /* Device loading still works if capability detection fails. */
      }
      $$("[data-mode]").forEach((b) =>
        b.setAttribute(
          "aria-pressed",
          String((b.dataset.mode === "true") === S.guided),
        ),
      );
      await refreshModels();
      if (S.models.length) {
        await setModel(
          S.models.find((m) => m.id === prefs.model)?.id || S.models[0].id,
          prefs.tensor,
        );
      } else {
        $("#welcome").hidden = false;
        $("#metadata").textContent =
          "Safetensors inspection · Qwen local inference";
        $("#model-picker").disabled = true;
      }
      const health = await api("/health");
      const rid =
        health.active_run ||
        (/^[a-f0-9]{32}$/.test(requestedRun || "") ? requestedRun : null) ||
        prefs.run;
      if (rid && S.model) {
        try {
          const run = await api(`/runs/${rid}`);
          if (S.models.some((m) => m.id === run.model_id)) {
            if (run.model_id !== S.model.id) await setModel(run.model_id);
            await attachRun(run);
          }
        } catch {}
      }
      if (requestedView && Object.hasOwn(titles, requestedView))
        await navigate(requestedView);
      const download = await api("/downloads/qwen");
      if (download.status === "downloading") pollDownload();
    } catch (e) {
      toast(e.message);
      $("#welcome").hidden = false;
    }
    if (globalThis.lucide) lucide.createIcons();
  }
  boot();
})();
