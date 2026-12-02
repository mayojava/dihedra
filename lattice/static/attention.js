"use strict";
window.LatticeAttention = class {
  constructor({ root, api, getModel, getLayer, generate }) {
    this.root = root;
    this.api = api;
    this.getModel = getModel;
    this.getLayer = getLayer;
    this.runId = null;
    this.manifest = null;
    this.matrix = null;
    this.query = null;
    this.layer = 0;
    this.head = 0;
    this.key = 0;
    this.loadVersion = 0;
    this.headVersion = 0;
    this.follow = false;
    this.$ = (s) => root.querySelector(s);
    this.$("#attention-start").onclick = generate;
    this.$("#attention-query").onchange = () => {
      this.follow = false;
      this.query = Number(this.$("#attention-query").value);
      this.loadHead();
    };
    this.$("#attention-layer").onchange = () => {
      this.layer = Number(this.$("#attention-layer").value);
      this.loadHead();
    };
    this.$("#attention-head").onchange = () => {
      this.head = Number(this.$("#attention-head").value);
      this.loadHead();
    };
    this.$("#attention-contrast").onchange = () => {
      this.draw();
      this.renderRow();
    };
    this.$("#attention-matrix").onclick = (event) => {
      if (!this.matrix) return;
      const rect = event.currentTarget.getBoundingClientRect(),
        x = this.matrix;
      const row = Math.min(
        x.rows - 1,
        Math.floor(((event.clientY - rect.top) / rect.height) * x.rows),
      );
      this.key = Math.min(
        x.cols - 1,
        Math.floor(((event.clientX - rect.left) / rect.width) * x.cols),
      );
      this.query = x.query_positions[row];
      this.follow = false;
      this.$("#attention-query").value = String(this.query);
      this.renderRow();
      this.draw();
    };
  }
  node(tag, text, cls) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  }
  label(token) {
    return token.text.replace(/\n/g, "↵").replace(/\t/g, "⇥") || "∅";
  }
  fail(message) {
    this.$("#attention-error").textContent = message || "";
    this.$("#attention-error").hidden = !message;
  }
  reset(run) {
    this.runId = run?.id || null;
    this.manifest = null;
    this.matrix = null;
    this.query = null;
    this.head = 0;
    this.layer = Number.isInteger(this.getLayer?.()) ? this.getLayer() : 0;
    this.follow = false;
    this.loadVersion++;
    this.headVersion++;
    this.fail("");
    this.$("#attention-body").hidden = true;
    this.$("#attention-empty").hidden = false;
    this.$("#attention-export").hidden = true;
    this.$("#attention-source").textContent =
      "Select a captured run or enable attention capture in the Playground.";
  }
  schedule(run) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.load(run), 120);
  }
  async load(run) {
    if (!run) {
      this.reset(null);
      this.$("#attention-status").textContent =
        "Generate a response or select a saved run in the Playground.";
      return;
    }
    if (this.runId !== run.id) this.reset(run);
    const version = ++this.loadVersion;
    try {
      const manifest = await this.api(`/runs/${run.id}/attention`);
      if (version !== this.loadVersion || this.runId !== run.id) return;
      this.manifest = manifest;
      if (!manifest.frames.length) {
        this.$("#attention-status").textContent = manifest.reason;
        return;
      }
      this.fail("");
      this.$("#attention-empty").hidden = true;
      this.$("#attention-body").hidden = false;
      this.$("#attention-source").textContent = manifest.source;
      this.$("#attention-status").textContent =
        `${manifest.layers.length} layers · ${manifest.heads} query heads · ${manifest.frames.length} captured steps · ${(manifest.uncompressed_bytes / 1024 ** 2).toFixed(2)} MiB of arrays`;
      this.$("#attention-export").href =
        `/api/runs/${run.id}/attention/download`;
      this.$("#attention-export").hidden = false;
      const positions = manifest.frames.flatMap(
        (frame) => frame.query_positions,
      );
      if (this.query === null || !positions.includes(this.query) || this.follow)
        this.query = manifest.frames[0].query_positions.at(-1);
      if (!manifest.layers.includes(this.layer))
        this.layer = manifest.layers[0];
      if (this.head >= manifest.heads) this.head = 0;
      this.options(
        "#attention-query",
        positions.map((position) => [
          position,
          `#${position} ${this.label(manifest.tokens[position])}`,
        ]),
        this.query,
      );
      this.options(
        "#attention-layer",
        manifest.layers.map((layer) => [
          layer,
          `Block ${String(layer).padStart(2, "0")}`,
        ]),
        this.layer,
      );
      this.options(
        "#attention-head",
        Array.from({ length: manifest.heads }, (_, head) => [
          head,
          `Head ${String(head).padStart(2, "0")}`,
        ]),
        this.head,
      );
      await this.loadHead();
    } catch (error) {
      if (version === this.loadVersion) this.fail(error.message);
    }
  }
  options(selector, values, selected) {
    const select = this.$(selector);
    select.replaceChildren();
    for (const [value, label] of values) {
      const option = this.node("option", label);
      option.value = value;
      select.append(option);
    }
    select.value = String(selected);
  }
  async selectQuery(position) {
    this.follow = false;
    this.query = position;
    await this.loadHead();
  }
  async loadHead() {
    if (!this.manifest?.frames.length) return;
    const frame = this.manifest.frames.find((frame) =>
      frame.query_positions.includes(this.query),
    );
    if (!frame) return;
    const version = ++this.headVersion;
    try {
      const result = await this.api(
        `/runs/${this.runId}/attention/${frame.step}?layer=${this.layer}&head=${this.head}`,
      );
      if (version !== this.headVersion) return;
      this.matrix = result;
      this.key = Math.min(this.key, result.cols - 1);
      this.$("#attention-query").value = String(this.query);
      this.$("#attention-phase").textContent =
        `${result.phase} · step ${result.step}${result.execution_device ? " · " + result.execution_device.backend + " / " + result.execution_device.name : ""}`;
      this.$("#attention-shape").textContent =
        `${result.rows} queries × ${result.cols} keys · block ${result.layer}, head ${result.head}`;
      this.$("#attention-axis").textContent =
        `Key positions 0–${result.cols - 1}`;
      this.$("#attention-matrix").style.height =
        result.rows === 1 ? "110px" : "340px";
      this.fail("");
      this.renderRow();
      this.draw();
    } catch (error) {
      if (version === this.headVersion) this.fail(error.message);
    }
  }
  colors() {
    const style = getComputedStyle(this.root),
      resolve = (css) => {
        const span = this.node("span");
        span.hidden = true;
        span.style.color = css;
        this.root.append(span);
        const out = getComputedStyle(span)
          .color.match(/[\d.]+/g)
          .slice(0, 3)
          .map(Number);
        span.remove();
        return out;
      };
    return {
      low: resolve(style.getPropertyValue("--la-soft")),
      high: resolve(style.getPropertyValue("--la-accent")),
      ink: style.color,
      inkRGB: resolve(style.color),
      onAccent: resolve(style.getPropertyValue("--la-onaccent")),
      line: resolve(style.getPropertyValue("--la-line")),
    };
  }
  color(value, colors) {
    const strength =
      this.$("#attention-contrast").value === "sqrt"
        ? Math.sqrt(Math.max(0, value))
        : value;
    return `rgb(${colors.low.map((low, i) => Math.round(low + (colors.high[i] - low) * strength)).join(",")})`;
  }
  foreground(value, colors) {
    const strength =
      this.$("#attention-contrast").value === "sqrt"
        ? Math.sqrt(Math.max(0, value))
        : value;
    const background = colors.low.map(
      (v, i) => v + (colors.high[i] - v) * strength,
    );
    const luminance = (rgb) =>
      rgb
        .map((v) => {
          v /= 255;
          return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
        })
        .reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
    const b = luminance(background),
      contrast = (rgb) => {
        const a = luminance(rgb);
        return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      };
    const chosen =
      contrast(colors.inkRGB) >= contrast(colors.onAccent)
        ? colors.inkRGB
        : colors.onAccent;
    return `rgb(${chosen.join(",")})`;
  }
  draw() {
    if (!this.matrix) return;
    const canvas = this.$("#attention-matrix"),
      rect = canvas.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const x = this.matrix,
      colors = this.colors(),
      cw = rect.width / x.cols,
      ch = rect.height / x.rows;
    for (let r = 0; r < x.rows; r++)
      for (let c = 0; c < x.cols; c++) {
        const masked = c > x.query_positions[r];
        ctx.fillStyle = masked
          ? `rgb(${colors.line.join(",")})`
          : this.color(x.values[r][c], colors);
        ctx.fillRect(
          c * cw + 0.35,
          r * ch + 0.35,
          Math.max(0.5, cw - 0.7),
          Math.max(0.5, ch - 0.7),
        );
      }
    const selected = x.query_positions.indexOf(this.query);
    if (selected >= 0) {
      ctx.strokeStyle = colors.ink;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(0.75, selected * ch + 0.75, rect.width - 1.5, ch - 1.5);
      ctx.lineWidth = 2;
      ctx.strokeRect(
        this.key * cw + 1,
        selected * ch + 1,
        Math.max(1, cw - 2),
        Math.max(1, ch - 2),
      );
    }
  }
  renderRow() {
    const x = this.matrix;
    if (!x) return;
    const index = x.query_positions.indexOf(this.query);
    if (index < 0) return;
    const values = x.values[index],
      token = x.tokens[this.query],
      colors = this.colors();
    this.$("#attention-selected-token").textContent = this.label(token);
    this.$("#attention-selected-id").textContent =
      `Position ${this.query} · token ID ${token.id}`;
    this.$("#attention-row-sum").textContent = values
      .reduce((a, b) => a + b, 0)
      .toFixed(7);
    const kv = this.getModel()?.config.num_key_value_heads,
      q = this.manifest.heads;
    this.$("#attention-kv-head").textContent = kv
      ? `${this.head} / ${Math.floor(this.head / (q / kv))}`
      : String(this.head);
    this.cell();
    const top = values
      .map((p, position) => ({ p, position }))
      .filter((item) => item.position <= this.query)
      .sort((a, b) => b.p - a.p)
      .slice(0, 6);
    const box = this.$("#attention-top");
    box.replaceChildren();
    for (const item of top) {
      const button = this.node("button", null, "la-attention-top-item");
      const text = this.node(
        "span",
        `#${item.position} ${this.label(x.tokens[item.position])}`,
      );
      const probability = this.node("code", `${(item.p * 100).toFixed(3)}%`);
      button.append(text, probability);
      button.onclick = () => {
        this.key = item.position;
        this.cell();
        this.draw();
      };
      box.append(button);
    }
    const strip = this.$("#attention-token-strip");
    strip.replaceChildren();
    values.forEach((value, position) => {
      const token = x.tokens[position],
        button = this.node(
          "button",
          `${position} ${this.label(token).slice(0, 16)}`,
        );
      button.setAttribute(
        "aria-label",
        `Key ${position}, token ${token.id}: ${token.text}; probability ${value}`,
      );
      button.setAttribute("aria-pressed", String(position === this.key));
      button.style.background =
        position > this.query ? "transparent" : this.color(value, colors);
      button.style.color =
        position > this.query ? colors.ink : this.foreground(value, colors);
      button.onclick = () => {
        this.key = position;
        this.renderRow();
        this.draw();
      };
      strip.append(button);
    });
    const table = this.$("#attention-table");
    table.replaceChildren();
    values.forEach((value, position) => {
      const row = this.node("tr");
      row.append(
        this.node("td", `#${position} ${this.label(x.tokens[position])}`),
        this.node("td", String(x.tokens[position].id)),
        this.node(
          "td",
          position > this.query ? "Masked (0)" : value.toPrecision(9),
          "la-num",
        ),
      );
      table.append(row);
    });
  }
  cell() {
    const x = this.matrix,
      row = x?.query_positions.indexOf(this.query);
    if (row === undefined || row < 0) return;
    this.$("#attention-cell").textContent =
      this.key > this.query
        ? `Query #${this.query} → key #${this.key}: causal mask`
        : `Query #${this.query} → key #${this.key}: ${x.values[row][this.key].toPrecision(9)}`;
  }
};
