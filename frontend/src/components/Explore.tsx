import { Fragment, useEffect, useState } from "react";
import { QuantizeLab } from "./QuantizeLab";
import { QuantizeModel } from "./QuantizeModel";
import { Play } from "lucide-react";
import { api, canonical, message, n, signed, val } from "../api";
import { useDihedra } from "../workspace";
import type { Scalar, Tile } from "../types";
import { Blocks, ErrorMessage, NumberField } from "./common";
import { MatrixCanvas } from "./Canvas";

export function Explore() {
  const {
    model,
    tensors,
    tensor,
    region,
    setRegion,
    view,
    setView,
    chooseTensor,
    scan,
  } = useDihedra();
  const [tile, setTile] = useState<Tile | null>(null),
    [scalar, setScalar] = useState<Scalar | null>(null);
  const [display, setDisplay] = useState("map"),
    [scaleMode, setScaleMode] = useState("p99");
  const [error, setError] = useState(""),
    [reading, setReading] = useState(false);
  const prefixKey = region.prefix.join(",");
  useEffect(() => {
    if (!tensor) return;
    const abort = new AbortController();
    setError("");
    setReading(true);
    api<Tile>(
      `/tensors/${tensor.id}/tile`,
      {
        row: region.r0,
        col: region.c0,
        rows: display === "values" ? 8 : 16,
        cols: display === "values" ? 6 : 24,
        prefix: region.prefix,
      },
      abort.signal,
    )
      .then(setTile)
      .catch((error) => {
        if (!abort.signal.aborted) {
          setTile(null);
          setError(message(error));
        }
      })
      .finally(() => {
        if (!abort.signal.aborted) setReading(false);
      });
    return () => abort.abort();
  }, [tensor?.id, region.r0, region.c0, prefixKey, display]);
  useEffect(() => {
    if (!tensor) return;
    setScalar(null);
    const abort = new AbortController();
    api<Scalar>(
      `/tensors/${tensor.id}/scalar`,
      { row: region.row, col: region.col, prefix: region.prefix },
      abort.signal,
    )
      .then(setScalar)
      .catch((error) => {
        if (!abort.signal.aborted) setError(message(error));
      });
    return () => abort.abort();
  }, [tensor?.id, region.row, region.col, prefixKey]);
  if (!model || !tensor)
    return <section data-view="explore" hidden={view !== "explore"} />;
  const data = tile?.tensor_id === tensor.id ? tile : null;
  const absolute = (
    data?.values
      .flat()
      .filter((v): v is number => v !== null)
      .map(Math.abs) || []
  ).sort((a, b) => a - b);
  const scale =
    scaleMode === "p99" && absolute.length
      ? Math.max(1e-12, absolute[Math.floor((absolute.length - 1) * 0.99)])
      : data?.scale || 1;
  const clipped = absolute.filter((v) => v > scale).length;
  const selectCell = (row: number, col: number) =>
    setRegion((old) => ({ ...old, row, col }));
  const jump = (row: number, col: number) =>
    setRegion((old) => ({ ...old, row, col, r0: row, c0: col }));
  const pan = (direction: string) => {
    if (!data) return;
    let row = region.r0,
      col = region.c0;
    if (direction === "left") col = Math.max(0, col - data.cols);
    if (direction === "right") col = Math.min(tensor.cols - 1, col + data.cols);
    if (direction === "up") row = Math.max(0, row - data.rows);
    if (direction === "down") row = Math.min(tensor.rows - 1, row + data.rows);
    jump(row, col);
  };
  const explanation =
    {
      mlp: "The feed-forward network transforms each token independently. Its projections and activation functions depend on the model architecture.",
      attention:
        "These learned coefficients belong to an attention projection. Their values stay fixed during inference; activations depend on the prompt.",
      normalization:
        "These learned normalization parameters help control the scale of the representation.",
      embedding:
        "Each row maps a vocabulary token to a learned vector. A single coordinate is not a readable fact.",
    }[tensor.component] ||
    "These values are read directly from the selected tensor in your local file.";
  const flow = [
    ["RMSNorm", "input_layernorm.weight"],
    ["Attention", "self_attn.q_proj.weight"],
    ["⊕ Residual", ""],
    ["RMSNorm", "post_attention_layernorm.weight"],
    ["SwiGLU MLP", "mlp.up_proj.weight"],
    ["⊕ Residual", ""],
  ];
  const quant = scalar?.quantization_block;
  const fullValue = scalar
    ? quant && !scalar.stored_bytes_little_endian
      ? `${scalar.display} · dequantized ${scalar.dtype} · block ${quant.block_index}, element ${quant.index_in_block}/${quant.elements_per_block} · block bytes: ${quant.block_bytes_hex}`
      : `${scalar.display} · bytes (little endian): ${scalar.stored_bytes_little_endian || "unavailable"}`
    : "";
  return (
    <section data-view="explore" hidden={view !== "explore"}>
      <div className="la-sectionhead">
        <h2>One model, layer by layer.</h2>
        <span className="la-muted">Select a model block ↘</span>
      </div>
      <Blocks />
      <div className="la-flow" id="flow">
        {["qwen2", "qwen3"].includes(model.family) && tensor.layer !== null ? (
          <>
            <span className="la-mono">Block {tensor.layer}</span>
            {flow.map(([label, part], i) => (
              <Fragment key={i}>
                <span>→</span>
                {part ? (
                  <button
                    aria-pressed={
                      canonical(tensor).endsWith(part) ||
                      (label === "Attention" &&
                        tensor.component === "attention") ||
                      (label === "SwiGLU MLP" && tensor.component === "mlp")
                    }
                    onClick={() => {
                      const choice = tensors.find(
                        (t) =>
                          t.layer === tensor.layer &&
                          canonical(t).endsWith(part),
                      );
                      if (choice) chooseTensor(choice);
                    }}
                  >
                    {label}
                  </button>
                ) : (
                  <span>{label}</span>
                )}
              </Fragment>
            ))}
          </>
        ) : (
          <span className="la-mono">Stored tensor · {tensor.name}</span>
        )}
      </div>
      <div className="la-workspace">
        <div>
          <div className="la-eyebrow">Selected tensor</div>
          <h2 className="la-tensor-title la-mono" id="tensor-name">
            {tensor.name.replace(/^model\.layers\.\d+\./, "")}
          </h2>
          <p className="la-tensor-sub" id="tensor-sub">
            {tensor.name} · [{tensor.shape.map(n).join(" × ") || "scalar"}] ·{" "}
            {n(tensor.numel)} elements · {tensor.dtype}
          </p>
          <div className="la-row la-tensor-tools">
            <select
              id="tensor-picker"
              aria-label="Selected tensor"
              value={tensor.id}
              onChange={(event) => {
                const choice = tensors.find((t) => t.id === event.target.value);
                if (choice) chooseTensor(choice);
              }}
            >
              {[
                ...tensors.filter((t) => t.layer === tensor.layer),
                ...(tensors.some((t) => t.id === tensor.id) ? [] : [tensor]),
              ].map((t) => (
                <option value={t.id} key={t.id}>
                  {t.name.replace(/^model\.layers\.\d+\./, "")}
                </option>
              ))}
            </select>
            <div className="la-segment">
              {["map", "values"].map((mode) => (
                <button
                  key={mode}
                  data-display={mode}
                  aria-pressed={display === mode}
                  onClick={() => setDisplay(mode)}
                >
                  {mode === "map" ? "Heatmap" : "Values"}
                </button>
              ))}
            </div>
          </div>
          <div className="la-row" style={{ marginBottom: 10 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
              Color scale
              <select
                id="scale-mode"
                value={scaleMode}
                onChange={(e) => setScaleMode(e.target.value)}
              >
                <option value="p99">99th percentile</option>
                <option value="max">Tile maximum</option>
              </select>
            </label>
          </div>
          <div id="prefix" className="la-prefix">
            {region.prefix.map((value, i) => (
              <label key={i}>
                Axis {i} index
                <NumberField
                  value={value}
                  min={0}
                  max={tensor.shape[i] - 1}
                  commit={(next) =>
                    setRegion((old) => ({
                      ...old,
                      prefix: old.prefix.map((v, j) => (i === j ? next : v)),
                    }))
                  }
                />
              </label>
            ))}
          </div>
          <ErrorMessage id="tile-error">{error}</ErrorMessage>
          <div className="la-matrix-wrap">
            <div className="la-yaxis" id="yaxis">
              <span>{data?.row}</span>
              <span>{data ? data.row + data.rows - 1 : ""}</span>
            </div>
            <div className="la-xaxis" id="xaxis">
              <span>{data?.col}</span>
              <span>column index →</span>
              <span>{data ? data.col + data.cols - 1 : ""}</span>
            </div>
            <MatrixCanvas
              id="matrix"
              label="Actual tensor weight values; use the values table for keyboard access"
              values={data?.values || []}
              scale={scale}
              selected={{
                r: region.row - (data?.row || 0),
                c: region.col - (data?.col || 0),
              }}
              showValues={display === "values"}
              active={view === "explore"}
              onCell={(r, c) => {
                if (data) selectCell(data.row + r, data.col + c);
              }}
            />
          </div>
          <div className="la-window">
            <span id="window-label">
              {reading
                ? "Reading model file…"
                : data
                  ? `Rows ${data.row}–${data.row + data.rows - 1} / ${n(tensor.rows)} · cols ${data.col}–${data.col + data.cols - 1} / ${n(tensor.cols)}`
                  : ""}
            </span>
            <span className="la-legend">
              −<span className="la-colorbar" />+
              <span id="scale-label">
                ±{val(scale)} · {scaleMode === "p99" ? "p99" : "maximum"}
                {clipped ? ` · ${clipped} clipped` : ""}
              </span>
            </span>
          </div>
          <div className="la-tilefooter">
            {[
              ["left", "←", "Previous columns"],
              ["right", "→", "Next columns"],
              ["up", "↑", "Previous rows"],
              ["down", "↓", "Next rows"],
            ].map(([direction, text, label]) => (
              <button
                className="la-button"
                key={direction}
                data-pan={direction}
                aria-label={label}
                disabled={
                  !data ||
                  {
                    left: region.c0 <= 0,
                    right: region.c0 + data.cols >= tensor.cols,
                    up: region.r0 <= 0,
                    down: region.r0 + data.rows >= tensor.rows,
                  }[direction]
                }
                onClick={() => pan(direction)}
              >
                {text}
              </button>
            ))}
            <span className="la-spacer" />
            <span className="la-small la-muted" id="matrix-provenance">
              {tensor.quantized
                ? `Dequantized ${tensor.dtype} · contiguous tile`
                : "Exact file values · contiguous tile"}
            </span>
          </div>
          <details
            className="la-small la-muted"
            style={{ margin: "15px 0 0 23px" }}
          >
            <summary>Accessible values table</summary>
            <div style={{ overflow: "auto", maxHeight: 260 }}>
              <table
                className="la-table"
                id="value-table"
                aria-label="Exact values in selected tile"
              >
                {data && (
                  <>
                    <thead>
                      <tr>
                        <th>Row / col</th>
                        {Array.from({ length: data.cols }, (_, c) => (
                          <th key={c}>{data.col + c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {data.values.map((row, r) => (
                        <tr key={r}>
                          <th scope="row">{data.row + r}</th>
                          {row.map((v, c) => (
                            <td key={c}>
                              <button
                                onClick={() =>
                                  selectCell(data.row + r, data.col + c)
                                }
                              >
                                {v === null ? "nonfinite" : String(v)}
                              </button>
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </>
                )}
              </table>
            </div>
          </details>
        </div>
        <aside className="la-inspector" aria-label="Selected weight">
          <div>
            <div className="la-eyebrow">A single weight</div>
            <div className="la-value" id="weight">
              {scalar ? signed(scalar.value) : "—"}
            </div>
            <div className="la-small la-muted" id="weight-position">
              {scalar ? `[${scalar.indices.join(", ")}] · ${scalar.dtype}` : ""}
            </div>
            <div className="la-coords">
              <label>
                Row
                <NumberField
                  id="row"
                  min={0}
                  max={tensor.rows - 1}
                  value={region.row}
                  commit={(row) => jump(row, region.col)}
                />
              </label>
              <label>
                Column
                <NumberField
                  id="col"
                  min={0}
                  max={tensor.cols - 1}
                  value={region.col}
                  commit={(col) => jump(region.row, col)}
                />
              </label>
            </div>
            <details className="la-small la-muted">
              <summary>Full value &amp; stored bytes</summary>
              <code
                id="full-value"
                style={{ fontSize: 10, overflowWrap: "anywhere" }}
              >
                {fullValue}
              </code>
            </details>
          </div>
          <div className="la-note la-learn" id="explanation">
            <strong>What you are looking at.</strong>
            {explanation}
          </div>
          <hr />
          <div>
            <div className="la-eyebrow">This visible tile</div>
            <div
              className="la-hist"
              id="hist"
              role="img"
              aria-label="Distribution of real values in the visible tile"
            >
              {data?.histogram.map((count, i) => (
                <b
                  key={i}
                  style={{
                    height: `${Math.max(2, (count / Math.max(1, ...data.histogram)) * 100)}%`,
                  }}
                />
              ))}
            </div>
            <div className="la-statline">
              <span>Mean</span>
              <code id="mean">{val(data?.stats.mean)}</code>
            </div>
            <div className="la-statline">
              <span>Standard deviation</span>
              <code id="std">{val(data?.stats.std)}</code>
            </div>
            <div className="la-statline">
              <span>Finite / shown</span>
              <code id="count">
                {data ? `${n(data.stats.finite)} / ${n(data.stats.count)}` : ""}
              </code>
            </div>
          </div>
          <button
            className="la-button"
            id="trace-prompt"
            onClick={() => setView("playground")}
          >
            <Play aria-hidden="true" />
            Run a prompt
          </button>
          <button className="la-button" id="inspect-stats" onClick={scan}>
            Analyze tensor →
          </button>
        </aside>
      </div>
      <QuantizeLab tensor={tensor} region={region} jump={jump} />
      <QuantizeModel model={model} />
    </section>
  );
}
