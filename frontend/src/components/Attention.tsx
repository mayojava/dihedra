import { useEffect, useState } from "react";
import { api, message } from "../api";
import { useDihedra } from "../workspace";
import type {
  AttentionManifest,
  AttentionMatrix,
  AttentionToken,
} from "../types";
import { ErrorMessage } from "./common";
import {
  attentionColor,
  attentionForeground,
  MatrixCanvas,
  palette,
  usePalette,
} from "./Canvas";

const label = (token: AttentionToken) =>
  token.text.replace(/\n/g, "↵").replace(/\t/g, "⇥") || "∅";
export function Attention() {
  const {
    runs,
    model,
    layer: selectedLayer,
    view,
    setView,
    attentionTarget,
  } = useDihedra();
  const runId = runs.run?.id;
  const [stored, setStored] = useState<{
    run: string;
    data: AttentionManifest;
  } | null>(null);
  const [captured, setCaptured] = useState<{
    signature: string;
    data: AttentionMatrix;
  } | null>(null);
  const [query, setQuery] = useState<number | null>(null),
    [layer, setLayer] = useState(0),
    [head, setHead] = useState(0),
    [key, setKey] = useState(0),
    [sqrt, setSqrt] = useState(true);
  const [error, setError] = useState(""),
    [colors, setColors] = useState<ReturnType<typeof palette> | null>(null);
  const colorRevision = usePalette();
  useEffect(() => {
    setColors(palette());
  }, [colorRevision]);
  useEffect(() => {
    setStored(null);
    setCaptured(null);
    setQuery(null);
    setLayer(selectedLayer ?? 0);
    setHead(0);
    setKey(0);
    setError("");
  }, [runId]);
  useEffect(() => {
    if (attentionTarget && attentionTarget.run === runId) {
      setQuery(attentionTarget.position);
      if (attentionTarget.layer !== undefined) setLayer(attentionTarget.layer);
    }
  }, [attentionTarget, runId]);
  useEffect(() => {
    if (!runId || view !== "attention") return;
    const abort = new AbortController();
    api<AttentionManifest>(`/runs/${runId}/attention`, undefined, abort.signal)
      .then((data) => {
        setStored({ run: runId, data });
        setError("");
      })
      .catch((error) => {
        if (!abort.signal.aborted) setError(message(error));
      });
    return () => abort.abort();
  }, [runId, runs.attentionRevision, runs.run?.status, view]);
  const manifest = stored && stored.run === runId ? stored.data : null;
  const positions =
    manifest?.frames.flatMap((frame) => frame.query_positions) || [];
  const selected =
    query !== null && positions.includes(query)
      ? query
      : (manifest?.frames[0]?.query_positions.at(-1) ?? null);
  const selectedBlock = manifest?.layers.includes(layer)
    ? layer
    : (manifest?.layers[0] ?? 0);
  const frame = manifest?.frames.find(
    (frame) => selected !== null && frame.query_positions.includes(selected),
  );
  const signature = `${runId}:${frame?.step}:${selectedBlock}:${head}`;
  useEffect(() => {
    if (!runId || !frame || view !== "attention") return;
    const abort = new AbortController();
    api<AttentionMatrix>(
      `/runs/${runId}/attention/${frame.step}?layer=${selectedBlock}&head=${head}`,
      undefined,
      abort.signal,
    )
      .then((data) => {
        setCaptured({ signature, data });
        setKey((old) => Math.min(old, data.cols - 1));
        setError("");
      })
      .catch((error) => {
        if (!abort.signal.aborted) setError(message(error));
      });
    return () => abort.abort();
  }, [signature, view]);
  const matrix = captured?.signature === signature ? captured.data : null;
  const row =
    selected === null ? -1 : (matrix?.query_positions.indexOf(selected) ?? -1);
  const values = matrix && row >= 0 ? matrix.values[row] : [];
  const token = matrix && selected !== null ? matrix.tokens[selected] : null;
  const kv = model?.config.num_key_value_heads;
  const top = values
    .map((p, position) => ({ p, position }))
    .filter((item) => item.position <= (selected ?? -1))
    .sort((a, b) => b.p - a.p)
    .slice(0, 6);
  return (
    <section data-view="attention" hidden={view !== "attention"}>
      <div className="la-sectionhead">
        <h2>Follow where a token attends.</h2>
        <a
          className="la-button"
          id="attention-export"
          hidden={!manifest?.frames.length}
          href={runId ? `/api/runs/${runId}/attention/download` : undefined}
        >
          Download attention arrays
        </a>
      </div>
      <p className="la-small la-muted" id="attention-source">
        {manifest?.source ||
          "Select a saved run or generate with attention capture enabled."}
      </p>
      <div className="la-status" id="attention-status" role="status">
        {manifest?.frames.length
          ? `${manifest.layers.length} layers · ${manifest.heads} query heads · ${manifest.frames.length} captured steps · ${((manifest.uncompressed_bytes || 0) / 1024 ** 2).toFixed(2)} MiB of arrays`
          : manifest?.reason ||
            "Generate a response or select a saved run in the Playground."}
      </div>
      <ErrorMessage id="attention-error">{error}</ErrorMessage>
      <div
        id="attention-empty"
        className="la-placeholder"
        hidden={Boolean(manifest?.frames.length)}
      >
        <p>
          Attention maps come from an actual execution. Enable capture in the
          Playground, then run a short prompt.
        </p>
        <button
          className="la-button la-primary"
          id="attention-start"
          style={{ marginTop: 16 }}
          onClick={() => setView("playground")}
        >
          Run with attention →
        </button>
      </div>
      <div id="attention-body" hidden={!manifest?.frames.length}>
        <div className="la-attention-controls">
          <label>
            Query token
            <select
              id="attention-query"
              aria-label="Attention query token"
              value={selected ?? ""}
              onChange={(e) => setQuery(+e.target.value)}
            >
              {positions.map((position) => (
                <option key={position} value={position}>
                  #{position}{" "}
                  {manifest?.tokens[position]
                    ? label(manifest.tokens[position])
                    : ""}
                </option>
              ))}
            </select>
          </label>
          <label>
            Layer
            <select
              id="attention-layer"
              aria-label="Attention layer"
              value={selectedBlock}
              onChange={(e) => setLayer(+e.target.value)}
            >
              {manifest?.layers.map((value) => (
                <option key={value} value={value}>
                  Block {String(value).padStart(2, "0")}
                </option>
              ))}
            </select>
          </label>
          <label>
            Query head
            <select
              id="attention-head"
              aria-label="Attention query head"
              value={head}
              onChange={(e) => setHead(+e.target.value)}
            >
              {Array.from({ length: manifest?.heads || 0 }, (_, value) => (
                <option key={value} value={value}>
                  Head {String(value).padStart(2, "0")}
                </option>
              ))}
            </select>
          </label>
          <label>
            Contrast
            <select
              id="attention-contrast"
              value={sqrt ? "sqrt" : "linear"}
              onChange={(e) => setSqrt(e.target.value === "sqrt")}
            >
              <option value="sqrt">Square root</option>
              <option value="linear">Linear</option>
            </select>
          </label>
        </div>
        <div className="la-attention-workspace">
          <div>
            <div className="la-row la-between" style={{ margin: "14px 0" }}>
              <span className="la-eyebrow" id="attention-phase">
                {matrix
                  ? `${matrix.phase} · step ${matrix.step}${matrix.execution_device ? ` · ${matrix.execution_device.backend} / ${matrix.execution_device.name}` : ""}`
                  : ""}
              </span>
              <span className="la-small la-muted" id="attention-shape">
                {matrix
                  ? `${matrix.rows} queries × ${matrix.cols} keys · block ${matrix.layer}, head ${matrix.head}`
                  : ""}
              </span>
            </div>
            <div className="la-attention-matrix">
              <div className="la-row la-between la-small la-muted">
                <span>query ↓ / key →</span>
                <span id="attention-axis">
                  {matrix ? `Key positions 0–${matrix.cols - 1}` : ""}
                </span>
              </div>
              <MatrixCanvas
                id="attention-matrix"
                label="Actual attention probabilities for one layer and one query head; use the query selector and exact values table for keyboard access"
                values={matrix?.values || []}
                attention={matrix || undefined}
                query={selected ?? undefined}
                selectedKey={key}
                sqrt={sqrt}
                active={view === "attention"}
                style={{ height: matrix?.rows === 1 ? 110 : 340 }}
                onCell={(r, c) => {
                  if (matrix) {
                    setQuery(matrix.query_positions[r]);
                    setKey(c);
                  }
                }}
              />
            </div>
            <div
              className="la-row la-between la-small la-muted"
              style={{ marginTop: 10 }}
            >
              <span id="attention-cell" aria-live="polite">
                {values.length && selected !== null
                  ? key > selected
                    ? `Query #${selected} → key #${key}: causal mask`
                    : `Query #${selected} → key #${key}: ${values[key].toPrecision(9)}`
                  : "Select a cell for its exact probability."}
              </span>
              <span className="la-legend">
                0 <span className="la-attention-gradient" /> 1 · probability
              </span>
            </div>
            <div className="la-sectionhead">
              <h3>Keys for the selected query</h3>
              <span className="la-small la-muted">
                Color represents attention probability
              </span>
            </div>
            <div
              id="attention-token-strip"
              className="la-attention-token-strip"
              aria-label="Key tokens and their attention probabilities"
            >
              {matrix &&
                values.map((value, position) => (
                  <button
                    key={position}
                    aria-label={`Key ${position}, token ${matrix.tokens[position].id}: ${matrix.tokens[position].text}; probability ${value}`}
                    aria-pressed={position === key}
                    style={
                      colors
                        ? {
                            background:
                              position > (selected ?? -1)
                                ? "transparent"
                                : attentionColor(value, colors, sqrt),
                            color:
                              position > (selected ?? -1)
                                ? colors.ink
                                : attentionForeground(value, colors, sqrt),
                          }
                        : undefined
                    }
                    onClick={() => setKey(position)}
                  >{`${position} ${label(matrix.tokens[position]).slice(0, 16)}`}</button>
                ))}
            </div>
            <details className="la-small la-muted" style={{ marginTop: 18 }}>
              <summary>Exact values for this query</summary>
              <table className="la-table">
                <thead>
                  <tr>
                    <th>Key token</th>
                    <th>ID</th>
                    <th className="la-num">Probability</th>
                  </tr>
                </thead>
                <tbody id="attention-table">
                  {matrix &&
                    values.map((value, position) => (
                      <tr key={position}>
                        <td>
                          #{position} {label(matrix.tokens[position])}
                        </td>
                        <td>{matrix.tokens[position].id}</td>
                        <td className="la-num">
                          {position > (selected ?? -1)
                            ? "Masked (0)"
                            : value.toPrecision(9)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </details>
            <p className="la-small la-muted" style={{ marginTop: 18 }}>
              Only tokens actually evaluated by the model appear as queries. The
              final output token may not have a subsequent forward pass. Grey
              cells mark future tokens masked by causal attention.
            </p>
          </div>
          <aside className="la-attention-inspector">
            <div className="la-eyebrow">Selected query</div>
            <h3 id="attention-selected-token" className="la-mono">
              {token ? label(token) : ""}
            </h3>
            <p className="la-small la-muted" id="attention-selected-id">
              {token ? `Position ${selected} · token ID ${token.id}` : ""}
            </p>
            <div className="la-statline">
              <span>Row probability sum</span>
              <code id="attention-row-sum">
                {values.length
                  ? values.reduce((a, b) => a + b, 0).toFixed(7)
                  : ""}
              </code>
            </div>
            <div className="la-statline">
              <span>Query / KV head</span>
              <code id="attention-kv-head">
                {manifest
                  ? kv
                    ? `${head} / ${Math.floor(head / (manifest.heads / kv))}`
                    : String(head)
                  : ""}
              </code>
            </div>
            <h3 style={{ marginTop: 24 }}>Strongest connections</h3>
            <div id="attention-top">
              {matrix &&
                top.map((item) => (
                  <button
                    key={item.position}
                    className="la-attention-top-item"
                    onClick={() => setKey(item.position)}
                  >
                    <span>{`#${item.position} ${label(matrix.tokens[item.position])}`}</span>
                    <code>{(item.p * 100).toFixed(3)}%</code>
                  </button>
                ))}
            </div>
            <div className="la-note la-learn" style={{ marginTop: 22 }}>
              <strong>One head, one layer.</strong>These are post-softmax
              probabilities from this run. They are not averaged across heads.
              Attention is a routing signal, not a causal explanation of the
              answer.
            </div>
          </aside>
        </div>
      </div>
    </section>
  );
}
