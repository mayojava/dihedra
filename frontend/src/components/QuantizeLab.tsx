import { useEffect, useState } from "react";
import { api, message, n, val } from "../api";
import type {
  QuantBlock,
  QuantFormat,
  QuantPreview,
  Region,
  Tensor,
} from "../types";
import { ErrorMessage } from "./common";
import { bytes } from "./MachineFit";

const bits = (value: number) => `${Number(value.toFixed(2))} bits`;
const percent = (value: number | null) =>
  value == null ? "—" : `${(value * 100).toPrecision(3)}%`;

/** One block of weights: where each one was, and the allowed value it moved to. */
function BlockChart({ block }: { block: QuantBlock }) {
  const width = 640,
    height = 230,
    left = 8,
    right = 8,
    top = 12,
    bottom = 12;
  const drawGrid = block.grid && block.grid.length <= 40 ? block.grid : [];
  const all = [...block.values, ...block.restored, ...drawGrid];
  const low = Math.min(...all),
    high = Math.max(...all),
    span = high - low || 1;
  const x = (i: number) =>
    left + ((i + 0.5) / block.values.length) * (width - left - right);
  const y = (v: number) =>
    top + (1 - (v - low) / span) * (height - top - bottom);
  const radius = block.values.length > 64 ? 1.4 : 3.2;
  return (
    <svg
      className="la-quant-chart"
      id="quant-block"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`${block.values.length} weights before and after rounding`}
    >
      {drawGrid.map((level, i) => (
        <line
          key={i}
          className="la-quant-level"
          x1={left}
          x2={width - right}
          y1={y(level)}
          y2={y(level)}
        />
      ))}
      {low < 0 && high > 0 && (
        <line
          className="la-quant-zero"
          x1={left}
          x2={width - right}
          y1={y(0)}
          y2={y(0)}
        />
      )}
      {block.values.map((value, i) => (
        <g key={i} data-selected={i === block.selected || undefined}>
          <title>{`${val(value)} stored as ${val(block.restored[i])}`}</title>
          <line
            className="la-quant-move"
            x1={x(i)}
            x2={x(i)}
            y1={y(value)}
            y2={y(block.restored[i])}
          />
          <circle
            className="la-quant-before"
            cx={x(i)}
            cy={y(value)}
            r={radius}
          />
          <circle
            className="la-quant-after"
            cx={x(i)}
            cy={y(block.restored[i])}
            r={radius}
          />
        </g>
      ))}
    </svg>
  );
}

function ErrorHistogram({
  limit,
  counts,
}: {
  limit: number;
  counts: number[];
}) {
  const peak = Math.max(1, ...counts);
  return (
    <div>
      <div
        className="la-hist la-quant-hist"
        id="quant-hist"
        role="img"
        aria-label="How far weights moved, across the whole tensor"
      >
        {counts.map((count, i) => (
          <b
            key={i}
            style={{ height: `${Math.max(1, (count / peak) * 100)}%` }}
          />
        ))}
      </div>
      <div className="la-quant-axis la-small la-muted">
        <span>−{val(limit)}</span>
        <span>no change</span>
        <span>+{val(limit)}</span>
      </div>
    </div>
  );
}

export function QuantizeLab({
  tensor,
  region,
  jump,
}: {
  tensor: Tensor;
  region: Region;
  jump: (row: number, col: number) => void;
}) {
  const [formats, setFormats] = useState<QuantFormat[]>([]),
    [format, setFormat] = useState("Q4_0");
  const [result, setResult] = useState<QuantPreview | null>(null),
    [block, setBlock] = useState<QuantBlock | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const prefix = region.prefix.join(",");

  useEffect(() => {
    api<QuantFormat[]>("/quantization/formats")
      .then(setFormats)
      .catch((e) => setError(message(e)));
  }, []);
  // A different tensor or slice starts over; nothing is measured until asked.
  useEffect(() => {
    setResult(null);
    setBlock(null);
    setError("");
  }, [tensor.id, prefix]);

  const request = (summary: boolean, name = format) =>
    api<QuantPreview>(`/tensors/${tensor.id}/quantize`, {
      format: name,
      row: region.row,
      col: region.col,
      prefix: region.prefix,
      summary,
    });
  const run = async (name = format) => {
    setBusy(true);
    setError("");
    try {
      const next = await request(true, name);
      setResult(next);
      setBlock(next.block ?? null);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  // Moving the selection only needs its block again, not another scan of the tensor.
  const measured = result?.applies ? result.format.id : "";
  useEffect(() => {
    if (!measured) return;
    let current = true;
    request(false, measured)
      .then((next) => current && setBlock(next.block ?? null))
      .catch((e) => current && setError(message(e)));
    return () => {
      current = false;
    };
  }, [measured, region.row, region.col]);

  const chosen = formats.find((item) => item.id === format);
  const stored = result?.stored_bits_per_weight;
  return (
    <section className="la-quant" id="quant-lab" aria-label="Quantization lab">
      <div className="la-quant-head">
        <div>
          <div className="la-eyebrow">Quantization lab</div>
          <h3>Round this tensor to fewer bits</h3>
          <p className="la-small la-muted">
            Nothing is written to disk. The rounding is done by the reference
            GGUF code, so these are the numbers a file would hold.
          </p>
        </div>
        <div className="la-quant-controls">
          <label>
            Format
            <select
              id="quant-format"
              value={format}
              onChange={(e) => {
                setFormat(e.target.value);
                if (result) run(e.target.value);
              }}
            >
              {formats.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.id} · {bits(item.bits_per_weight)} per weight
                </option>
              ))}
            </select>
          </label>
          <button
            className="la-button la-primary"
            id="quant-run"
            disabled={busy || !formats.length}
            onClick={() => run()}
          >
            {busy ? "Quantizing…" : "Quantize"}
          </button>
        </div>
      </div>
      {chosen && (
        <p className="la-quant-how" id="quant-how">
          <strong>{chosen.id}.</strong> {chosen.how}
        </p>
      )}
      <ErrorMessage id="quant-error">{error}</ErrorMessage>
      {result && !result.applies && (
        <p className="la-note" id="quant-skip">
          {result.reason}
        </p>
      )}
      {result?.applies && result.error && (
        <>
          <div className="la-quant-tiles" id="quant-summary">
            <div>
              <span>Bits per weight</span>
              <strong id="quant-bits">
                {stored ? `${Number(stored.toFixed(2))} → ` : ""}
                {Number(result.format.bits_per_weight.toFixed(2))}
              </strong>
            </div>
            <div>
              <span>Size of this tensor</span>
              <strong id="quant-size">
                {stored
                  ? `${bytes(Math.ceil((result.elements * stored) / 8))} → `
                  : ""}
                {bytes(result.bytes ?? 0)}
              </strong>
            </div>
            <div>
              <span>Typical error</span>
              <strong id="quant-relative">
                {percent(result.error.relative)}
              </strong>
              <small>of a typical weight's size</small>
            </div>
            <div>
              <span>Largest error</span>
              <strong id="quant-max">{val(result.error.max_abs)}</strong>
              <small>
                {n(result.error.changed)} of {n(result.elements)} weights
                changed
              </small>
            </div>
          </div>
          {result.note && (
            <p className="la-small la-muted" id="quant-note">
              {result.note}
            </p>
          )}
          <div className="la-quant-grid">
            {block && (
              <div>
                <div className="la-eyebrow">
                  {block.length} weights at row {n(block.row)}, from position{" "}
                  {n(block.start)}
                </div>
                <BlockChart block={block} />
                <p className="la-small la-muted" id="quant-block-note">
                  <span className="la-quant-key before" /> original
                  <span className="la-quant-key after" /> stored
                  {block.scale != null &&
                    ` · scale ${val(Math.abs(block.scale))}` +
                      (block.minimum != null
                        ? `, minimum ${val(block.minimum)}`
                        : "")}
                  {block.grid &&
                    (block.grid.length <= 40
                      ? ` · each line is one of the ${block.grid.length} values a weight may take`
                      : ` · ${block.grid.length} allowed values, too close together to draw`)}
                </p>
                <button
                  className="la-button"
                  id="quant-worst"
                  onClick={() =>
                    result.worst_block &&
                    jump(result.worst_block.row, result.worst_block.col)
                  }
                >
                  Show the block with the most error
                </button>
              </div>
            )}
            <div>
              <div className="la-eyebrow">
                How far weights moved · {result.scope}
              </div>
              <ErrorHistogram {...result.histogram!} />
              {block?.codes && (
                <details className="la-small" id="quant-table">
                  <summary>This block as stored</summary>
                  <div className="la-quant-table">
                    <table>
                      <thead>
                        <tr>
                          <th>Position</th>
                          <th>Original</th>
                          <th>Step</th>
                          <th>Stored as</th>
                          <th>Error</th>
                        </tr>
                      </thead>
                      <tbody>
                        {block.values.map((value, i) => (
                          <tr
                            key={i}
                            data-selected={i === block.selected || undefined}
                          >
                            <td>{n(block.start + i)}</td>
                            <td>{val(value)}</td>
                            <td>{block.codes![i]}</td>
                            <td>{val(block.restored[i])}</td>
                            <td>{val(block.restored[i] - value)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
