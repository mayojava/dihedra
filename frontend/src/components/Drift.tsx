import type { DriftEvent, DriftToken } from "../types";
import { useDihedra } from "../workspace";

const percent = (value: number) => `${(value * 100).toPrecision(3)}%`;
const bitsText = (value: number) =>
  value < 0.001 ? "under 0.001 bits" : `${value.toPrecision(3)} bits`;
const shown = (text: string) => text.replace(/\n/g, "↵") || "∅";
/** Drift as a share of the block's own output: 0 is untouched, 25% and more is dark. */
const shade = (value: number) =>
  `color-mix(in srgb, var(--la-positive) ${Math.round(Math.min(1, value / 0.25) * 100)}%, var(--la-soft))`;

function Summary({ drift }: { drift: DriftEvent }) {
  const done = drift.quantization;
  return (
    <div className="la-quant-tiles" id="drift-summary">
      <div>
        <span>Weights</span>
        <strong id="drift-bits">
          {done.stored_bits_per_weight} →{" "}
          {Number(done.bits_per_weight.toFixed(2))} bits
        </strong>
        <small>
          {done.format} on {done.tensors_quantized} matrices,{" "}
          {done.tensors_kept} tensors kept as they are
        </small>
      </div>
      <div>
        <span>Same top token</span>
        <strong id="drift-agreement">{percent(drift.agreement)}</strong>
        <small>of {drift.tokens.length} positions</small>
      </div>
      <div>
        <span>Prediction shift</span>
        <strong id="drift-divergence">
          {bitsText(drift.mean_divergence_bits)}
        </strong>
        <small>
          average per token, at most {bitsText(drift.max_divergence_bits)}
        </small>
      </div>
      <div>
        <span>Block outputs moved</span>
        <strong id="drift-depth">
          {percent(drift.drift_by_block[0])} →{" "}
          {percent(drift.drift_by_block[drift.blocks - 1])}
        </strong>
        <small>first block → last block</small>
      </div>
    </div>
  );
}

function Detail({ token, blocks }: { token: DriftToken; blocks: number }) {
  return (
    <aside className="la-drift-detail" id="drift-detail">
      <div className="la-eyebrow">Position {token.position + 1}</div>
      <h3 className="la-mono">{shown(token.text)}</h3>
      <div className="la-statline">
        <span>Original gave it</span>
        <code id="drift-original">{percent(token.original.probability)}</code>
      </div>
      <div className="la-statline">
        <span>Quantized copy gives it</span>
        <code id="drift-quantized">{percent(token.quantized.probability)}</code>
      </div>
      <div className="la-statline">
        <span>Quantized copy's top token</span>
        <code id="drift-top">
          {shown(token.quantized.top.text)}{" "}
          {token.agrees ? "(the same)" : "(different)"}
        </code>
      </div>
      <div className="la-statline">
        <span>Prediction shift</span>
        <code>{bitsText(token.divergence_bits)}</code>
      </div>
      {token.lens && (
        <table className="la-drift-lens" id="drift-lens">
          <thead>
            <tr>
              <th>Block</th>
              <th>Original reads</th>
              <th>Copy reads</th>
              <th>Moved</th>
            </tr>
          </thead>
          <tbody>
            {token.lens
              .slice()
              .reverse()
              .map((row) => (
                <tr key={row.layer} data-same={row.same}>
                  <td>
                    {row.layer + 1} of {blocks}
                  </td>
                  <td className="la-mono">{shown(row.original.text)}</td>
                  <td className="la-mono">{shown(row.quantized.text)}</td>
                  <td>{percent(token.drift[row.layer])}</td>
                </tr>
              ))}
          </tbody>
        </table>
      )}
    </aside>
  );
}

/** One response read by the model and by a quantized copy of it. */
export function Drift() {
  const { view, setView, runs } = useDihedra();
  const active = view === "drift";
  const drift = runs.drift;
  const column = Math.max(
    0,
    Math.min(runs.tokenIndex, (drift?.tokens.length ?? 1) - 1),
  );
  const reason = !runs.run
    ? "Generate a response in the Playground with Compare with a quantized copy set to a format."
    : !runs.run.settings.compare_quantized
      ? "This run was generated without a quantized copy. Choose a format under Compare with a quantized copy and generate again."
      : runs.busy
        ? "Generating, then reading the response again with rounded weights…"
        : "This run ended before the comparison was made.";
  return (
    <section data-view="drift" hidden={!active}>
      <div className="la-sectionhead">
        <h2>What rounding the weights changes.</h2>
      </div>
      {!drift ? (
        <div className="la-note" id="drift-empty">
          <p id="drift-status">{reason}</p>
          <button
            className="la-button"
            id="drift-start"
            onClick={() => setView("playground")}
          >
            Open the Playground
          </button>
        </div>
      ) : (
        <>
          <p className="la-small la-muted" id="drift-status">
            {drift.method} Nothing was written to disk.
          </p>
          <Summary drift={drift} />
          <div className="la-drift-body">
            <div className="la-drift-main">
              <div className="la-eyebrow">
                How far each block's output moved · last block on top
              </div>
              <div
                className="la-drift-grid"
                id="drift-grid"
                style={{
                  gridTemplateColumns: `auto repeat(${drift.tokens.length}, minmax(34px, 96px))`,
                }}
              >
                {Array.from(
                  { length: drift.blocks },
                  (_, i) => drift.blocks - 1 - i,
                ).map((layer) => [
                  <span className="la-drift-label" key={`l${layer}`}>
                    {layer + 1}
                  </span>,
                  ...drift.tokens.map((token) => (
                    <button
                      key={`${layer}-${token.position}`}
                      className="la-drift-cell"
                      data-column={token.position}
                      data-selected={token.position === column || undefined}
                      data-differs={
                        token.lens
                          ? !token.lens[layer].same || undefined
                          : undefined
                      }
                      style={{ background: shade(token.drift[layer]) }}
                      title={`Block ${layer + 1}, “${shown(token.text)}”: moved ${percent(token.drift[layer])}`}
                      onClick={() => runs.setTokenIndex(token.position)}
                    />
                  )),
                ])}
                <span className="la-drift-label" />
                {drift.tokens.map((token) => (
                  <button
                    key={token.position}
                    className="la-drift-token la-mono"
                    data-selected={token.position === column || undefined}
                    data-agrees={token.agrees}
                    title={
                      token.agrees
                        ? "Both predict the same token here"
                        : `The copy predicts “${shown(token.quantized.top.text)}” here`
                    }
                    onClick={() => runs.setTokenIndex(token.position)}
                  >
                    {shown(token.text)}
                  </button>
                ))}
              </div>
              <p className="la-small la-muted" id="drift-legend">
                <span
                  className="la-drift-key"
                  style={{ background: shade(0) }}
                />{" "}
                unchanged
                <span
                  className="la-drift-key"
                  style={{ background: shade(0.25) }}
                />{" "}
                moved by a quarter of its size or more
                {drift.lens_available
                  ? " · a dot marks a block whose best guess changed · a struck-through token is one the copy would not have chosen"
                  : ` · ${drift.lens_reason}`}
              </p>
            </div>
            <Detail token={drift.tokens[column]} blocks={drift.blocks} />
          </div>
        </>
      )}
    </section>
  );
}
