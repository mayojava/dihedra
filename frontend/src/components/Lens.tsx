import {
  Fragment,
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { canonical } from "../api";
import { useDihedra } from "../workspace";
import type { LensRow, TokenEvent } from "../types";
import {
  attentionColor,
  attentionForeground,
  palette,
  usePalette,
} from "./Canvas";

type Colors = ReturnType<typeof palette>;
type Metric = "produced" | "confidence";

const show = (text: string) =>
  text.replace(/\n/g, "↵").replace(/\t/g, "⇥") || "∅";
const quote = (text: string) => `“${show(text)}”`;
const percent = (value: number) =>
  `${(value * 100).toFixed(value >= 0.1 && value < 0.9995 ? 1 : 2)}%`;
const block = (index: number) => String(index).padStart(2, "0");
const strength = (row: LensRow, metric: Metric) =>
  metric === "produced" ? row.probability : row.top[0].probability;

/** Where the produced token takes the lead, and where it takes it for good. */
function formation(token: TokenEvent) {
  const rows = token.lens || [];
  const first = rows.findIndex((row) => row.rank === 1);
  let settled = rows.length;
  while (settled > 0 && rows[settled - 1].rank === 1) settled--;
  return { first, settled, last: rows.length - 1 };
}
function story(token: TokenEvent) {
  const rows = token.lens || [];
  const { first, settled, last } = formation(token);
  const final = rows[last];
  const produced = quote(token.token);
  if (final.rank !== 1)
    return `Sampling produced ${produced}, which the last block ranked #${final.rank} at ${percent(final.probability)}. Its top guess was ${quote(final.top[0].text)}.`;
  if (settled === 0)
    return `${produced} is the top guess from the first block to the last.`;
  if (settled === last)
    return `${produced} only becomes the top guess at the last block, ${block(last)}.`;
  if (settled === first)
    return `${produced} becomes the top guess at block ${block(first)} and stays there through block ${block(last)}, the last.`;
  return `${produced} first leads at block ${block(first)}, falls back, and holds the top spot from block ${block(settled)}.`;
}

const Column = memo(function Column({
  token,
  index,
  selectedRow,
  metric,
  colors,
  select,
}: {
  token: TokenEvent;
  index: number;
  selectedRow: number | null;
  metric: Metric;
  colors: Colors | null;
  select: (index: number, row?: number) => void;
}) {
  const rows = token.lens || [];
  return (
    <Fragment>
      <button
        className="la-lens-head"
        data-column={index}
        aria-pressed={selectedRow !== null}
        aria-label={`Output position ${token.position}, token ${show(token.token)}`}
        onClick={() => select(index)}
      >
        <span>#{token.position}</span>
        {show(token.token)}
      </button>
      {rows.map((row) => {
        const value = strength(row, metric);
        return (
          <button
            key={row.layer}
            className="la-lens-cell"
            data-match={row.rank === 1}
            aria-pressed={selectedRow === row.layer}
            aria-label={`Block ${row.layer}, output position ${token.position}: top guess ${show(row.top[0].text)} at ${percent(row.top[0].probability)}; produced token ${show(token.token)} at ${percent(row.probability)}, rank ${row.rank}`}
            title={`Block ${block(row.layer)} · top guess ${quote(row.top[0].text)} ${percent(row.top[0].probability)} · ${quote(token.token)} ${percent(row.probability)}, rank ${row.rank}`}
            style={
              colors
                ? {
                    background: attentionColor(value, colors, true),
                    color: attentionForeground(value, colors, true),
                  }
                : undefined
            }
            onClick={() => select(index, row.layer)}
          >
            {show(row.top[0].text)}
          </button>
        );
      })}
    </Fragment>
  );
});

export function Lens() {
  const {
    runs,
    model,
    tensors,
    layer,
    setLayer,
    view,
    setView,
    chooseTensor,
    inspectAttention,
  } = useDihedra();
  const [metric, setMetric] = useState<Metric>("produced");
  const [colors, setColors] = useState<Colors | null>(null);
  const colorRevision = usePalette();
  const grid = useRef<HTMLDivElement>(null);
  useEffect(() => {
    setColors(palette());
  }, [colorRevision]);
  const active = view === "lens";
  const tokens = runs.tokens;
  const captured = Boolean(tokens[0]?.lens?.length);
  const blocks = tokens[0]?.lens?.length || 0;
  const column = Math.max(0, Math.min(runs.tokenIndex, tokens.length - 1));
  const row = layer !== null && layer < blocks ? layer : blocks - 1;
  const token = captured ? tokens[column] : undefined;
  const reading = token?.lens?.[row];
  const select = useCallback(
    (index: number, selected?: number) => {
      runs.setTokenIndex(index);
      if (selected !== undefined) setLayer(selected);
    },
    [runs.setTokenIndex, setLayer],
  );
  useEffect(() => {
    if (active && captured)
      grid.current
        ?.querySelector(`[data-column="${column}"]`)
        ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active, captured, column]);
  const reason = !runs.run
    ? "Generate a response in the Playground with Capture logit lens on."
    : model && !model.capabilities.lens
      ? model.capabilities.lens_reason
      : !runs.run.settings.capture_lens
        ? "This run was generated without the logit lens. Turn on Capture logit lens and generate again."
        : runs.busy
          ? "Waiting for the first token…"
          : runs.run.metrics?.output_tokens
            ? "Loading this run’s readings…"
            : "This run ended before it produced a token.";
  const attention = Boolean(runs.run?.settings.capture_attention);
  return (
    <section data-view="lens" hidden={!active}>
      <div className="la-sectionhead">
        <h2>See each block’s best guess.</h2>
        <label className="la-lens-metric" hidden={!captured}>
          Color
          <select
            id="lens-metric"
            aria-label="What cell color shows"
            value={metric}
            onChange={(e) => setMetric(e.target.value as Metric)}
          >
            <option value="produced">Probability of the produced token</option>
            <option value="confidence">
              Confidence in each block’s top guess
            </option>
          </select>
        </label>
      </div>
      <p className="la-small la-muted" id="lens-source">
        {captured
          ? String(runs.run?.manifest?.lens_method || "Logit lens")
          : "Select a saved run or generate with the logit lens enabled."}
      </p>
      <div className="la-status" id="lens-status" role="status">
        {captured
          ? `${blocks} blocks · ${tokens.length} output tokens · the last block’s reading matched the model’s real output on every token`
          : reason}
      </div>
      <div id="lens-empty" className="la-placeholder" hidden={captured}>
        <p>
          The lens reads an actual run. Each block’s output is passed through
          the model’s own output layer to show which token it would pick if the
          model stopped there.
        </p>
        <button
          className="la-button la-primary"
          id="lens-start"
          style={{ marginTop: 16 }}
          onClick={() => setView("playground")}
        >
          Run with the lens →
        </button>
      </div>
      {active && captured && token && reading && (
        <div id="lens-body" className="la-attention-workspace">
          <div className="la-lens-main">
            <div className="la-row la-between la-small la-muted">
              <span>block ↓ / output token →</span>
              <span className="la-legend">
                0 <span className="la-attention-gradient" /> 1 ·{" "}
                {metric === "produced"
                  ? "probability of the produced token"
                  : "probability of the top guess"}
              </span>
            </div>
            <div className="la-lens-scroll">
              <div
                className="la-lens-grid"
                id="lens-grid"
                ref={grid}
                style={{
                  gridTemplateRows: `auto repeat(${blocks}, var(--la-lens-row))`,
                }}
              >
                <div className="la-lens-corner" />
                {token.lens!.map((item) => (
                  <div
                    key={item.layer}
                    className="la-lens-label"
                    data-selected={item.layer === row}
                  >
                    {block(item.layer)}
                    {item.layer === blocks - 1 ? " · out" : ""}
                  </div>
                ))}
                {tokens.map((item, index) => (
                  <Column
                    key={item.seq}
                    token={item}
                    index={index}
                    selectedRow={index === column ? row : null}
                    metric={metric}
                    colors={colors}
                    select={select}
                  />
                ))}
              </div>
            </div>
            <p className="la-small la-muted" style={{ marginTop: 10 }}>
              Each cell shows the block’s top guess. A bar on a cell’s left edge
              means that guess is the token that was produced. The last row is
              the model’s real prediction.
            </p>
            <details className="la-small la-muted" style={{ marginTop: 18 }}>
              <summary>Exact values for this token</summary>
              <table className="la-table la-lens-table">
                <thead>
                  <tr>
                    <th>Block</th>
                    <th>Top guesses</th>
                    <th className="la-num">{quote(token.token)}</th>
                    <th className="la-num">Rank</th>
                  </tr>
                </thead>
                <tbody id="lens-table">
                  {token.lens!.map((item) => (
                    <tr key={item.layer}>
                      <td>{block(item.layer)}</td>
                      <td>
                        {item.top
                          .map(
                            (guess) =>
                              `${show(guess.text)} ${percent(guess.probability)}`,
                          )
                          .join(" · ")}
                      </td>
                      <td className="la-num">
                        {item.probability.toPrecision(6)}
                      </td>
                      <td className="la-num">{item.rank}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </div>
          <aside className="la-attention-inspector">
            <div className="la-eyebrow">Selected reading</div>
            <h3 id="lens-selected-token" className="la-mono">
              {show(token.token)}
            </h3>
            <p className="la-small la-muted" id="lens-selected-id">
              Output position {token.position} · token ID {token.token_id} ·
              block {block(row)}
            </p>
            <p className="la-small" id="lens-story">
              {story(token)}
            </p>
            <div className="la-statline">
              <span>Produced token at this block</span>
              <code id="lens-probability">{percent(reading.probability)}</code>
            </div>
            <div className="la-statline">
              <span>Its rank among all tokens</span>
              <code id="lens-rank">{reading.rank.toLocaleString("en-US")}</code>
            </div>
            <h3 style={{ marginTop: 24 }}>Block {block(row)}’s top guesses</h3>
            <div id="lens-top">
              {reading.top.map((guess) => (
                <div className="la-prob" key={guess.id}>
                  <span title={show(guess.text)}>{show(guess.text)}</span>
                  <span className="la-probtrack">
                    <b
                      style={{
                        width: `${Math.max(0, Math.min(100, guess.probability * 100))}%`,
                      }}
                    />
                  </span>
                  <span>{percent(guess.probability)}</span>
                </div>
              ))}
            </div>
            <button
              className="la-button"
              id="lens-attention"
              style={{ marginTop: 18 }}
              disabled={!attention}
              title={
                attention
                  ? undefined
                  : "This run was generated without attention capture."
              }
              onClick={() => inspectAttention(row)}
            >
              Attention in block {block(row)} →
            </button>
            <button
              className="la-button"
              id="lens-weights"
              style={{ marginTop: 12 }}
              onClick={() => {
                const choice =
                  tensors.find(
                    (t) =>
                      t.layer === row &&
                      canonical(t).endsWith("mlp.up_proj.weight"),
                  ) || tensors.find((t) => t.layer === row);
                if (choice) {
                  chooseTensor(choice);
                  setView("explore");
                }
              }}
            >
              Block {block(row)} weights →
            </button>
            <div className="la-note la-learn" style={{ marginTop: 22 }}>
              <strong>A reading, not the mechanism.</strong>Each cell asks which
              token the model’s output layer would pick if the model stopped
              after that block. Early blocks were never trained to be read this
              way, so their guesses are rough. Only the last row is the model’s
              real prediction.
            </div>
          </aside>
        </div>
      )}
    </section>
  );
}
