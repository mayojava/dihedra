import { useEffect, useState } from "react";
import { api, message, n, signed, val } from "../api";
import { useLattice } from "../workspace";
import type { Comparison, TensorPage } from "../types";
import { ErrorMessage, NumberField } from "./common";
import { MatrixCanvas } from "./Canvas";

export function Compare() {
  const { models, model, tensor, region, view, notify } = useLattice();
  const [other, setOther] = useState(""),
    [result, setResult] = useState<Comparison | null>(null),
    [error, setError] = useState("");
  const [coordinate, setCoordinate] = useState({ row: 0, col: 0 }),
    [cell, setCell] = useState("Select a cell to inspect both values.");
  useEffect(() => {
    setResult(null);
    setError("");
    setCell("Select a cell to inspect both values.");
    if (!tensor || !other || view !== "compare") return;
    const abort = new AbortController();
    (async () => {
      const found = await api<TensorPage>(
        `/models/${other}/tensors?${new URLSearchParams({ contains: tensor.name, limit: "1000" })}`,
        undefined,
        abort.signal,
      );
      const match = found.items.find((t) => t.name === tensor.name);
      if (!match)
        throw Error("The selected checkpoint has no tensor with this name.");
      const value = await api<Comparison>(
        "/comparisons",
        {
          a: tensor.id,
          b: match.id,
          region: {
            row: region.r0,
            col: region.c0,
            rows: 16,
            cols: 16,
            prefix: region.prefix,
          },
        },
        abort.signal,
      );
      if (!abort.signal.aborted) {
        setResult(value);
        setCoordinate({ row: value.a.row, col: value.a.col });
      }
    })().catch((error) => {
      if (!abort.signal.aborted) setError(message(error));
    });
    return () => abort.abort();
  }, [other, tensor?.id, region.r0, region.c0, region.prefix.join(","), view]);
  const inspect = (row: number, col: number) => {
    if (!result) return;
    const r = row - result.a.row,
      c = col - result.a.col;
    if (
      !Number.isInteger(r) ||
      !Number.isInteger(c) ||
      r < 0 ||
      c < 0 ||
      r >= result.a.rows ||
      c >= result.a.cols
    ) {
      notify("Choose a coordinate in the visible comparison tile.");
      return;
    }
    setCoordinate({ row, col });
    setCell(
      `[${row}, ${col}] · A ${signed(result.a.values[r][c])} · B ${signed(result.b.values[r][c])} · Δ ${signed(result.delta[r][c])}`,
    );
  };
  return (
    <section data-view="compare" hidden={view !== "compare"}>
      <div className="la-sectionhead">
        <h2>Same tensor. Two checkpoints.</h2>
        <select
          id="compare-model"
          aria-label="Checkpoint B"
          value={other}
          onChange={(e) => setOther(e.target.value)}
        >
          <option value="">Choose checkpoint B</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
              {m.id === model?.id ? " (same checkpoint)" : ""}
            </option>
          ))}
        </select>
      </div>
      <p className="la-small la-muted" id="compare-path">
        {tensor
          ? `${tensor.name} · tile at [${region.r0}, ${region.c0}]${other ? "" : " · Open another checkpoint, then select it above."}`
          : ""}
      </p>
      <ErrorMessage id="compare-error">{error}</ErrorMessage>
      <div id="compare-content" hidden={!result}>
        {result && (
          <>
            <div className="la-compare">
              {[
                {
                  id: "a",
                  title: "A / Current checkpoint",
                  values: result.a.values,
                },
                {
                  id: "b",
                  title: "B / Selected checkpoint",
                  values: result.b.values,
                },
                { id: "d", title: "Δ / B − A", values: result.delta },
              ].map((item) => (
                <div key={item.id}>
                  <h3>{item.title}</h3>
                  <MatrixCanvas
                    id={`compare-${item.id}`}
                    label={
                      item.id === "d"
                        ? "Actual parameter differences"
                        : `Checkpoint ${item.id.toUpperCase()} real weights`
                    }
                    values={item.values}
                    scale={
                      item.id === "d"
                        ? Math.max(result.max_abs_delta || 0, 1e-12)
                        : Math.max(result.a.scale, result.b.scale)
                    }
                    active={view === "compare"}
                    onCell={(r, c) =>
                      inspect(result.a.row + r, result.a.col + c)
                    }
                  />
                  <span className="la-small" id={`compare-${item.id}-scale`}>
                    {item.id === "d"
                      ? result.max_abs_delta === 0
                        ? "All finite values are identical"
                        : `Difference scale ±${val(result.max_abs_delta)}`
                      : `Common scale ±${val(Math.max(result.a.scale, result.b.scale))}`}
                  </span>
                </div>
              ))}
            </div>
            <div className="la-deltastats">
              <div>
                <span className="la-small la-muted">
                  Mean absolute Δ · tile
                </span>
                <strong id="mad">{val(result.mean_abs_delta)}</strong>
              </div>
              <div>
                <span className="la-small la-muted">
                  Maximum absolute Δ · tile
                </span>
                <strong id="max-delta">{val(result.max_abs_delta)}</strong>
              </div>
              <div>
                <span className="la-small la-muted">
                  Finite coordinates compared
                </span>
                <strong id="compare-count">{n(result.count)}</strong>
              </div>
            </div>
            <div className="la-row" style={{ margin: "14px 0" }}>
              <label>
                Row
                <NumberField
                  id="compare-row"
                  style={{ width: 90 }}
                  min={result.a.row}
                  max={result.a.row + result.a.rows - 1}
                  value={coordinate.row}
                  commit={(row) => setCoordinate((old) => ({ ...old, row }))}
                />
              </label>
              <label>
                Column
                <NumberField
                  id="compare-col"
                  style={{ width: 90 }}
                  min={result.a.col}
                  max={result.a.col + result.a.cols - 1}
                  value={coordinate.col}
                  commit={(col) => setCoordinate((old) => ({ ...old, col }))}
                />
              </label>
              <button
                className="la-button"
                id="compare-inspect"
                onClick={() => inspect(coordinate.row, coordinate.col)}
              >
                Inspect coordinate
              </button>
            </div>
            <p
              className="la-small la-muted"
              id="compare-cell"
              aria-live="polite"
            >
              {cell}
            </p>
          </>
        )}
      </div>
      <div className="la-note la-learn" style={{ marginTop: 20 }}>
        <strong>Coordinate-aligned file values.</strong>Comparison checks the
        tensor name, shape and key architecture dimensions. Use related
        checkpoints whose axes have the same meaning.
      </div>
    </section>
  );
}
