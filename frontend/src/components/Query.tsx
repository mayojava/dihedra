import { useEffect, useRef, useState } from "react";
import { api, message, n, val } from "../api";
import { useDihedra } from "../workspace";
import type { Analysis, TensorPage } from "../types";
import { ErrorMessage } from "./common";

const emptyFilters = { search: "", family: "", layer: "", order: "name" };
export function Query() {
  const {
    model,
    tensor,
    region,
    setRegion,
    view,
    setView,
    chooseTensor,
    scanRevision,
  } = useDihedra();
  const [filters, setFilters] = useState(emptyFilters),
    [page, setPage] = useState(0);
  const [catalog, setCatalog] = useState<TensorPage | null>(null),
    [error, setError] = useState("");
  const [analysis, setAnalysis] = useState<Analysis | null>(null),
    [analysisError, setAnalysisError] = useState(""),
    [scanning, setScanning] = useState(false);
  const scanRequest = useRef<AbortController | null>(null);
  useEffect(() => {
    setFilters(emptyFilters);
    setPage(0);
    setCatalog(null);
  }, [model?.id]);
  useEffect(() => {
    scanRequest.current?.abort();
    setAnalysis(null);
    setAnalysisError("");
    setScanning(false);
    return () => scanRequest.current?.abort();
  }, [tensor?.id, region.prefix.join(",")]);
  useEffect(() => {
    if (!model || view !== "query") return;
    const abort = new AbortController();
    const timer = setTimeout(() => {
      const params = new URLSearchParams({
        contains: filters.search,
        component: filters.family,
        sort: filters.order,
        offset: String(page * 8),
        limit: "8",
      });
      if (filters.layer !== "") params.set("layer", filters.layer);
      api<TensorPage>(
        `/models/${model.id}/tensors?${params}`,
        undefined,
        abort.signal,
      )
        .then((result) => {
          setCatalog(result);
          setError("");
        })
        .catch((error) => {
          if (!abort.signal.aborted) setError(message(error));
        });
    }, 180);
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [model?.id, filters, page, view]);
  const analyze = async () => {
    if (!tensor) return;
    scanRequest.current?.abort();
    const abort = new AbortController();
    scanRequest.current = abort;
    setScanning(true);
    setAnalysis(null);
    setAnalysisError("");
    try {
      const result = await api<Analysis>(
        `/tensors/${tensor.id}/analyze`,
        { top_k: 10, prefix: region.prefix },
        abort.signal,
      );
      if (!abort.signal.aborted) setAnalysis(result);
    } catch (error) {
      if (!abort.signal.aborted) setAnalysisError(message(error));
    } finally {
      if (!abort.signal.aborted) setScanning(false);
    }
  };
  useEffect(() => {
    if (scanRevision > 0) void analyze();
  }, [scanRevision]);
  const filter = (key: keyof typeof emptyFilters, value: string) => {
    setFilters((old) => ({ ...old, [key]: value }));
    setPage(0);
  };
  return (
    <section data-view="query" hidden={view !== "query"}>
      <div className="la-sectionhead">
        <h2>Ask the parameter catalog.</h2>
        <span className="la-tag">From imported files</span>
      </div>
      <div className="la-querybar">
        <label>
          Tensor name contains
          <input
            id="search"
            placeholder="Try mlp.up_proj or q_proj"
            value={filters.search}
            onChange={(e) => filter("search", e.target.value)}
          />
        </label>
        <label>
          Component
          <select
            id="family"
            value={filters.family}
            onChange={(e) => filter("family", e.target.value)}
          >
            <option value="">All components</option>
            {["attention", "mlp", "normalization", "embedding", "other"].map(
              (value) => (
                <option key={value} value={value}>
                  {value === "mlp"
                    ? "MLP"
                    : value[0].toUpperCase() + value.slice(1)}
                </option>
              ),
            )}
          </select>
        </label>
        <label>
          Block
          <input
            id="layer-filter"
            type="number"
            min={0}
            placeholder="All"
            value={filters.layer}
            onChange={(e) => filter("layer", e.target.value)}
          />
        </label>
      </div>
      <div className="la-row">
        <button
          className="la-button"
          id="largest"
          onClick={() => filter("order", "size")}
        >
          Largest tensors
        </button>
        <button
          className="la-button"
          id="clear-filters"
          onClick={() => {
            setFilters(emptyFilters);
            setPage(0);
          }}
        >
          Clear filters
        </button>
        <span className="la-spacer" />
        <label style={{ display: "flex", alignItems: "center", gap: 7 }}>
          Order
          <select
            id="order"
            value={filters.order}
            onChange={(e) => filter("order", e.target.value)}
          >
            <option value="name">Name</option>
            <option value="size">Elements ↓</option>
          </select>
        </label>
      </div>
      <div className="la-querymeta" id="query-meta" role="status">
        {catalog
          ? `${n(catalog.total)} matching tensors · ${n(catalog.elements)} stored elements · metadata read from files`
          : ""}
      </div>
      <ErrorMessage id="query-error">{error}</ErrorMessage>
      <table className="la-table">
        <thead>
          <tr>
            <th>Tensor · select to explore</th>
            <th>Shape / dtype</th>
            <th className="la-num">Elements</th>
          </tr>
        </thead>
        <tbody id="results">
          {catalog?.items.map((t) => (
            <tr key={t.id}>
              <td>
                <button
                  onClick={() => {
                    chooseTensor(t);
                    setView("explore");
                  }}
                >
                  {t.name}
                </button>
              </td>
              <td>
                {t.shape.map(n).join(" × ") || "scalar"} / {t.dtype}
              </td>
              <td className="la-num">{n(t.numel)}</td>
            </tr>
          ))}
          {catalog && !catalog.items.length && (
            <tr>
              <td className="la-empty" colSpan={3}>
                No matching tensors. Adjust the filters.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      <div className="la-queryfooter">
        <span id="page-info">
          Page {page + 1} of {Math.max(1, Math.ceil((catalog?.total || 0) / 8))}
        </span>
        <div className="la-row">
          <button
            className="la-button"
            id="prev"
            disabled={page === 0}
            onClick={() => setPage((v) => Math.max(0, v - 1))}
          >
            ← Previous
          </button>
          <button
            className="la-button"
            id="next"
            disabled={(page + 1) * 8 >= (catalog?.total || 0)}
            onClick={() => setPage((v) => v + 1)}
          >
            Next →
          </button>
        </div>
      </div>
      <div className="la-analysis">
        <div className="la-row la-between">
          <h2>Query actual values.</h2>
          <button
            className="la-button"
            id="analyze"
            disabled={scanning || !tensor}
            onClick={() => void analyze()}
          >
            Scan selected tensor
          </button>
        </div>
        <p className="la-small la-muted" id="analysis-name">
          {tensor?.name}
        </p>
        <p className="la-small la-muted" style={{ marginTop: 8 }}>
          Exact statistics and largest absolute values. Scans are limited to 20M
          elements in the selected slice.
        </p>
        <div className="la-status" id="analysis-status" role="status">
          {scanning
            ? "Scanning actual tensor values…"
            : analysis
              ? `${analysis.provenance} · ${analysis.scope} · ${n(analysis.finite)} finite / ${n(analysis.elements)} elements`
              : ""}
        </div>
        <ErrorMessage id="analysis-error">{analysisError}</ErrorMessage>
        <div id="analysis-results">
          {analysis && (
            <>
              <div className="la-results-summary">
                {(["mean", "std", "min", "max"] as const).map((key) => (
                  <span key={key}>
                    {key[0].toUpperCase() + key.slice(1)} {val(analysis[key])}
                  </span>
                ))}
              </div>
              <table className="la-table">
                <thead>
                  <tr>
                    <th>Coordinate</th>
                    <th>Value</th>
                    <th>Inspect</th>
                  </tr>
                </thead>
                <tbody>
                  {analysis.top_abs.map((value) => (
                    <tr key={`${value.row}:${value.col}`}>
                      <td>
                        [{[...region.prefix, value.row, value.col].join(", ")}]
                      </td>
                      <td className="la-mono">{String(value.value)}</td>
                      <td>
                        <button
                          className="la-button"
                          onClick={() => {
                            setRegion((old) => ({
                              ...old,
                              row: value.row,
                              col: value.col,
                              r0: value.row,
                              c0: value.col,
                            }));
                            setView("explore");
                          }}
                        >
                          Open weight →
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
