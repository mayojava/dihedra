import { useCallback, useEffect, useRef, useState } from "react";
import { api, message, terminal } from "./api";
import type {
  DriftEvent,
  Generation,
  Run,
  RunEvent,
  TokenEvent,
} from "./types";

export function useRuns() {
  const [run, setRun] = useState<Run | null>(null);
  const current = useRef<Run | null>(null);
  const [tokens, setTokens] = useState<TokenEvent[]>([]);
  const [tokenIndex, setTokenIndex] = useState(-1);
  const [drift, setDrift] = useState<DriftEvent | null>(null);
  const [history, setHistory] = useState<Run[]>([]);
  const [status, setStatus] = useState("Ready when you are.");
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [attentionRevision, setAttentionRevision] = useState(0);
  const refresh = useCallback(
    async () => setHistory(await api<Run[]>("/runs")),
    [],
  );
  const attach = useCallback((value: Run | null) => {
    current.current = value;
    setRun(value);
    setTokens([]);
    setTokenIndex(-1);
    setDrift(null);
    setError(value?.error || "");
    setStatus(value?.status || "No run selected for this model.");
    setAttentionRevision((v) => v + 1);
  }, []);
  useEffect(() => {
    if (!run?.id) return;
    const id = run.id;
    let active = true,
      sequence = 0;
    const source = new EventSource(`/api/runs/${id}/events`);
    const update = (patch: Partial<Run>) => {
      if (!active || current.current?.id !== id) return;
      current.current = { ...current.current, ...patch };
      setRun(current.current);
    };
    source.onmessage = (event) => {
      if (!active || current.current?.id !== id) return;
      try {
        const data = JSON.parse(event.data) as RunEvent;
        if (data.run_id !== id || data.seq <= sequence) return;
        sequence = data.seq;
        switch (data.type) {
          case "status":
            update({ status: data.status });
            setStatus(data.message);
            break;
          case "started":
            update({ status: "running", manifest: data.manifest });
            setStatus(
              `Generating · ${data.prompt_tokens.toLocaleString()} prompt tokens`,
            );
            break;
          case "token":
            setTokens((previous) => [...previous, data]);
            setTokenIndex(data.position);
            update({ response: data.response });
            break;
          case "drift":
            setDrift(data);
            break;
          case "attention":
            setAttentionRevision((v) => v + 1);
            break;
          default:
            update({
              status: data.type,
              ...(data.response !== undefined
                ? { response: data.response }
                : {}),
              ...(data.metrics ? { metrics: data.metrics } : {}),
              finish_reason: data.finish_reason,
              error: data.type === "failed" ? data.message : undefined,
            });
            setError(
              data.type === "failed"
                ? data.message || "Generation failed."
                : "",
            );
            setStatus(
              data.type === "completed"
                ? `Complete · ${data.finish_reason}`
                : data.type,
            );
            setAttentionRevision((v) => v + 1);
            source.close();
            refresh().catch((error) => setError(message(error)));
        }
      } catch (error) {
        setError(message(error));
      }
    };
    source.onerror = async () => {
      if (!active || current.current?.id !== id) return;
      try {
        const value = await api<Run>(`/runs/${id}`);
        if (!active || current.current?.id !== id) return;
        if (terminal(value.status)) {
          source.close();
          update(value);
          setStatus(
            value.status === "completed"
              ? `Complete · ${value.finish_reason || "saved run"}`
              : value.status,
          );
          setError(value.error || "");
          setAttentionRevision((v) => v + 1);
        } else setStatus("Connection interrupted · reconnecting…");
      } catch (error) {
        if (active) setError(message(error));
      }
    };
    return () => {
      active = false;
      source.close();
    };
  }, [run?.id, refresh]);
  const generate = async (modelId: string, settings: Generation) => {
    setStarting(true);
    setError("");
    setStatus("Queuing generation…");
    try {
      attach(await api<Run>("/runs", { model_id: modelId, ...settings }));
    } catch (error) {
      setError(message(error));
      setStatus("Generation could not start.");
    } finally {
      setStarting(false);
    }
  };
  const cancel = async () => {
    if (!current.current) return;
    try {
      await api(`/runs/${current.current.id}/cancel`, {});
      setStatus("Stopping after the current load or forward pass…");
      setRun((previous) =>
        previous ? { ...previous, status: "cancelling" } : previous,
      );
    } catch (error) {
      setError(message(error));
    }
  };
  return {
    run,
    current,
    tokens,
    drift,
    tokenIndex,
    setTokenIndex,
    history,
    status,
    error,
    starting,
    attentionRevision,
    refresh,
    attach,
    generate,
    cancel,
    busy: starting || Boolean(run && !terminal(run.status)),
  };
}
