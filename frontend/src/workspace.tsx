import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { api, canonical, message, terminal } from "./api";
import { useRuns } from "./useRuns";
import type {
  Model,
  Tensor,
  TensorPage,
  Region,
  Runtime,
  Run,
  View,
} from "./types";

const emptyRegion = (tensor: Tensor, row = 0, col = 0): Region => ({
  row,
  col,
  r0: row,
  c0: col,
  prefix: Array(Math.max(0, tensor.shape.length - 2)).fill(0),
});
function saved(): {
  model?: string;
  tensor?: string;
  run?: string;
  guided?: boolean;
} {
  try {
    return JSON.parse(
      localStorage.getItem("dihedra.selection") ||
        localStorage.getItem("lattice.selection") ||
        "{}",
    );
  } catch {
    return {};
  }
}
function useWorkspaceState() {
  const [models, setModels] = useState<Model[]>([]);
  const available = useRef<Model[]>([]);
  const [model, setModel] = useState<Model | null>(null);
  const modelRef = useRef<Model | null>(null);
  const [tensors, setTensors] = useState<Tensor[]>([]);
  const [tensor, setTensor] = useState<Tensor | null>(null);
  const [layer, setLayer] = useState<number | null>(null);
  const [region, setRegion] = useState<Region>({
    row: 0,
    col: 0,
    r0: 0,
    c0: 0,
    prefix: [],
  });
  const [view, setView] = useState<View>("explore");
  const [guided, setGuided] = useState(saved().guided !== false);
  const [runtime, setRuntime] = useState<Runtime | null>(null);
  const [loading, setLoading] = useState(true);
  const [booted, setBooted] = useState(false);
  const [modal, setModal] = useState(false);
  const [modelDialogTab, setModelDialogTab] = useState<"local" | "hub">(
    "local",
  );
  const [downloadRequested, setDownloadRequested] = useState(0);
  const [toast, setToast] = useState("");
  const [scanRevision, setScanRevision] = useState(0);
  const [attentionTarget, setAttentionTarget] = useState<{
    run: string;
    position: number;
    layer?: number;
  } | null>(null);
  const version = useRef(0);
  const runs = useRuns();
  const chooseTensor = (
    value: Tensor,
    position?: { row: number; col: number },
  ) => {
    setTensor(value);
    setLayer(value.layer);
    setRegion(emptyRegion(value, position?.row, position?.col));
  };
  const refreshModels = async () => {
    const values = await api<Model[]>("/models");
    available.current = values;
    setModels(values);
    return values;
  };
  const chooseModel = async (id: string, preferred?: string) => {
    if (
      runs.current.current &&
      !terminal(runs.current.current.status) &&
      modelRef.current?.id !== id
    )
      throw Error("Stop the active run before switching models.");
    const selected = available.current.find((m) => m.id === id);
    if (!selected) return;
    const request = ++version.current;
    setLoading(true);
    try {
      const values: Tensor[] = [];
      do {
        const page = await api<TensorPage>(
          `/models/${id}/tensors?limit=1000&offset=${values.length}`,
        );
        if (request !== version.current) return;
        values.push(...page.items);
        if (values.length >= page.total || !page.items.length) break;
        if (values.length >= 10000) {
          setToast(
            "The layer browser shows the first 10,000 tensors. The Query workspace searches the full catalog.",
          );
          break;
        }
      } while (true);
      if (request !== version.current) return;
      modelRef.current = selected;
      setModel(selected);
      setTensors(values);
      const choice =
        values.find((t) => t.id === preferred) ||
        values.find((t) =>
          canonical(t).includes("layers.3.mlp.up_proj.weight"),
        ) ||
        values.find((t) => t.component === "mlp") ||
        values[0];
      if (choice) chooseTensor(choice);
      else {
        setTensor(null);
        setLayer(null);
      }
      if (runs.current.current?.model_id !== id) runs.attach(null);
      await runs.refresh();
    } finally {
      if (request === version.current) setLoading(false);
    }
  };
  const openRun = async (id: string) => {
    if (runs.busy)
      throw Error("Stop the active run before opening a saved run.");
    const value = await api<Run>(`/runs/${id}`);
    if (value.model_id !== modelRef.current?.id)
      await chooseModel(value.model_id);
    runs.attach(value);
  };
  useEffect(() => {
    let active = true;
    (async () => {
      if (import.meta.env.DEV) {
        const response = await fetch("/session", {
          credentials: "same-origin",
        });
        if (!response.ok)
          throw Error(
            "Start the Python server with ./start.sh before using Vite.",
          );
      }
      const [values, capabilities, health] = await Promise.all([
        api<Model[]>("/models"),
        api<Runtime>("/runtime").catch(() => null),
        api<{ active_run: string | null }>("/health"),
      ]);
      if (!active) return;
      available.current = values;
      setModels(values);
      setRuntime(capabilities);
      const preferences = saved(),
        params = new URLSearchParams(location.search);
      const requested = params.get("run");
      const id =
        health.active_run ||
        (/^[a-f0-9]{32}$/.test(requested || "") ? requested : null) ||
        preferences.run;
      let run: Run | null = null;
      if (id) run = await api<Run>(`/runs/${id}`).catch(() => null);
      if (!active) return;
      if (run && !values.some((m) => m.id === run!.model_id)) run = null;
      const modelId =
        run?.model_id ||
        values.find((m) => m.id === preferences.model)?.id ||
        values[0]?.id;
      if (modelId) await chooseModel(modelId, preferences.tensor);
      if (!active) return;
      if (run) runs.attach(run);
      await runs.refresh();
      const desired = params.get("view");
      if (
        [
          "explore",
          "playground",
          "lens",
          "drift",
          "attention",
          "compare",
          "query",
        ].includes(desired || "")
      )
        setView(desired as View);
      setBooted(true);
    })()
      .catch((error) => {
        if (active) setToast(message(error));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      version.current++;
    };
  }, []);
  useEffect(() => {
    if (!booted) return;
    try {
      localStorage.setItem(
        "dihedra.selection",
        JSON.stringify({
          model: model?.id,
          tensor: tensor?.id,
          run: runs.run?.id,
          guided,
        }),
      );
    } catch {
      /* Local storage can be disabled. */
    }
  }, [model?.id, tensor?.id, runs.run?.id, guided, booted]);
  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(""), 8000);
      return () => clearTimeout(timer);
    }
  }, [toast]);
  return {
    models,
    model,
    tensors,
    tensor,
    layer,
    setLayer,
    region,
    setRegion,
    view,
    setView,
    guided,
    setGuided,
    runtime,
    loading,
    booted,
    modal,
    setModal,
    modelDialogTab,
    setModelDialogTab,
    openModels: (tab: "local" | "hub" = "local") => {
      setModelDialogTab(tab);
      setModal(true);
    },
    downloadRequested,
    requestDownload: () => {
      setModal(true);
      setDownloadRequested((v) => v + 1);
    },
    toast,
    notify: setToast,
    runs,
    chooseModel,
    chooseTensor,
    refreshModels,
    openRun,
    scanRevision,
    scan: () => {
      setView("query");
      setScanRevision((v) => v + 1);
    },
    attentionTarget,
    inspectAttention: (block?: number) => {
      const event = runs.tokens[runs.tokenIndex];
      if (event && runs.run)
        setAttentionTarget({
          run: runs.run.id,
          position: event.context_position,
          layer: block,
        });
      setView("attention");
    },
  };
}
type Workspace = ReturnType<typeof useWorkspaceState>;
const Context = createContext<Workspace | null>(null);
export function WorkspaceProvider({ children }: { children: ReactNode }) {
  return (
    <Context.Provider value={useWorkspaceState()}>{children}</Context.Provider>
  );
}
export function useDihedra() {
  const value = useContext(Context);
  if (!value) throw Error("Missing workspace provider");
  return value;
}
