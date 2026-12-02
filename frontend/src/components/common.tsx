import { useEffect, useRef, useState, type InputHTMLAttributes } from "react";
import { useLattice } from "../workspace";
import { canonical } from "../api";

export function ErrorMessage({
  id,
  children,
}: {
  id: string;
  children?: string;
}) {
  return (
    <div id={id} className="la-error" role="alert" hidden={!children}>
      {children}
    </div>
  );
}
export function NumberField({
  value,
  commit,
  ...props
}: Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange"> & {
  value: number;
  commit: (value: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const save = () => {
    const result = Math.max(
      Number(props.min ?? 0),
      Math.min(
        Number(props.max ?? Number.MAX_SAFE_INTEGER),
        Math.floor(Number(draft) || 0),
      ),
    );
    setDraft(String(result));
    commit(result);
  };
  return (
    <input
      {...props}
      type="number"
      value={draft}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={save}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          save();
          event.currentTarget.blur();
        }
      }}
    />
  );
}
export function Blocks({ trace = false }: { trace?: boolean }) {
  const container = useRef<HTMLDivElement>(null),
    [columns, setColumns] = useState(24);
  useEffect(() => {
    if (trace || !container.current) return;
    const element = container.current;
    const observer = new ResizeObserver(() =>
      setColumns(Math.max(4, Math.floor(element.clientWidth / 32))),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [trace]);
  const { model, tensors, tensor, layer, setLayer, chooseTensor } =
    useLattice();
  const groups: (number | null)[] = [...(model?.layers || [])];
  if (!trace && tensors.some((t) => t.layer === null)) groups.push(null);
  return (
    <div
      ref={container}
      className={trace ? "la-runlayers" : "la-blocks"}
      id={trace ? "trace-layers" : "blocks"}
      style={
        trace
          ? undefined
          : {
              gridTemplateColumns: `repeat(${Math.min(24, Math.max(1, groups.length), columns)}, minmax(0, 1fr))`,
            }
      }
    >
      {groups.map((value) => (
        <button
          key={value ?? "other"}
          className={trace ? undefined : "la-block"}
          aria-label={
            value === null
              ? "Other tensors"
              : trace
                ? `Inspect captured block ${value}`
                : `Block ${value}`
          }
          aria-pressed={value === (trace ? layer : tensor?.layer)}
          onClick={() => {
            if (trace) {
              setLayer(value);
              return;
            }
            const suffix = tensor
              ? canonical(tensor).replace(/^.*?(?:layers|h|blocks)\.\d+\./, "")
              : "";
            const choice =
              tensors.find(
                (t) => t.layer === value && canonical(t).endsWith(suffix),
              ) ||
              tensors.find(
                (t) =>
                  t.layer === value && canonical(t).includes("mlp.up_proj"),
              ) ||
              tensors.find((t) => t.layer === value);
            if (choice) chooseTensor(choice);
          }}
        >
          {value === null ? "∗" : String(value).padStart(2, "0")}
        </button>
      ))}
    </div>
  );
}
