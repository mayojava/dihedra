export async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch("/api" + path, {
    credentials: "same-origin",
    signal,
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  const data = await response.json().catch(() => {
    throw Error(`Server returned ${response.status}`);
  });
  if (!response.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail || data),
    );
  return data as T;
}
export const message = (error: unknown) =>
  error instanceof Error ? error.message : String(error);
export const n = (value: number) => value.toLocaleString("en-US");
export const val = (value: number | null | undefined) =>
  value == null ? "—" : Number(value).toPrecision(6);
export const signed = (value: number | null) =>
  value === null ? "nonfinite" : (value >= 0 ? "+" : "") + val(value);
export const terminal = (status: string) =>
  ["completed", "failed", "cancelled", "interrupted"].includes(status);
export const canonical = (tensor: { name: string; canonical_name?: string }) =>
  tensor.canonical_name || tensor.name;
