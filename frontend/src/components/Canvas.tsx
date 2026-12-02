import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { AttentionMatrix, Matrix } from "../types";

export function usePalette() {
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const media = matchMedia("(prefers-color-scheme: dark)");
    const update = () => setRevision((v) => v + 1);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return revision;
}
export function palette() {
  const root = document.getElementById("lattice-app")!;
  const style = getComputedStyle(root);
  const rgb = (css: string) => {
    const span = document.createElement("span");
    span.hidden = true;
    span.style.color = css;
    root.append(span);
    const result = (
      getComputedStyle(span).color.match(/[\d.]+/g) || ["0", "0", "0"]
    )
      .slice(0, 3)
      .map(Number);
    span.remove();
    return result;
  };
  return {
    low: rgb(style.getPropertyValue("--la-soft")),
    high: rgb(style.getPropertyValue("--la-accent")),
    ink: style.color,
    inkRGB: rgb(style.color),
    onAccent: rgb(style.getPropertyValue("--la-onaccent")),
    line: rgb(style.getPropertyValue("--la-line")),
    zero: rgb(style.getPropertyValue("--la-gridzero")),
    neg: rgb(style.getPropertyValue("--la-gridneg")),
    pos: rgb(style.getPropertyValue("--la-gridpos")),
  };
}
type Palette = ReturnType<typeof palette>;
export function attentionColor(value: number, p: Palette, sqrt: boolean) {
  const strength = sqrt ? Math.sqrt(Math.max(0, value)) : value;
  return `rgb(${p.low.map((low, i) => Math.round(low + (p.high[i] - low) * strength)).join(",")})`;
}
export function attentionForeground(value: number, p: Palette, sqrt: boolean) {
  const strength = sqrt ? Math.sqrt(Math.max(0, value)) : value;
  const luminance = (rgb: number[]) =>
    rgb
      .map((v) => {
        v /= 255;
        return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
      })
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  const background = luminance(
    p.low.map((v, i) => v + (p.high[i] - v) * strength),
  );
  const contrast = (rgb: number[]) => {
    const a = luminance(rgb);
    return (Math.max(a, background) + 0.05) / (Math.min(a, background) + 0.05);
  };
  return `rgb(${(contrast(p.inkRGB) >= contrast(p.onAccent) ? p.inkRGB : p.onAccent).join(",")})`;
}
export function MatrixCanvas({
  id,
  label,
  values,
  scale = 1,
  selected,
  showValues = false,
  attention,
  query,
  selectedKey = 0,
  sqrt = true,
  onCell,
  active = true,
  style,
}: {
  id: string;
  label: string;
  values: Matrix;
  scale?: number;
  selected?: { r: number; c: number };
  showValues?: boolean;
  attention?: AttentionMatrix;
  query?: number;
  selectedKey?: number;
  sqrt?: boolean;
  onCell?: (row: number, col: number) => void;
  active?: boolean;
  style?: CSSProperties;
}) {
  const ref = useRef<HTMLCanvasElement>(null),
    colorRevision = usePalette();
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const draw = () => {
      const rect = canvas.getBoundingClientRect(),
        ctx = canvas.getContext("2d");
      if (!active || !rect.width || !ctx) return;
      const ratio = Math.min(2, devicePixelRatio || 1);
      canvas.width = Math.round(rect.width * ratio);
      canvas.height = Math.round(rect.height * ratio);
      ctx.scale(ratio, ratio);
      if (!values.length || !values[0].length) return;
      const p = palette(),
        nr = values.length,
        nc = values[0].length,
        cw = rect.width / nc,
        ch = rect.height / nr;
      for (let r = 0; r < nr; r++)
        for (let c = 0; c < nc; c++) {
          const value = values[r][c];
          if (attention) {
            ctx.fillStyle =
              c > attention.query_positions[r]
                ? `rgb(${p.line.join(",")})`
                : attentionColor(value || 0, p, sqrt);
            ctx.fillRect(
              c * cw + 0.35,
              r * ch + 0.35,
              Math.max(0.5, cw - 0.7),
              Math.max(0.5, ch - 0.7),
            );
          } else {
            const amount = Math.min(
                1,
                Math.abs(value || 0) / Math.max(scale, 1e-20),
              ),
              target = (value || 0) < 0 ? p.neg : p.pos;
            ctx.fillStyle =
              value === null
                ? "rgb(125,125,125)"
                : `rgb(${p.zero.map((z, i) => Math.round(z + (target[i] - z) * amount)).join(",")})`;
            ctx.fillRect(
              c * cw + 1,
              r * ch + 1,
              Math.max(1, cw - 2),
              Math.max(1, ch - 2),
            );
            if (showValues) {
              ctx.fillStyle = p.ink;
              ctx.font = "9px ui-monospace,monospace";
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(
                value === null ? "NaN" : value.toFixed(3),
                c * cw + cw / 2,
                r * ch + ch / 2,
              );
            }
          }
        }
      ctx.strokeStyle = p.ink;
      if (attention) {
        const row = attention.query_positions.indexOf(query ?? -1);
        if (row >= 0) {
          ctx.lineWidth = 1.5;
          ctx.strokeRect(0.75, row * ch + 0.75, rect.width - 1.5, ch - 1.5);
          ctx.lineWidth = 2;
          ctx.strokeRect(
            selectedKey * cw + 1,
            row * ch + 1,
            Math.max(1, cw - 2),
            Math.max(1, ch - 2),
          );
        }
      } else if (
        selected &&
        selected.r >= 0 &&
        selected.r < nr &&
        selected.c >= 0 &&
        selected.c < nc
      ) {
        ctx.lineWidth = 2;
        ctx.strokeRect(
          selected.c * cw + 1.5,
          selected.r * ch + 1.5,
          cw - 3,
          ch - 3,
        );
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();
    return () => observer.disconnect();
  }, [
    values,
    scale,
    selected?.r,
    selected?.c,
    showValues,
    attention,
    query,
    selectedKey,
    sqrt,
    active,
    colorRevision,
  ]);
  return (
    <canvas
      id={id}
      ref={ref}
      aria-label={label}
      style={style}
      onClick={(event) => {
        if (!values.length || !values[0].length || !onCell) return;
        const rect = event.currentTarget.getBoundingClientRect();
        onCell(
          Math.min(
            values.length - 1,
            Math.max(
              0,
              Math.floor(
                ((event.clientY - rect.top) / rect.height) * values.length,
              ),
            ),
          ),
          Math.min(
            values[0].length - 1,
            Math.max(
              0,
              Math.floor(
                ((event.clientX - rect.left) / rect.width) * values[0].length,
              ),
            ),
          ),
        );
      }}
    />
  );
}
