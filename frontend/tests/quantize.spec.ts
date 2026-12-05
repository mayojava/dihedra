import { test, expect, type Page } from "@playwright/test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const fixture = (name: string) =>
  `${root}/frontend/.test-data/fixtures/fixture-${name}`;
async function openPath(page: Page, path: string) {
  await page.locator("#open-model").click();
  await page.locator("#model-path").fill(path);
  await page.locator("#import-path").click();
  await expect(page.locator("#model-modal")).toBeHidden();
  await expect(page.locator("#tensor-name")).not.toBeEmpty();
}

test("rounds one tensor in the lab and shows where its weights moved", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await openPath(page, fixture("wide-f32.gguf"));
  const lab = page.locator("#quant-lab");
  await expect(lab.locator("#quant-how")).toContainText("Q4_0.");
  // Nothing is measured until asked for.
  await expect(lab.locator("#quant-summary")).toHaveCount(0);
  await lab.locator("#quant-run").click();
  await expect(lab.locator("#quant-bits")).toHaveText("32 → 4.5");
  await expect(lab.locator("#quant-relative")).toContainText("%");
  // One block of 32 weights, each drawn before and after, on a grid of 16 values.
  await expect(lab.locator("#quant-block circle")).toHaveCount(64);
  await expect(lab.locator("#quant-block .la-quant-level")).toHaveCount(16);
  await expect(lab.locator("#quant-hist b")).toHaveCount(64);
  await expect(lab.locator("#quant-block-note")).toContainText(
    "one of the 16 values a weight may take",
  );
  await lab.locator("#quant-table summary").click();
  await expect(lab.locator("#quant-table tbody tr")).toHaveCount(32);

  // Another format measures again; 255 levels are too many to draw.
  await lab.locator("#quant-format").selectOption("Q8_0");
  await expect(lab.locator("#quant-bits")).toHaveText("32 → 8.5");
  await expect(lab.locator("#quant-block .la-quant-level")).toHaveCount(0);
  await expect(lab.locator("#quant-block-note")).toContainText(
    "255 allowed values",
  );

  // Moving the selected weight moves the block that is drawn.
  const heading = lab.locator(".la-quant-grid .la-eyebrow").first();
  await page.locator("#col").fill("70");
  await page.locator("#col").press("Enter");
  await expect(heading).toContainText("from position 64");
  await lab.locator("#quant-worst").click();
  await expect(lab.locator("#quant-block circle")).toHaveCount(64);
  expect(errors).toEqual([]);
});

test("quantizes a whole GGUF with llama.cpp and opens the result", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await openPath(page, fixture("gpt2"));
  await expect(page.locator("#quant-unavailable")).toContainText(
    "starts from a GGUF file",
  );
  await expect(page.locator("#quant-start")).toHaveCount(0);

  await openPath(page, fixture("wide-f32.gguf"));
  const panel = page.locator("#quant-model");
  await expect(panel.locator("h3")).toContainText("fixture-wide-f32");
  await expect(panel.locator("#quant-targets tbody tr")).toHaveCount(12);
  await expect(panel.locator("#quant-source-note")).toHaveCount(0);
  await expect(panel.locator("#quant-plan")).toContainText("free on this disk");
  await panel.locator("input[value=Q5_K_M]").check();
  await expect(panel.locator("#quant-start")).toHaveText("Quantize to Q5_K_M");
  await panel.locator("#quant-start").click();
  await expect(panel.locator("#quant-job")).toHaveAttribute(
    "data-status",
    "completed",
    { timeout: 30_000 },
  );
  await expect(panel.locator("#quant-job-status")).toContainText(
    "Made the Q5_K_M file of fixture-wide-f32",
  );
  await panel.locator("#quant-open").click();
  await expect(panel.locator("h3")).toContainText("fixture-wide.Q5_K_M");
  // The result is itself quantized, and the panel says what starting from it means.
  await expect(panel.locator("#quant-source-note")).toContainText(
    "already quantized (Q5_K_M)",
  );
  await expect(page.locator("#tensor-sub")).toContainText(/Q5_K|Q6_K|F32/);
  expect(errors).toEqual([]);
});
