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

test("reads a response again with rounded weights and shows what moved", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await openPath(page, fixture("gpt2"));
  await page.locator("[data-nav=drift]").click();
  await expect(page.locator("#drift-status")).toContainText(
    "Compare with a quantized copy",
  );
  await page.locator("#drift-start").click();
  await expect(page.locator("#compare-quantized")).toHaveValue("");
  await expect(page.locator("#compare-note")).toContainText(
    "rounded in memory",
  );
  await page.locator("#compare-quantized").selectOption("Q4_0");
  await page.locator("#device").selectOption("cpu");
  await page.locator("#temperature").fill("0");
  await page.locator("#max-tokens").fill("3");
  await page.locator("#prompt").fill("Hello world");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete", {
    timeout: 30_000,
  });

  await page.locator("[data-nav=drift]").click();
  await expect(page.locator("#drift-status")).toContainText(
    "Weights rounded in memory with the GGUF Q4_0 reference code",
  );
  await expect(page.locator("#drift-bits")).toContainText("32 →");
  await expect(page.locator("#drift-agreement")).toContainText("%");
  const tokens = await page.locator("#drift-grid .la-drift-token").count();
  expect(tokens).toBeGreaterThan(0);
  const blocks = await page.locator("#drift-lens tbody tr").count();
  expect(blocks).toBeGreaterThan(0);
  await expect(page.locator("#drift-grid .la-drift-cell")).toHaveCount(
    tokens * blocks,
  );
  // Choosing a token shows what both copies made of it.
  await page.locator("#drift-grid .la-drift-token").first().click();
  await expect(page.locator("#drift-detail .la-eyebrow")).toHaveText(
    "Position 1",
  );
  await expect(page.locator("#drift-original")).toContainText("%");
  await expect(page.locator("#drift-quantized")).toContainText("%");

  // A run without the comparison says so instead of showing the old one.
  await page.locator("[data-nav=playground]").click();
  await page.locator("#compare-quantized").selectOption("");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete", {
    timeout: 30_000,
  });
  await page.locator("[data-nav=drift]").click();
  await expect(page.locator("#drift-status")).toContainText(
    "generated without a quantized copy",
  );

  // A GGUF model's weights are not rounded in memory.
  await openPath(page, fixture("wide-f32.gguf"));
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#compare-quantized")).toBeDisabled();
  await expect(page.locator("#compare-note")).toContainText(
    "Needs a Safetensors model",
  );
  expect(errors).toEqual([]);
});
