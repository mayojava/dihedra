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
async function generate(page: Page) {
  await page.locator("#device").selectOption("cpu");
  await page.locator("#temperature").fill("0");
  await page.locator("#max-tokens").fill("3");
  await page.locator("#prompt").fill("Hello world");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete");
}

test("reads every block's guess for each token and links to attention and weights", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await openPath(page, fixture("gpt2"));
  await page.locator("[data-nav=lens]").click();
  await expect(page.locator("#lens-status")).toContainText(
    "Generate a response",
  );
  await expect(page.locator("#lens-body")).toHaveCount(0);
  await page.locator("#lens-start").click();
  await expect(page.locator("#capture-lens")).toBeEnabled();
  await expect(page.locator("#capture-lens")).toBeChecked();
  await generate(page);
  const tokens = await page.locator("#tokens button").count();
  expect(tokens).toBeGreaterThan(0);
  await page.locator("#tokens button").first().click();
  await page.locator("#inspect-lens").click();

  await expect(page.locator("#lens-source")).toContainText("Logit lens");
  await expect(page.locator("#lens-status")).toContainText(
    `2 blocks · ${tokens} output tokens`,
  );
  await expect(page.locator("#lens-status")).toContainText("matched");
  const heads = page.locator("#lens-grid .la-lens-head");
  const cells = page.locator("#lens-grid .la-lens-cell");
  await expect(heads).toHaveCount(tokens);
  await expect(cells).toHaveCount(2 * tokens);
  await expect(heads.first()).toHaveAttribute("aria-pressed", "true");
  // At temperature 0 the last block's top guess is the token that was produced.
  const produced = await page.locator("#tokens button").first().textContent();
  await expect(cells.nth(1)).toHaveText(produced!);
  await expect(cells.nth(1)).toHaveAttribute("data-match", "true");

  await cells.nth(1).click();
  await expect(page.locator("#lens-selected-id")).toContainText("block 01");
  await expect(page.locator("#lens-rank")).toHaveText("1");
  await expect(page.locator("#lens-top .la-prob")).toHaveCount(3);
  await expect(page.locator("#lens-story")).toContainText("top guess");
  await page.locator("#lens-body details summary").click();
  await expect(page.locator("#lens-table tr")).toHaveCount(2);
  await page.locator("#lens-metric").selectOption("confidence");
  await expect(cells).toHaveCount(2 * tokens);

  await cells.nth(0).click();
  await expect(page.locator("#lens-selected-id")).toContainText("block 00");
  await page.locator("#lens-attention").click();
  await expect(page.locator("#attention-layer")).toHaveValue("0");
  await expect(page.locator("#attention-shape")).toContainText("block 0");
  await page.locator("[data-nav=lens]").click();
  await cells.nth(1).click();
  await page.locator("#lens-weights").click();
  await expect(
    page.locator("#blocks button[aria-pressed=true]"),
  ).toHaveAttribute("aria-label", "Block 1");

  // A run without the lens says so instead of showing an empty grid.
  await page.locator("[data-nav=playground]").click();
  await page.locator("#capture-lens").uncheck();
  await generate(page);
  await page.locator("[data-nav=lens]").click();
  await expect(page.locator("#lens-status")).toContainText(
    "generated without the logit lens",
  );
  await expect(page.locator("#lens-body")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("offers the lens on an untested architecture, off until asked for", async ({
  page,
}) => {
  await page.goto("/");
  await openPath(page, fixture("gpt-neo"));
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#capture-untested")).toBeVisible();
  await expect(page.locator("#capture-lens")).toBeEnabled();
  await expect(page.locator("#capture-lens")).not.toBeChecked();
  await generate(page);
  await expect(page.locator("#run-error")).toBeHidden();
  await page.locator("[data-nav=lens]").click();
  await expect(page.locator("#lens-status")).toContainText(
    "generated without the logit lens",
  );
  // Opting in works here, because the reading reproduces this model's output.
  await page.locator("#lens-start").click();
  await page.locator("#capture-lens").check();
  await generate(page);
  await page.locator("[data-nav=lens]").click();
  await expect(page.locator("#lens-status")).toContainText("2 blocks");
  await expect(page.locator("#lens-grid .la-lens-cell").first()).toBeVisible();
});
