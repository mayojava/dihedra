import { test, expect, type Page } from "@playwright/test";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const fixture = (name: string) =>
  `${root}/frontend/.test-data/fixtures/fixture-${name}`;
const gguf =
  process.env.DIHEDRA_E2E_GGUF ||
  `${root}/.dihedra/models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf`;
const hf =
  process.env.DIHEDRA_E2E_HF || `${root}/.dihedra/models/Qwen2.5-0.5B-Instruct`;
async function openPath(page: Page, path: string) {
  await page.locator("#open-model").click();
  await page.locator("#model-path").fill(path);
  await page.locator("#import-path").click();
  await expect(page.locator("#model-modal")).toBeHidden();
  await expect(page.locator("#tensor-name")).not.toBeEmpty();
}
test("preserves local imports, uploads, exact values, queries, comparisons and layout", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await test.step("path import and exact scalar/numeric tile", async () => {
    await openPath(page, fixture("a"));
    await expect(page.locator("#tensor-name")).toHaveText("mlp.up_proj.weight");
    await page.locator("#row").fill("1");
    await page.locator("#row").press("Tab");
    await page.locator("#col").fill("2");
    await page.locator("#col").press("Tab");
    await expect(page.locator("#weight")).toHaveText("+6.00000");
    await expect(page.locator("#full-value")).toContainText("6.0");
    await page.locator("[data-display=values]").click();
    await expect(page.locator("#weight")).toHaveText("+6.00000");
    await page.locator("#scale-mode").selectOption("max");
    await page.locator("#scale-mode").selectOption("p99");
    await page.locator("[data-display=map]").click();
    await page
      .locator("#tensor-picker")
      .selectOption({ label: "mlp.up_proj.weight" });
  });
  await test.step("query pagination, scan and coordinate jump", async () => {
    await page.locator("[data-nav=query]").click();
    await page.locator("#search").fill("up_proj");
    await expect(page.locator("#results tr")).toHaveCount(1);
    await page.locator("#analyze").click();
    await expect(page.locator("#analysis-status")).toContainText(
      "12 finite / 12",
    );
    await page.locator("#analysis-results button").first().click();
    await expect(page.locator("#row")).toHaveValue("2");
    await expect(page.locator("#col")).toHaveValue("3");
    await expect(page.locator("#weight")).toHaveText("+11.0000");
  });
  await test.step("folder upload and real comparison differences", async () => {
    await page.locator("#open-model").click();
    await page.locator("#folder-input").setInputFiles(fixture("b"));
    await expect(page.locator("#model-modal")).toBeHidden();
    const b = await page.locator("#model-picker").inputValue();
    await openPath(page, fixture("a"));
    await page.locator("[data-nav=compare]").click();
    await page.locator("#compare-model").selectOption(b);
    await expect(page.locator("#max-delta")).toHaveText("2.00000");
    await expect(page.locator("#mad")).toHaveText("0.166667");
    await page.locator("#compare-inspect").click();
    await expect(page.locator("#compare-cell")).toContainText("Δ +2.00000");
  });
  await test.step("higher rank slices and nonfinite file values", async () => {
    await page.locator("[data-nav=query]").click();
    await page.locator("#search").fill("cube.weight");
    await expect(page.locator("#results button").first()).toHaveText(
      "cube.weight",
    );
    await page.locator("#results button").first().click();
    await page.locator("#prefix input").fill("1");
    await page.locator("#prefix input").press("Tab");
    await expect(page.locator("#weight")).toHaveText("+12.0000");
    await page.locator("[data-nav=query]").click();
    await page.locator("#search").fill("nonfinite.weight");
    await expect(page.locator("#results button").first()).toHaveText(
      "nonfinite.weight",
    );
    await page.locator("#results button").first().click();
    await expect(page.locator("#weight")).toHaveText("nonfinite");
    await expect(page.locator("#count")).toHaveText("1 / 4");
  });
  await test.step("file upload, import errors, focus trap and dismissal", async () => {
    await page.locator("#open-model").click();
    await page.locator("#model-path").fill("/no/such/model.gguf");
    await page.locator("#import-path").click();
    await expect(page.locator("#import-error")).toContainText(
      "Path does not exist",
    );
    await page
      .locator("#file-input")
      .setInputFiles(`${fixture("a")}/model.safetensors`);
    await expect(page.locator("#model-modal")).toBeHidden();
    await page.locator("#open-model").click();
    await expect(page.locator("#model-path")).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(page.locator("#model-modal")).toBeHidden();
    await expect(page.locator("#open-model")).toBeFocused();
  });
  expect(errors).toEqual([]);
});

test("preserves real GGUF Metal inference, attention, history, downloads and responsive UI", async ({
  page,
}) => {
  test.skip(
    !existsSync(gguf),
    "Set DIHEDRA_E2E_GGUF to a local trained Qwen GGUF.",
  );
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await openPath(page, gguf);
  const mid = await page.locator("#model-picker").inputValue();
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#capture")).toBeDisabled();
  await expect(page.locator("#runtime-title")).toContainText("Metal");
  await page.locator("#device").selectOption("cpu");
  await expect(page.locator("#runtime-detail")).toContainText("CPU selected");
  await page.locator("#device").selectOption("metal");
  await page
    .locator("#prompt")
    .fill("What is the capital of France? Answer in one sentence.");
  await page.locator("#temperature").fill("0");
  await page.locator("#max-tokens").fill("16");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete", {
    timeout: 90_000,
  });
  await expect(page.locator("#response")).toContainText("Paris");
  await expect(page.locator("#engine-status")).toContainText("Metal");
  const rid = (await page.locator("#export").getAttribute("href"))!.split(
    "/",
  )[3];
  const run = await (await page.request.get(`/api/runs/${rid}`)).json();
  expect(run.manifest.device).toBe("metal");
  expect(await page.locator("#tokens button").count()).toBeGreaterThan(1);
  await page.locator("#inspect-attention").click();
  await expect(page.locator("#attention-phase")).toContainText("decode");
  await expect(page.locator("#attention-shape")).toContainText("1 queries");
  await page.locator("#attention-query").selectOption("29");
  await page.locator("#attention-layer").selectOption("3");
  await page.locator("#attention-head").selectOption("7");
  await expect(page.locator("#attention-shape")).toContainText(
    "block 3, head 7",
  );
  await expect(page.locator("#attention-selected-token")).toContainText(
    "France",
  );
  await expect(page.locator("#attention-phase")).toContainText("Metal / MTL0");
  expect(
    Math.abs(
      Number(await page.locator("#attention-row-sum").textContent()) - 1,
    ),
  ).toBeLessThan(1e-5);
  await expect(page.locator("#attention-table tr")).toHaveCount(41);
  await page.locator("#attention-top button").first().click();
  await expect(page.locator("#attention-cell")).toContainText("Query #29");
  await page.locator("#attention-contrast").selectOption("linear");
  await page.locator("#attention-contrast").selectOption("sqrt");
  const download = await page.request.get(
    `/api/runs/${rid}/attention/download`,
  );
  expect(download.status()).toBe(200);
  expect(download.headers()["content-type"]).toBe("application/zip");
  await page.goto(`/?run=${rid}&view=attention`);
  await expect(page.locator("#attention-shape")).toContainText("41 queries");
  await page.locator("[data-nav=query]").click();
  await page.locator("#search").fill("ffn_up");
  await expect(page.locator("#query-meta")).toContainText(
    "24 matching tensors",
  );
  await page.locator("#next").click();
  await expect(page.locator("#page-info")).toContainText("Page 2 of 3");
  await page.locator("#prev").click();
  await page.locator("#layer-filter").fill("3");
  await expect(page.locator("#query-meta")).toContainText("1 matching tensors");
  await page.locator("#clear-filters").click();
  await expect(page.locator("#query-meta")).toContainText(
    "291 matching tensors",
  );
  await page.locator("#largest").click();
  await expect(page.locator("#order")).toHaveValue("size");
  for (const width of [1360, 1024, 736, 375, 320]) {
    await page.setViewportSize({ width, height: 1100 });
    for (const view of [
      "explore",
      "playground",
      "attention",
      "compare",
      "query",
    ]) {
      await page.locator(`[data-nav=${view}]`).click();
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        )
        .toBe(true);
      expect(
        await page
          .locator("button,input,select,textarea")
          .evaluateAll((elements) =>
            elements
              .filter(
                (el) =>
                  (el as HTMLElement).offsetParent &&
                  el.getBoundingClientRect().right > innerWidth + 1,
              )
              .map((el) => el.id),
          ),
      ).toEqual([]);
    }
  }
  await page.setViewportSize({ width: 1024, height: 1100 });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.locator("[data-nav=attention]").click();
  await expect(page.locator("#attention-selected-token")).not.toBeEmpty();
  await page.locator("[data-mode=false]").click();
  await expect(page.locator(".la-learn").first()).toBeHidden();
  await page.locator("[data-mode=true]").click();
  // Exercise job polling without downloading a second copy of the trained weights.
  let polls = 0;
  await page.route("**/api/downloads/qwen", (route) =>
    route.fulfill({
      json:
        route.request().method() === "POST" || polls++ === 0
          ? { status: "downloading", started_at: Date.now() / 1000 }
          : { status: "completed", model_id: mid },
    }),
  );
  await page.locator("#open-model").click();
  await page.locator("#download-qwen-gguf").click();
  await expect(page.locator("#model-modal")).toBeHidden({ timeout: 15_000 });
  await page.unroute("**/api/downloads/qwen");
  await page.locator("[data-nav=playground]").click();
  await page.locator("#capture-attention").uncheck();
  await page.locator("#max-tokens").fill("256");
  await page
    .locator("#prompt")
    .fill("Count from 1 to 200, writing every number.");
  const queued = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/runs") &&
      response.request().method() === "POST",
  );
  await page.locator("#run").click();
  await queued;
  await expect(page.locator("#stop")).toBeEnabled();
  await page.locator("#stop").click();
  await expect(page.locator("#run-status")).toContainText(
    /cancelled|Complete/,
    { timeout: 30_000 },
  );
  await page.locator("#run-history").selectOption(rid);
  await expect(page.locator("#response")).toContainText("Paris");
  expect(errors).toEqual([]);
});

test("preserves Safetensors CPU inference, activation capture and eager attention", async ({
  page,
}) => {
  test.skip(
    !existsSync(`${hf}/model.safetensors`),
    "Set DIHEDRA_E2E_HF to a local trained Qwen folder.",
  );
  await page.goto("/");
  await openPath(page, hf);
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#capture")).toBeEnabled();
  await page.locator("#capture").check();
  await page.locator("#device").selectOption("cpu");
  await page.locator("#temperature").fill("0");
  await page.locator("#max-tokens").fill("16");
  await page
    .locator("#prompt")
    .fill("What is the capital of France? Answer in one sentence.");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete", {
    timeout: 90_000,
  });
  await expect(page.locator("#response")).toContainText("Paris");
  await expect(page.locator("#rms")).not.toHaveText("Not captured");
  await expect(page.locator("#rms")).not.toHaveText("—");
  await page.locator("#trace-layers button").nth(5).click();
  await expect(page.locator("#rms")).toHaveText("Not captured");
  await page.locator("[data-nav=explore]").click();
  await expect(
    page.locator("#blocks button[aria-pressed=true]"),
  ).toHaveAttribute("aria-label", "Block 3");
  await page.locator("[data-nav=playground]").click();
  await page.locator("#back-to-weights").click();
  await expect(
    page.locator("#blocks button[aria-pressed=true]"),
  ).toHaveAttribute("aria-label", "Block 5");
  await page.locator("[data-nav=playground]").click();
  await page.locator("#inspect-attention").click();
  await expect(page.locator("#attention-source")).toContainText(
    "Transformers eager",
  );
  await page.locator("#attention-query").selectOption("29");
  await page.locator("#attention-head").selectOption("7");
  await expect(page.locator("#attention-selected-token")).toContainText(
    "France",
  );
  expect(
    Math.abs(
      Number(await page.locator("#attention-row-sum").textContent()) - 1,
    ),
  ).toBeLessThan(1e-5);
});

test("runs non-Qwen models and keeps generation independent of capture", async ({
  page,
}) => {
  await page.goto("/");
  await openPath(page, fixture("gpt2"));
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#chat")).toBeDisabled();
  await expect(page.locator("#chat")).not.toBeChecked();
  await expect(page.locator("#capture-attention")).toBeEnabled();
  await page.locator("#device").selectOption("cpu");
  await page.locator("#prompt").fill("Hello world");
  await page.locator("#max-tokens").fill("3");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete");
  await page.locator("[data-nav=attention]").click();
  await expect(page.locator("#attention-shape")).toContainText("queries");
  // An architecture outside the tested list: capture is offered, off by default.
  await openPath(page, fixture("gpt-neo"));
  await page.locator("[data-nav=playground]").click();
  await expect(page.locator("#capture-untested")).toContainText(
    "Capture is untested for gpt_neo.",
  );
  for (const id of ["#capture-attention", "#capture", "#capture-lens"]) {
    await expect(page.locator(id)).toBeEnabled();
    await expect(page.locator(id)).not.toBeChecked();
  }
  await expect(page.locator("#run")).toBeEnabled();
  await page.locator("#prompt").fill("Hello world");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete");
  await expect(page.locator("#run-error")).toBeHidden();
  await page.locator("#capture-attention").check();
  await page.locator("#run").click();
  await page.locator("[data-nav=attention]").click();
  await expect(page.locator("#attention-shape")).toContainText("queries");
});

test("configures context and generates more than 256 output tokens", async ({
  page,
}) => {
  await page.goto("/");
  await openPath(page, fixture("roomy"));
  await page.locator("[data-nav=playground]").click();
  await page.locator("#capture-attention").uncheck();
  await page.locator("#device").selectOption("cpu");
  await page.locator("#temperature").fill("0");
  await page.locator("#context-length").fill("8192");
  await page.locator("#max-tokens").fill("300");
  await page.locator("#prompt").fill("Hello");
  await expect(page.locator("#context-budget")).toContainText("8,192");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete");
  const rid = (await page.locator("#export").getAttribute("href"))!.split(
    "/",
  )[3];
  const run = await (await page.request.get(`/api/runs/${rid}`)).json();
  expect(run.metrics.output_tokens).toBe(300);
  expect(run.manifest.context_length).toBe(8192);
  expect(run.settings.context_length).toBe(8192);
  await page.locator("#context-length").fill("512");
  await page.locator("#max-tokens").fill("2");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete");
  await page.locator("#run-history").selectOption(rid);
  await expect(page.locator("#context-length")).toHaveValue("8192");
  await expect(page.locator("#max-tokens")).toHaveValue("300");
  await page.locator("#capture-attention").check();
  await expect(page.locator("#context-budget")).toContainText("128");
  await expect(page.locator("#context-budget")).toContainText(
    "Turn off attention capture",
  );
});

test("configures longer real Metal attention capture and restores its budgets", async ({
  page,
}) => {
  test.skip(!existsSync(gguf), "Set DIHEDRA_E2E_GGUF to a local trained GGUF.");
  await page.goto("/");
  await openPath(page, gguf);
  await page.locator("[data-nav=playground]").click();
  await page.locator("#device").selectOption("metal");
  await page.locator("#temperature").fill("0");
  await page.locator("#capture-attention").check();
  await page.locator("#attention-max-tokens").fill("512");
  await page.locator("#attention-memory-mib").fill("128");
  await page.locator("#max-tokens").fill("2");
  await page.locator("#prompt").fill("Hello ".repeat(130));
  await expect(page.locator("#context-budget")).toContainText("512");
  await page.locator("#run").click();
  await expect(page.locator("#run-status")).toContainText("Complete", {
    timeout: 90000,
  });
  const rid = (await page.locator("#export").getAttribute("href"))!.split(
    "/",
  )[3];
  const run = await (await page.request.get(`/api/runs/${rid}`)).json();
  expect(run.metrics.prompt_tokens).toBeGreaterThan(128);
  expect(run.manifest.device).toBe("metal");
  expect(run.manifest.attention_context_length).toBe(512);
  expect(run.manifest.attention_max_bytes).toBe(128 * 1024 ** 2);
  await page.locator("#inspect-attention").click();
  await expect(page.locator("#attention-phase")).toContainText("Metal / MTL0");
  expect(
    Math.abs(
      Number(await page.locator("#attention-row-sum").textContent()) - 1,
    ),
  ).toBeLessThan(1e-5);
  await page.locator("[data-nav=playground]").click();
  await page.locator("#attention-memory-mib").fill("1");
  await page.locator("#run").click();
  await expect(page.locator("#run-error")).toContainText("budget", {
    timeout: 30000,
  });
  await page.locator("#run-history").selectOption(rid);
  await expect(page.locator("#attention-max-tokens")).toHaveValue("512");
  await expect(page.locator("#attention-memory-mib")).toHaveValue("128");
  await expect(page.locator("#capture-attention")).toBeChecked();
});
