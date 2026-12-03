import { test, expect } from "@playwright/test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const sha = "a".repeat(40);
const card = {
  repo_id: "example/Local-Test-Model-GGUF",
  downloads: 12345,
  likes: 42,
  gated: false,
  task: "text-generation",
  license: "apache-2.0",
  formats: ["gguf"],
};
const variants = [
  {
    id: "model-Q4_K_M.gguf",
    label: "model-Q4_K_M.gguf",
    format: "gguf",
    size: 491400032,
    compatible: true,
    reasons: [],
    family: null,
    attention: null,
    check: "runtime",
  },
  {
    id: "model-Q8_0.gguf",
    label: "model-Q8_0.gguf",
    format: "gguf",
    size: 912345678,
    compatible: true,
    reasons: [],
    family: null,
    attention: null,
    check: "runtime",
  },
  {
    id: "model-00001-of-00002.gguf",
    label: "model-00001-of-00002.gguf",
    format: "gguf",
    size: 2000000000,
    compatible: false,
    reasons: ["Split GGUF checkpoints are not supported."],
    family: null,
    attention: null,
    check: "runtime",
  },
];
const detail = {
  ...card,
  revision: sha,
  url: "https://huggingface.co/example/Local-Test-Model-GGUF",
  variants,
};
const job = {
  id: "browser-test-job",
  repo_id: card.repo_id,
  revision: sha,
  variant_id: variants[0].id,
  format: "gguf",
  status: "queued",
  error: null,
  model_id: null as string | null,
  downloaded_bytes: 0,
  total_bytes: variants[0].size,
  files_done: 0,
  files_total: 1,
  current_file: variants[0].id,
};

test("searches Hub, selects quantization, downloads and opens real local tensors", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  let started = false,
    polls = 0;
  let modelId = "";
  await page.route("**/api/hub/search?**", (route) =>
    route.fulfill({ json: { items: [card], next_offset: null } }),
  );
  await page.route("**/api/hub/model?**", (route) =>
    route.fulfill({ json: detail }),
  );
  await page.route("**/api/hub/downloads", async (route) => {
    if (route.request().method() === "POST") {
      expect(route.request().postDataJSON()).toEqual({
        repo_id: card.repo_id,
        revision: sha,
        variant_id: variants[0].id,
      });
      started = true;
      await route.fulfill({ json: { ...job, model_id: modelId } });
    } else {
      if (started) polls++;
      await route.fulfill({
        json: started
          ? [
              {
                ...job,
                status: polls > 1 ? "completed" : "downloading",
                downloaded_bytes: polls > 1 ? job.total_bytes : 12345678,
                files_done: polls > 1 ? 1 : 0,
                model_id: modelId,
              },
            ]
          : [],
      });
    }
  });
  await page.goto("/");
  const response = await page.request.post("/api/models", {
    data: { path: `${root}/frontend/.test-data/fixtures/fixture-gpt2` },
  });
  modelId = (await response.json()).id;
  await page.locator("#browse-models").click();
  await expect(page.locator("#hub-search")).toBeFocused();
  await page.locator("#hub-search").fill("test model");
  await page.locator("#hub-search").press("Enter");
  await page.getByRole("button", { name: /Local-Test-Model-GGUF/ }).click();
  await expect(page.locator("#hub-variant")).toHaveValue(variants[0].id);
  await expect(page.getByText("468.64 MiB")).toBeVisible();
  await expect(
    page.getByText("Attention capture: checked after download"),
  ).toBeVisible();
  await page.locator("#hub-variant").selectOption(variants[2].id);
  await expect(page.locator("#hub-download")).toBeDisabled();
  await expect(
    page.getByText("Split GGUF checkpoints are not supported.", {
      exact: false,
    }),
  ).toBeVisible();
  await page.locator("#hub-variant").selectOption(variants[0].id);
  await page.locator("#hub-download").click();
  await expect(
    page.getByRole("progressbar", { name: /Download progress/ }),
  ).toBeInViewport();
  await expect(page.locator("#model-modal")).toBeHidden();
  await expect(page.locator("#model-picker")).toHaveValue(modelId);
  await expect(page.locator("#tensor-name")).not.toBeEmpty();
  expect(errors).toEqual([]);
});

test("handles Hub errors, gates, resume/cancel, keyboard and narrow layouts", async ({
  page,
}) => {
  let offline = true,
    state = "interrupted";
  await page.route("**/api/hub/search?**", (route) =>
    offline
      ? route.fulfill({
          status: 400,
          json: {
            detail:
              "Could not reach Hugging Face. Check your connection and retry.",
          },
        })
      : route.fulfill({ json: { items: [card], next_offset: null } }),
  );
  await page.route("**/api/hub/model?**", (route) =>
    route.fulfill({ json: { ...detail, gated: true } }),
  );
  await page.route("**/api/hub/downloads", (route) =>
    route.fulfill({ json: [{ ...job, status: state }] }),
  );
  await page.route("**/api/hub/downloads/*/retry", (route) => {
    state = "downloading";
    return route.fulfill({ json: { ...job, status: state } });
  });
  await page.route("**/api/hub/downloads/*/cancel", (route) => {
    state = "cancelled";
    return route.fulfill({ json: { ...job, status: state } });
  });
  await page.goto("/");
  await page.locator("#browse-models").click();
  await expect(page.locator("#hub-search-error")).toContainText(
    "Could not reach",
  );
  offline = false;
  await page.locator("#hub-search").fill("example/Local-Test-Model-GGUF");
  await page.locator("#hub-search").press("Enter");
  await page.getByRole("button", { name: /Local-Test-Model-GGUF/ }).click();
  await expect(
    page.getByText("This model is gated.", { exact: false }),
  ).toBeVisible();
  await expect(page.getByRole("link", { name: "Model card" })).toHaveAttribute(
    "rel",
    "noreferrer",
  );
  await page.getByRole("button", { name: "Resume download" }).click();
  await expect(
    page.getByRole("button", { name: "Cancel download" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Cancel download" }).click();
  await expect(
    page.getByText("Download cancelled", { exact: true }),
  ).toBeVisible();
  for (const width of [1360, 1024, 736, 375, 320]) {
    await page.setViewportSize({ width, height: 1100 });
    await expect(page.locator("#hub-download")).toBeVisible();
    const overflow = await page
      .locator(".la-dialog--hub")
      .evaluate((el) => el.scrollWidth > el.clientWidth + 1);
    expect(overflow, `Hub dialog overflows at ${width}px`).toBe(false);
  }
  await page.setViewportSize({ width: 1360, height: 1100 });
  await page.locator(".la-dialog--hub").evaluate((el) => {
    el.scrollTop = 0;
  });
  await page.screenshot({
    path: "test-results/hub-browser.png",
    fullPage: true,
  });
  await page.locator("#hub-model-tab").click();
  await page.keyboard.press("Escape");
  await expect(page.locator("#model-modal")).toBeHidden();
  await expect(page.locator("#browse-models")).toBeFocused();
  await page.locator("#open-model").click();
  await expect(page.locator("#model-path")).toBeFocused();
});
