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
    downloadable: true,
    problems: [],
    can_generate: null,
    notes: [],
    family: null,
    attention: null,
    check: "runtime",
  },
  {
    id: "model-Q8_0.gguf",
    label: "model-Q8_0.gguf",
    format: "gguf",
    size: 912345678,
    downloadable: true,
    problems: [],
    can_generate: null,
    notes: [],
    family: null,
    attention: null,
    check: "runtime",
  },
  {
    id: "model-00001-of-00003.gguf",
    label: "model · 3 parts",
    format: "gguf",
    size: 2000000000,
    downloadable: false,
    problems: ["The repository lists 2 of this checkpoint's 3 parts."],
    can_generate: null,
    notes: [],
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
  accessories: [
    { name: "mmproj-F16.gguf", size: 899283200, kind: "vision projector" },
  ],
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
  await expect(page.locator("#hub-generation")).toHaveText(
    "GGUF · llama.cpp checks it when it loads",
  );
  await expect(page.locator("#hub-accessories")).toContainText(
    "mmproj-F16.gguf (vision projector, 857.62 MiB)",
  );
  // Only a checkpoint whose files cannot be identified is off the table.
  await page.locator("#hub-variant").selectOption(variants[2].id);
  await expect(page.locator("#hub-download")).toBeDisabled();
  await expect(page.locator("#hub-generation")).toHaveText(
    "Files could not be identified",
  );
  await expect(page.locator("#hub-generation-note")).toHaveText(
    "The repository lists 2 of this checkpoint's 3 parts.",
  );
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

const GIB = 1024 ** 3;
const machine = {
  system: "macOS",
  arch: "arm64",
  processor: "Apple M9 Test",
  memory_bytes: 64 * GIB,
  accelerator: {
    kind: "metal",
    name: "Apple M9 Test",
    memory_bytes: 64 * GIB,
    shared: true,
  },
  disk_free_bytes: 400 * GIB,
};
const sized = (weights: number, tier: number | null, basis: string) => ({
  download_bytes: basis === "files" ? weights : null,
  memory_bytes: Math.floor(weights * 1.15) + GIB / 2,
  recommended_memory_bytes: tier === null ? null : tier * GIB,
  basis,
});
const fitted = (verdict: string, gib: number, precision = "stored") => ({
  verdict,
  memory_bytes: gib * GIB,
  device: "metal",
  precision,
});
const everyKind = [
  {
    ...card,
    repo_id: "example/Vision-Chat-57B",
    task: "image-text-to-text",
    library: "transformers",
    formats: ["safetensors"],
    parameters: 56_823_261_843,
    needs: sized(113.6e9, 192, "parameters"),
    fit: fitted("too_large", 122),
  },
  {
    ...card,
    repo_id: "example/Small-Chat-GGUF",
    parameters: 268_000_000,
    needs: sized(0.17e9, 8, "estimate"),
    fit: fitted("fits", 0.7),
  },
  {
    ...card,
    repo_id: "example/Medium-Chat",
    formats: ["safetensors"],
    parameters: 11_000_000_000,
    needs: { ...sized(44e9, 96, "parameters"), gpu_memory_bytes: 26 * GIB },
    fit: fitted("tight", 48, "float32"),
  },
  {
    ...card,
    repo_id: "example/Picture-Maker",
    task: "text-to-image",
    formats: [],
    parameters: null,
    needs: null,
    fit: null,
  },
];

test("shows every kind of model with what it needs and how it fits this machine", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const searches: URLSearchParams[] = [];
  await page.route("**/api/hub/search?**", (route) => {
    searches.push(new URL(route.request().url()).searchParams);
    return route.fulfill({
      json: { items: everyKind, next_offset: null, machine },
    });
  });
  await page.route("**/api/hub/model?**", (route) => {
    const repo = new URL(route.request().url()).searchParams.get("repo_id");
    const chosen = everyKind.find((item) => item.repo_id === repo)!;
    const size = 113_646_523_686;
    return route.fulfill({
      json: {
        ...chosen,
        machine,
        revision: sha,
        url: `https://huggingface.co/${repo}`,
        variants:
          chosen.task === "image-text-to-text"
            ? [
                {
                  id: "safetensors",
                  label: "Complete Safetensors checkpoint",
                  format: "safetensors",
                  size,
                  downloadable: true,
                  problems: [],
                  can_generate: false,
                  notes: [
                    "Transformers 4.57.6 has no text-generation loader for 'qwen4_moe'. Custom model code is not executed.",
                  ],
                  family: "qwen4_moe",
                  attention: false,
                  check: "config",
                  needs: { ...sized(size, 192, "files"), download_bytes: size },
                  fit: fitted("too_large", 122),
                },
              ]
            : chosen.fit?.verdict === "tight"
              ? [
                  {
                    id: "safetensors",
                    label: "Complete Safetensors checkpoint",
                    format: "safetensors",
                    size: 22e9,
                    downloadable: true,
                    problems: [],
                    can_generate: true,
                    notes: [],
                    family: "llama",
                    attention: true,
                    check: "config",
                    needs: {
                      ...sized(44e9, 96, "files"),
                      download_bytes: 22e9,
                      gpu_memory_bytes: 26 * GIB,
                    },
                    fit: fitted("tight", 48, "float32"),
                  },
                ]
              : [],
      },
    });
  });
  await page.route("**/api/hub/downloads", (route) =>
    route.fulfill({ json: [] }),
  );
  await page.goto("/");
  await page.locator("#browse-models").click();
  // Nothing is hidden by default: every format and every task.
  await expect(page.getByLabel("Hub model format")).toHaveValue("all");
  await expect(page.getByLabel("Hub task")).toHaveValue("all");
  await expect(page.locator("#hub-machine")).toHaveText(
    "This machine: Apple M9 Test · 64 GB memory · 400 GB free disk",
  );
  expect(searches.at(-1)!.get("task")).toBe("all");
  expect(searches.at(-1)!.get("format")).toBe("all");

  const vision = page.getByRole("button", { name: /Vision-Chat-57B/ });
  await expect(vision).toContainText("Too large");
  await expect(vision).toContainText("Image + text to text");
  await expect(vision).toContainText("57B params");
  await expect(
    page.getByRole("button", { name: /Small-Chat-GGUF/ }),
  ).toContainText("Fits");
  await expect(page.getByRole("button", { name: /Medium-Chat/ })).toContainText(
    "Tight fit",
  );
  const picture = page.getByRole("button", { name: /Picture-Maker/ });
  await expect(picture).toContainText("Text to image");
  await expect(picture.locator(".la-fit")).toHaveCount(0);

  // A model the installed runtime cannot generate with is still sized for this
  // machine, and nothing but the machine stands between it and a download.
  await vision.click();
  const needs = page.locator("#hub-needs");
  await expect(needs.locator("strong")).toHaveText("≈ 122 GB");
  await expect(needs).toContainText("memory to run");
  await expect(needs).toContainText(
    "Needs a server with 192 GB of memory or more.",
  );
  await expect(needs.locator(".la-fit")).toHaveText(
    "Too large for this machine",
  );
  await expect(needs).toContainText(
    "Running it here takes about 122 GB. This machine has 64 GB of memory.",
  );
  await expect(page.locator("#hub-generation")).toHaveText(
    "Opens for exploring its weights",
  );
  await expect(page.locator("#hub-generation-note")).toContainText(
    "You can download it and inspect every tensor. Generation is not available: Transformers 4.57.6 has no text-generation loader for 'qwen4_moe'.",
  );
  await expect(page.getByText("Attention capture:")).toHaveCount(0);
  await expect(page.locator("#hub-download")).toBeEnabled();

  await page.getByRole("button", { name: /Medium-Chat/ }).click();
  await expect(needs.locator(".la-fit")).toHaveText("Tight on this machine");
  await expect(needs.locator("strong")).toHaveText("≈ 48 GB");
  await expect(needs).toContainText("memory to run as 32-bit floats");
  await expect(needs).toContainText(
    "Suits machines with 96 GB of memory or more, or an NVIDIA GPU with about 26 GB.",
  );
  await expect(needs).toContainText(
    "Running it here takes about 48 GB. This machine has 64 GB of memory. Close other apps before running it.",
  );
  await expect(page.locator("#hub-download")).toBeEnabled();
  await expect(page.locator("#hub-generation")).toHaveText(
    "Generates with the installed runtime",
  );
  await expect(
    page.getByText("Attention capture: tested for this architecture"),
  ).toBeVisible();

  // A repository in a format Dihedra cannot read says so.
  await picture.click();
  await expect(
    page.getByText("This repository has no GGUF or Safetensors files"),
  ).toBeVisible();

  await page.getByLabel("Hub task").selectOption("image-text-to-text");
  await expect
    .poll(() => searches.at(-1)!.get("task"))
    .toBe("image-text-to-text");
  expect(errors).toEqual([]);
});
