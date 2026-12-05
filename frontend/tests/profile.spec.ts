import { test, expect, type Page } from "@playwright/test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const fixture = (name: string) =>
  `${root}/frontend/.test-data/fixtures/fixture-${name}`;
async function open(page: Page, name: string) {
  await page.locator("#open-model").click();
  await page.locator("#model-path").fill(fixture(name));
  await page.locator("#import-path").click();
  await expect(page.locator("#model-modal")).toBeHidden();
}

test("loaded profiles show attributed dense/MoE facts and explicit unknowns", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await open(page, "gpt2");
  const profile = page.locator("#loaded-model-profile");
  const structure = profile.locator('[data-profile-field="structure"]');
  const reasoning = profile.locator('[data-profile-field="reasoning"]');
  await expect(structure.getByRole("heading")).toHaveText("Dense");
  await expect(structure.locator(".la-profile-basis")).toHaveText("Inferred");
  await expect(reasoning.getByRole("heading")).toHaveText("Unknown");
  await structure.locator("summary").click();
  await expect(
    structure.getByText("Dihedra family registry", { exact: true }),
  ).toBeVisible();
  await expect(
    structure.getByText("model_type", { exact: true }),
  ).toBeVisible();
  await open(page, "profile-moe");
  await expect(structure.getByRole("heading")).toHaveText("Mixture of experts");
  await expect(structure.locator(".la-profile-description")).toContainText(
    "Expert count: 4 · Selected per token: 2",
  );
  await expect(reasoning.getByRole("heading")).toHaveText(
    "Thinking control detected",
  );
  await expect(reasoning.locator(".la-profile-description")).toContainText(
    "runtime switch",
  );
  await reasoning.locator("summary").click();
  await expect(
    reasoning.getByText("chat_template.jinja", { exact: true }),
  ).toBeVisible();
  await expect(reasoning.locator("pre")).toContainText("enable_thinking");
  for (const width of [1360, 1024, 736, 375, 320]) {
    await page.setViewportSize({ width, height: 1100 });
    expect(
      await profile.evaluate((el) => el.scrollWidth <= el.clientWidth + 1),
    ).toBe(true);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
  }
  await page.setViewportSize({ width: 1360, height: 1100 });
  await profile.scrollIntoViewIfNeeded();
  await page.screenshot({
    path: "test-results/loaded-model-profile.png",
    fullPage: true,
  });
  await open(page, "profile-unknown");
  await expect(
    profile.getByRole("heading", { name: "Unknown", exact: true }),
  ).toHaveCount(3);
  await expect(reasoning.locator(".la-profile-description")).toContainText(
    "do not establish",
  );
  await expect(reasoning.locator("pre")).toContainText("delimiters alone");
  expect(errors).toEqual([]);
});

test("Hub preview profiles follow the selected checkpoint and expose evidence", async ({
  page,
}) => {
  await page.goto("/");
  const moe = await (
    await page.request.post("/api/models", {
      data: { path: fixture("profile-moe") },
    })
  ).json();
  const unknown = await (
    await page.request.post("/api/models", {
      data: { path: fixture("profile-unknown") },
    })
  ).json();
  const card = {
    repo_id: "example/profile-model",
    downloads: 100,
    likes: 2,
    gated: false,
    task: "text-generation",
    license: null,
    formats: ["gguf", "safetensors"],
  };
  const variant = {
    size: 100000,
    downloadable: true,
    problems: [],
    can_generate: null,
    notes: [],
    family: null,
    attention: null,
    check: "runtime",
  };
  await page.route("**/api/hub/search?**", (route) =>
    route.fulfill({ json: { items: [card], next_offset: null } }),
  );
  await page.route("**/api/hub/model?**", (route) =>
    route.fulfill({
      json: {
        ...card,
        revision: "a".repeat(40),
        url: "https://huggingface.co/example/profile-model",
        variants: [
          {
            ...variant,
            id: "safetensors",
            label: "Complete Safetensors checkpoint",
            format: "safetensors",
            profile: moe.profile,
          },
          {
            ...variant,
            id: "model.gguf",
            label: "model.gguf",
            format: "gguf",
            profile: {
              ...unknown.profile,
              notes: [
                "GGUF preview: embedded metadata is checked after download.",
              ],
            },
          },
        ],
      },
    }),
  );
  await page.locator("#browse-models").click();
  await page.getByRole("button", { name: /profile-model/ }).click();
  const profile = page.locator("#hub-model-profile");
  await expect(
    profile.locator('[data-profile-field="structure"] h3'),
  ).toHaveText("Mixture of experts");
  await profile.locator('[data-profile-field="structure"] summary').click();
  await expect(
    profile.getByText("num_experts_per_tok", { exact: true }),
  ).toBeVisible();
  await page.locator("#hub-variant").selectOption("model.gguf");
  await expect(
    profile.getByRole("heading", { name: "Unknown", exact: true }),
  ).toHaveCount(3);
  await expect(profile.getByText(/GGUF preview: embedded/)).toBeVisible();
  for (const width of [1360, 1024, 736, 375, 320]) {
    await page.setViewportSize({ width, height: 1100 });
    expect(
      await page
        .locator(".la-dialog--hub")
        .evaluate((el) => el.scrollWidth <= el.clientWidth + 1),
    ).toBe(true);
  }
  await page.setViewportSize({ width: 1360, height: 1100 });
  await page.locator("#hub-variant").selectOption("safetensors");
  await profile.scrollIntoViewIfNeeded();
  await page.screenshot({
    path: "test-results/hub-model-profile.png",
    fullPage: true,
  });
});
