import { expect, test } from "@playwright/test";

// The visitor path a reviewer takes: try the demo, ask a suggested question, check the
// cited answer, and open the cited passage in the PDF viewer. Runs on desktop and phone.

test.beforeEach(async ({ page }) => {
  // Collect CSP violations so a policy change that breaks the UI fails the test.
  await page.addInitScript(() => {
    (window as unknown as { cspViolations: string[] }).cspViolations = [];
    document.addEventListener("securitypolicyviolation", (e) =>
      (window as unknown as { cspViolations: string[] }).cspViolations.push(
        `${e.violatedDirective} ${e.blockedURI}`,
      ),
    );
  });
});

test.afterEach(async ({ page }) => {
  const violations = await page.evaluate(
    () => (window as unknown as { cspViolations: string[] }).cspViolations,
  );
  expect(violations, "Content-Security-Policy violations").toEqual([]);
});

test("demo: suggested question, cited answer, highlighted PDF passage", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Try the demo" }).click();

  // header: who you are and which build/model is answering
  await expect(page.getByText("Demo guest")).toBeVisible();
  await expect(page.locator(".build-tag")).toHaveText(/^v\d+\.\d+\.\d+ · \S+/);

  await page.getByRole("button", { name: "What does the Personal Gateway do?" }).click();
  const answer = page.locator(".msg-assistant").last();
  await expect(answer).toContainText("connects data on your local computer");
  const cite = answer.locator("button.cite").first();
  await expect(cite).toBeVisible();

  await cite.click();
  const sources = page.getByRole("complementary", { name: "Sources" });
  await expect(sources).toContainText("gateway-guide.pdf");

  await sources.getByText("View in PDF").first().click();
  const viewer = page.getByRole("dialog");
  await expect(viewer.locator(".viewer-hl").first()).toBeVisible(); // passage highlighted
  await expect(viewer).toContainText("Page 2 of 2"); // on the page that has the text
  await page.keyboard.press("Escape");
  await expect(viewer).toBeHidden();
});

test("demo is read-only", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Try the demo" }).click();
  await page.getByRole("button", { name: "Demo documents" }).click();
  await expect(page.getByText("This is the shared demo library, so it's read-only")).toBeVisible();
  await expect(page.locator(".doc-list").getByText("gateway-guide.pdf")).toBeVisible();
  await expect(page.getByRole("button", { name: /Remove/ })).toHaveCount(0);
});

test("header fits: no button is cut off and the page doesn't scroll sideways", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Try the demo" }).click();
  await expect(page.locator(".build-tag")).toBeVisible();
  const problems = await page.evaluate(() => {
    const out: string[] = [];
    for (const el of document.querySelectorAll<HTMLElement>(".topbar .btn, .topbar .user-chip, .build-tag")) {
      const r = el.getBoundingClientRect();
      if (r.right > window.innerWidth + 0.5 || r.left < 0) out.push(`off-screen: ${el.textContent}`);
    }
    if (document.documentElement.scrollWidth > window.innerWidth) out.push("horizontal scroll");
    return out;
  });
  expect(problems).toEqual([]);
});
