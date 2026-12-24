import { test, expect } from "@playwright/test";
test("live discovery and personalization", async ({ page }, testInfo) => {
  const errors: string[] = [];
  let views = 0;
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (
      r.url().endsWith("/feedback") &&
      r.method() === "POST" &&
      r.postDataJSON()?.action === "view"
    )
      views++;
  });
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true }).first();
  async function capture(name: string) {
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(650);
    if (name === "catalogue" || name === "home") {
      await page
        .waitForFunction(
          () => [...document.images].slice(0, 4).every((i) => i.complete),
          null,
          { timeout: 8000 },
        )
        .catch(() => {});
      await page.waitForTimeout(350);
    }
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      name,
    ).toBeTruthy();
    await page.screenshot({
      path: "test-results/" + testInfo.project.name + "-" + name + ".jpg",
      quality: 80,
    });
  }
  await page.goto("/");
  const feed = page.locator("#feed .card");
  await expect(feed).toHaveCount(10, { timeout: 20000 });
  const first = await feed.first().locator(".title").innerText();
  const token = await page.evaluate(() => localStorage.getItem("aura.token"));
  expect(token?.length).toBe(43);
  await capture("home");
  await button("Personalise my feed").click();
  await page.locator(".picks button").first().click();
  await capture("prefs");
  await button("Show my picks").click();
  await expect(feed.first().locator(".title")).not.toHaveText(first);
  await expect(feed.first().locator("small")).not.toContainText(
    "Popular among",
  );
  await page.reload();
  await expect(feed.first().locator("small")).not.toContainText(
    "Popular among",
  );
  expect(
    await page.evaluate(() => localStorage.getItem("aura.token") === null),
  ).toBeFalsy();
  expect(
    await page.evaluate((t) => localStorage.getItem("aura.token") === t, token),
  ).toBeTruthy();
  await page.getByRole("link", { name: "Favourites" }).click();
  await expect(page.locator(".card")).toHaveCount(1);
  await capture("saved");
  await page.locator(".photo").first().hover();
  await button("Quick view").click();
  await expect(page.locator("dialog")).toBeVisible();
  await capture("quick");
  await page.getByText("View product").click();
  await expect(page.locator(".detail h1")).toBeVisible();
  await capture("detail");
  await page.reload();
  await button("Rate 5 stars").click();
  await expect(button("Rate 5 stars")).toHaveAttribute("aria-pressed", "true");
  expect(views).toBe(1);
  await page.getByRole("searchbox").fill("soap");
  await page.getByRole("searchbox").press("Enter");
  await expect(page.locator(".grid .card")).toHaveCount(12);
  await capture("catalogue");
  await button("Next page").click();
  await expect(page).toHaveURL(/page=2/);
  await button("Bath & Body").click();
  await expect(page.locator(".grid .card")).toHaveCount(12);
  await button("Dislike product").click();
  await expect(button("Dislike product")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.locator("nav").getByText("Insights").click();
  await expect(page.locator(".stats strong")).toHaveCount(4);
  await capture("insights");
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await capture("latency");
  await button("Cold start").click();
  await expect(page.getByText(/20,818 users/)).toBeVisible();
  await page.locator("nav").getByText("Discover").click();
  await button("Preferences").click();
  await button("Reset preferences").click();
  await button("Confirm reset").click();
  await expect(feed.first().locator(".title")).toHaveText(first);
  expect(errors).toEqual([]);
});

test("empty search, missing image and network recovery", async ({ page }) => {
  await page.route("https://m.media-amazon.com/**", (route) => route.abort());
  await page.goto("/catalogue?q=soap");
  await expect(page.locator(".card .fallback").first()).toBeVisible();
  await page.goto("/catalogue?q=zzzzzzzznotarealproduct");
  await expect(page.getByText(/No products here/)).toBeVisible();
  await page.route("**/products?*", (route) => route.abort());
  await page.goto("/catalogue");
  await expect(page.getByRole("alert")).toBeVisible();
  await page.unroute("**/products?*");
  await page.getByText("Try again").click();
  await expect(page.locator(".grid .card")).toHaveCount(12);
});
test("expired server session recovers automatically", async ({page})=>{
 await page.goto("/")
 await expect(page.locator("#feed .card")).toHaveCount(10)
 await page.evaluate(()=>{
   localStorage.setItem("aura.token","x".repeat(43))
   localStorage.setItem("aura.history",JSON.stringify({old:{title:"Expired",product_id:"old",action:"like"}}))
 })
 await page.reload()
 await expect(page.locator("#feed .card")).toHaveCount(10)
 expect(await page.evaluate(()=>localStorage.getItem("aura.history"))).toBeNull()
 expect(await page.evaluate(()=>localStorage.getItem("aura.token")!=="x".repeat(43))).toBeTruthy()
 await page.goto("/insights")
 await expect(page.locator(".stats strong")).toHaveCount(4)
})
