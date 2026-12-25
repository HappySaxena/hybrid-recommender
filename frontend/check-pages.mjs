import { chromium, expect } from "@playwright/test";

const browser = await chromium.launch({ channel: "msedge" });
try {
  const page = await browser.newPage();
  const failures = [];
  page.on("pageerror", (error) => failures.push(error.message));
  page.on("response", (response) => {
    if (response.status() >= 400) failures.push(response.url());
  });
  const response = await page.goto(
    "https://happysaxena.github.io/hybrid-recommender/",
  );
  expect(response.status()).toBe(200);
  await expect(page.getByText(/Interactive demo/)).toBeVisible();
  const feed = page.locator("#feed");
  await expect(feed.getByText("Willow Face Mist")).toBeVisible();
  await feed.getByLabel("Like product").first().click();
  await expect(feed.getByText("Willow Face Mist")).toHaveCount(0);
  await expect(feed.getByText("Dusk Night Cream")).toBeVisible();
  await page.reload();
  await expect(feed.getByText("Dusk Night Cream")).toBeVisible();
  await expect(feed.getByText("Willow Face Mist")).toHaveCount(0);
  await page
    .getByRole("link", { name: "Skincare", exact: true })
    .first()
    .click();
  await expect(page.getByText("Willow Face Mist")).toBeVisible();
  await page
    .getByRole("link", { name: "Insights", exact: true })
    .first()
    .click();
  await expect(page.getByText("How your edit works")).toBeVisible();
  expect(failures).toEqual([]);
  console.log("Live demo passed");
} finally {
  await browser.close();
}
