import { expect, test } from "@playwright/test";

test("Aurora keeps setup in drawers and requests audio without camera for a call", async ({ page }) => {
  await page.route("**/api/personas", route => route.fulfill({ json: { personas: [{ id: "alex", name: "Alex Morgan", language: "en" }] } }));
  await page.route("**/api/personas/alex/portrait", route => route.fulfill({ contentType: "image/png", body: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4//8/AwAI/AL+XfGnGAAAAABJRU5ErkJggg==", "base64") }));
  await page.route("**/api/personas/script?language=en", route => route.fulfill({ json: { language: "en", text: "A short sample script.", rules: { portrait: "Face the camera.", idle_seconds: 8, voice_min_seconds: 15, voice_target_seconds: 25, voice_max_seconds: 45 }, consent: { version: "1", text: "I have permission." }, stock_voices: [] } }));
  await page.addInitScript(() => {
    (window as Window & { mediaRequests?: MediaStreamConstraints[] }).mediaRequests = [];
    navigator.mediaDevices.getUserMedia = async constraints => {
      if (constraints) (window as Window & { mediaRequests?: MediaStreamConstraints[] }).mediaRequests?.push(constraints);
      throw new DOMException("Microphone denied", "NotAllowedError");
    };
  });

  await page.goto("/assistant");
  await expect(page.getByText("Alex Morgan", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Transcript" })).toHaveCount(0);
  await page.getByRole("button", { name: "Show transcript" }).click();
  await expect(page.getByRole("heading", { name: "Transcript" })).toBeVisible();
  await page.getByRole("button", { name: "Open settings" }).click();
  await expect(page.getByRole("dialog", { name: "Assistant settings" })).toBeVisible();
  await expect(page.getByLabel("Conversation language")).toHaveValue("en");
  await page.getByRole("button", { name: "Close settings" }).click();
  await page.getByRole("button", { name: "Create a new face" }).click();
  await expect(page.getByRole("dialog", { name: "New face wizard" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog", { name: "New face wizard" })).toHaveCount(0);

  await page.getByRole("button", { name: "Start conversation" }).click();
  await expect(page.locator(".aurora-error")).toContainText("Microphone denied");
  await expect(page.getByRole("button", { name: "Start conversation" })).toBeEnabled();
  const requests = await page.evaluate(() => (window as Window & { mediaRequests?: MediaStreamConstraints[] }).mediaRequests || []);
  expect(requests).toHaveLength(1);
  expect(requests[0].audio).toBeTruthy();
  expect(requests[0].video).toBe(false);
});

test("ending during microphone permission stops the late microphone", async ({ page }) => {
  await page.route("**/api/personas", route => route.fulfill({ json: { personas: [{ id: "alex", name: "Alex", language: "en" }] } }));
  let sessions = 0;
  await page.route("**/ingest/assistant/sessions", route => { sessions++; return route.fulfill({ json: { session_id: "unexpected" } }); });
  await page.addInitScript(() => {
    const w = window as any;
    w.stopped = false;
    navigator.mediaDevices.getUserMedia = () => new Promise(resolve => {
      w.releaseMic = () => resolve({ getTracks: () => [{ stop: () => { w.stopped = true; } }] } as unknown as MediaStream);
    });
  });
  await page.goto("/assistant");
  await page.getByRole("button", { name: "Start conversation" }).click();
  await page.getByRole("button", { name: "End conversation" }).click();
  await page.evaluate(() => (window as any).releaseMic());
  await expect.poll(() => page.evaluate(() => (window as any).stopped)).toBe(true);
  await expect(page.getByRole("button", { name: "Start conversation" })).toBeEnabled();
  expect(sessions).toBe(0);
});

test("ending during session creation deletes the late server session", async ({ page }) => {
  await page.route("**/api/personas", route => route.fulfill({ json: { personas: [{ id: "alex", name: "Alex", language: "en" }] } }));
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => ({ getTracks: () => [{ stop() {} }] } as unknown as MediaStream);
  });
  let release!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  let entered = false, deleted = false;
  await page.route("**/ingest/assistant/sessions", async route => {
    entered = true;
    await pending;
    await route.fulfill({ json: { session_id: "late-session" } });
  });
  await page.route("**/ingest/assistant/sessions/late-session", route => {
    deleted = route.request().method() === "DELETE";
    return route.fulfill({ json: {} });
  });
  await page.goto("/assistant");
  await page.getByRole("button", { name: "Start conversation" }).click();
  await expect.poll(() => entered).toBe(true);
  await page.getByRole("button", { name: "End conversation" }).click();
  release();
  await expect.poll(() => deleted).toBe(true);
  await expect(page.getByRole("button", { name: "Start conversation" })).toBeEnabled();
});
