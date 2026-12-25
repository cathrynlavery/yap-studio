import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import worker, { channelFromReferrer, channelFromUtm, sourceTagFor } from "../../site/src/worker.js";

test("normalizes UTM sources", () => {
  assert.equal(channelFromUtm(" --IG!! "), "instagram");
  assert.equal(channelFromUtm("Podcast Ep 12"), "other");
  assert.equal(channelFromUtm("podcast"), "podcast");
  assert.equal(channelFromUtm("!".repeat(300) + "ig"), "instagram");
  assert.equal(channelFromUtm("a".repeat(100)), "other");
  assert.equal(channelFromUtm("constructor"), "other");
  assert.equal(channelFromUtm("PH"), "producthunt");
  assert.equal(channelFromUtm("lm"), "littlemight");
  for (const alias of ["email", "kit", "convertkit"]) {
    assert.equal(channelFromUtm(alias), "newsletter");
  }
  assert.equal(channelFromUtm(" \t"), null);
  assert.equal(channelFromUtm(123), null);
});

test("normalizes referrer hosts and URLs", () => {
  assert.equal(channelFromReferrer("https://github.com/x"), "github");
  assert.equal(channelFromReferrer("https://www.littlemight.com/links/"), "littlemight");
  assert.equal(channelFromReferrer("https://yapstudio.app/"), null);
  assert.equal(channelFromReferrer("preview.yapstudio.app"), null);
  assert.equal(channelFromReferrer("localhost:3000"), null);
  assert.equal(channelFromReferrer("producthunt.com"), "producthunt");
  assert.equal(channelFromReferrer("example.substack.com"), "substack");
  assert.equal(channelFromReferrer("medium.com"), "medium");
  assert.equal(channelFromReferrer("pinterest.com"), "pinterest");
  assert.equal(channelFromReferrer("m.youtube.com"), "youtube");
  assert.equal(channelFromReferrer("example.org"), "other");
  assert.equal(channelFromReferrer("github.com.example.net"), "other");
  assert.equal(channelFromReferrer("https://www.google.co.uk/search"), "google");
  assert.equal(channelFromReferrer("not a host"), null);
  assert.equal(channelFromReferrer("https:"), null);
});

test("selects a tag for plain source objects", () => {
  assert.equal(sourceTagFor({}), "lm_source_yap_direct");
  assert.equal(sourceTagFor({ utm: "ig", ref: "github.com" }), "lm_source_yap_instagram");
  assert.equal(sourceTagFor({ utm: " ", ref: "github.com" }), "lm_source_yap_github");
  assert.equal(sourceTagFor({ utm: "!", ref: "github.com" }), "lm_source_yap_other");
  assert.equal(sourceTagFor({ utm: "whatever" }), "lm_source_yap_other");
  assert.equal(sourceTagFor(undefined), null);
  assert.equal(sourceTagFor(null), null);
  assert.equal(sourceTagFor([]), null);
  assert.equal(sourceTagFor("ig"), null);
});

const email = "pp-test-a@example.com";
const tagsUrl = "https://api.kit.com/v4/tags";
const source = { ref: "https://github.com/" };
const env = { KIT_API_KEY: "k", KIT_TAG_ID: "1", ASSETS: { fetch: () => new Response("") } };

async function signup(t, signupSource, responseFor = () => ({ ok: true, json: async () => ({ tag: { id: 99 } }) })) {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push({ url, method: options.method, body: JSON.parse(options.body) });
    return responseFor(url);
  });
  const response = await worker.fetch(new Request("https://yapstudio.app/api/waitlist", {
    method: "POST",
    body: JSON.stringify({ email, source: signupSource })
  }), env);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { ok: true });
  return calls;
}

test("creates and applies the source tag after applying the waitlist tag", async (t) => {
  const calls = await signup(t, source);
  assert.deepEqual(calls, [
    { url: "https://api.kit.com/v4/subscribers", method: "POST", body: { email_address: email, state: "active" } },
    { url: `${tagsUrl}/1/subscribers`, method: "POST", body: { email_address: email } },
    { url: tagsUrl, method: "POST", body: { name: "lm_source_yap_github" } },
    { url: `${tagsUrl}/99/subscribers`, method: "POST", body: { email_address: email } }
  ]);
});

test("skips source tagging for a signup without source", async (t) => {
  const calls = await signup(t, undefined);
  assert.equal(calls.length, 2);
  assert.ok(calls.every(({ url }) => url !== tagsUrl));
});

test("a source tagging failure still returns signup success", async (t) => {
  for (const [failure, responseFor, callCount] of [
    ["tag creation rejected", (url) => ({ ok: url !== tagsUrl }), 3],
    ["tag id missing", () => ({ ok: true, json: async () => ({ tag: {} }) }), 3],
    ["tag assignment rejected", (url) => ({ ok: !url.endsWith("/99/subscribers"), json: async () => ({ tag: { id: 99 } }) }), 4],
    ["network error", (url) => { if (url === tagsUrl) throw new Error(email); return { ok: true }; }, 3]
  ]) {
    await t.test(failure, async (t) => {
      const log = t.mock.method(console, "error", () => {});
      const calls = await signup(t, source, responseFor);
      assert.equal(calls.length, callCount);
      assert.deepEqual(log.mock.calls.map(({ arguments: args }) => args), [["waitlist source tag failed"]]);
    });
  }
});

test("the form sends the source captured when the landing page loaded", async () => {
  const script = readFileSync(new URL("../../site/public/shared/captions.js", import.meta.url), "utf8");
  const storage = new Map();
  const sessionStorage = { getItem: (key) => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value) };
  const key = "yap-signup-source";
  async function submit(search, referrer, pageStorage = sessionStorage) {
    let onSubmit;
    let body;
    const fields = { ".form-status": {}, "button[type=submit]": {}, "input[type=email]": { value: email } };
    const form = {
      addEventListener: (_, handler) => { onSubmit = handler; },
      querySelector: (selector) => fields[selector],
      reset() {},
      dispatchEvent() {}
    };
    const window = { sessionStorage: pageStorage, location: { search }, matchMedia: () => ({}), YAP_WAITLIST_URL: "/api/waitlist" };
    const document = { referrer, querySelectorAll: () => [form] };
    runInNewContext(script, {
      window, document, URL, URLSearchParams, CustomEvent,
      fetch: async (_, options) => { body = JSON.parse(options.body); return Response.json({ ok: true }); }
    });
    window.location.search = "?utm_source=changed_after_load";
    window.Yap.waitlist();
    await onSubmit({ preventDefault() {} });
    return body.source;
  }
  assert.deepEqual(await submit("", ""), {});
  assert.deepEqual(JSON.parse(storage.get(key)), {});
  assert.deepEqual(await submit("", "https://github.com/"), { ref: "github.com" });
  assert.deepEqual(JSON.parse(storage.get(key)), { ref: "github.com" });
  assert.deepEqual(await submit("", "https://yapstudio.app/"), { ref: "github.com" });
  assert.deepEqual(await submit("?utm_source=ig", "https://github.com/"), { utm: "ig" });
  assert.deepEqual(JSON.parse(storage.get(key)), { utm: "ig" });
  assert.deepEqual(await submit("?utm_source=%20", "https://youtu.be/video"), { ref: "youtu.be" });
  storage.set(key, "invalid JSON");
  assert.deepEqual(await submit("", "https://www.yapstudio.app/"), {});
  assert.deepEqual(JSON.parse(storage.get(key)), {});
  assert.deepEqual(await submit("", "https://youtu.be/video", null), { ref: "youtu.be" });
});
