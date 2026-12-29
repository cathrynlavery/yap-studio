var __defProp = Object.defineProperty;
var __name = (target, value) => __defProp(target, "name", { value, configurable: true });

// worker.js
var EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
var json = /* @__PURE__ */ __name((body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } }), "json");
var SOURCE_CHANNELS = /* @__PURE__ */ new Set([
  "instagram", "tiktok", "x", "youtube", "linkedin", "github", "facebook", "threads", "bluesky",
  "hackernews", "reddit", "littlemight", "google", "bing", "duckduckgo", "chatgpt", "perplexity",
  "claude", "newsletter", "podcast", "producthunt", "substack", "medium", "pinterest", "direct", "other"
]);
var UTM_ALIASES = /* @__PURE__ */ new Map(Object.entries({
  ig: "instagram", tt: "tiktok", twitter: "x", yt: "youtube", li: "linkedin",
  gh: "github", fb: "facebook", bsky: "bluesky", hn: "hackernews", ph: "producthunt",
  email: "newsletter", kit: "newsletter", convertkit: "newsletter", lm: "littlemight"
}));
var REFERRER_CHANNELS = {
  instagram: ["instagram.com"],
  tiktok: ["tiktok.com"],
  x: ["t.co", "x.com", "twitter.com"],
  youtube: ["youtube.com", "youtu.be"],
  linkedin: ["linkedin.com", "lnkd.in"],
  github: ["github.com"],
  threads: ["threads.net", "threads.com"],
  facebook: ["facebook.com", "fb.com"],
  bluesky: ["bsky.app"],
  hackernews: ["news.ycombinator.com"],
  reddit: ["reddit.com"],
  littlemight: ["littlemight.com"],
  bing: ["bing.com"],
  duckduckgo: ["duckduckgo.com"],
  chatgpt: ["chatgpt.com", "chat.openai.com"],
  perplexity: ["perplexity.ai"],
  claude: ["claude.ai"],
  producthunt: ["producthunt.com"],
  substack: ["substack.com"],
  medium: ["medium.com"],
  pinterest: ["pinterest.com"]
};
function channelFromUtm(value) {
  if (typeof value !== "string") return null;
  const utm = value.toLowerCase().trim();
  if (!utm) return null;
  const normalized = utm.replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  return UTM_ALIASES.get(normalized) ?? (SOURCE_CHANNELS.has(normalized) ? normalized : "other");
}
__name(channelFromUtm, "channelFromUtm");
function channelFromReferrer(value) {
  if (typeof value !== "string") return null;
  const ref = value.trim();
  if (!ref) return null;
  let host;
  try {
    const isUrl = /^[a-z][a-z0-9+.-]*:\/\//i.test(ref);
    if (!isUrl && /[/\\?#@]|:$/.test(ref)) return null;
    host = new URL(isUrl ? ref : `https://${ref}`).hostname.toLowerCase().replace(/^www\.|\.$/g, "");
  } catch {
    return null;
  }
  const matches = (domain) => host === domain || host.endsWith(`.${domain}`);
  if (!host || matches("yapstudio.app") || host === "localhost") return null;
  for (const [channel, domains] of Object.entries(REFERRER_CHANNELS)) {
    if (domains.some(matches)) return channel;
  }
  if (/(?:^|\.)google\.(?:[a-z]{2,}|(?:co|com)\.[a-z]{2})$/.test(host)) return "google";
  return "other";
}
__name(channelFromReferrer, "channelFromReferrer");
function sourceTagFor(source) {
  if (!source || typeof source !== "object") return null;
  const prototype = Object.getPrototypeOf(source);
  if (prototype !== Object.prototype && prototype !== null) return null;
  const channel = channelFromUtm(source.utm) ?? channelFromReferrer(source.ref) ?? "direct";
  return `lm_source_yap_${channel}`;
}
__name(sourceTagFor, "sourceTagFor");
async function waitlist(request, env) {
  if (request.method !== "POST") return json({ ok: false, error: "method" }, 405);
  let body = {};
  try {
    body = await request.json();
  } catch {
    return json({ ok: false, error: "bad_request" }, 400);
  }
  if (body.company) return json({ ok: true });
  const email = String(body.email || "").trim().toLowerCase();
  if (email.length > 254 || !EMAIL.test(email)) return json({ ok: false, error: "invalid_email" }, 400);
  const headers = { "Content-Type": "application/json", Accept: "application/json", "X-Kit-Api-Key": env.KIT_API_KEY };
  const sub = await fetch("https://api.kit.com/v4/subscribers", {
    method: "POST",
    headers,
    body: JSON.stringify({ email_address: email, state: "active" })
  });
  if (!sub.ok) return json({ ok: false, error: "kit_subscriber", status: sub.status }, 502);
  const tag = await fetch(`https://api.kit.com/v4/tags/${env.KIT_TAG_ID}/subscribers`, {
    method: "POST",
    headers,
    body: JSON.stringify({ email_address: email })
  });
  if (!tag.ok) return json({ ok: false, error: "kit_tag", status: tag.status }, 502);
  const name = sourceTagFor(body.source);
  if (name) {
    try {
      const created = await fetch("https://api.kit.com/v4/tags", {
        method: "POST",
        headers,
        body: JSON.stringify({ name })
      });
      if (!created.ok) throw new Error("source tag creation failed");
      const id = (await created.json()).tag?.id;
      if (!id) throw new Error("missing source tag id");
      const applied = await fetch(`https://api.kit.com/v4/tags/${id}/subscribers`, {
        method: "POST",
        headers,
        body: JSON.stringify({ email_address: email })
      });
      if (!applied.ok) throw new Error("source tag assignment failed");
    } catch {
      console.error("waitlist source tag failed");
    }
  }
  return json({ ok: true });
}
__name(waitlist, "waitlist");
async function why(request, env) {
  if (request.method !== "POST") return json({ ok: false, error: "method" }, 405);
  let body = {};
  try {
    body = await request.json();
  } catch {
    return json({ ok: false, error: "bad_request" }, 400);
  }
  if (body.company) return json({ ok: true });
  const email = String(body.email || "").trim().toLowerCase();
  const answer = String(body.why || "").trim().slice(0, 600);
  if (email.length > 254 || !EMAIL.test(email)) return json({ ok: false, error: "invalid_email" }, 400);
  if (!answer) return json({ ok: false, error: "empty" }, 400);
  const res = await fetch("https://api.kit.com/v4/subscribers", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json", "X-Kit-Api-Key": env.KIT_API_KEY },
    body: JSON.stringify({ email_address: email, fields: { yap_studio_why: answer } })
  });
  if (!res.ok) return json({ ok: false, error: "kit_field", status: res.status }, 502);
  return json({ ok: true });
}
__name(why, "why");
var EVENTS = /* @__PURE__ */ new Set(["signup", "why", "follow_x", "follow_instagram", "hero_pick", "slide_pick", "rail_next", "copy_feedback"]);
function record(env, request, name, detail = "") {
  if (!env.EVENTS) return;
  const ref = request.headers.get("Referer") || "";
  let refHost = "";
  try {
    refHost = ref ? new URL(ref).hostname : "";
  } catch {
  }
  env.EVENTS.writeDataPoint({
    indexes: [name],
    blobs: [name, new URL(request.url).pathname, refHost, request.cf?.country || "", String(detail).slice(0, 64)],
    doubles: [1]
  });
}
__name(record, "record");
async function event(request, env) {
  if (request.method !== "POST") return json({ ok: false }, 405);
  let body = {};
  try {
    body = await request.json();
  } catch {
    return json({ ok: false }, 400);
  }
  if (!EVENTS.has(body.name)) return json({ ok: false }, 400);
  const src = String(body.src || "").slice(0, 32);
  if (env.EVENTS) env.EVENTS.writeDataPoint({ indexes: [body.name], blobs: [body.name, String(body.path || "/").slice(0, 64), src, request.cf?.country || "", String(body.detail || "").slice(0, 64)], doubles: [1] });
  return json({ ok: true });
}
__name(event, "event");
var worker_default = {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.yapstudio.app") return Response.redirect(`https://yapstudio.app${url.pathname}${url.search}`, 301);
    if (url.pathname === "/api/waitlist") return waitlist(request, env);
    if (url.pathname === "/api/why") return why(request, env);
    if (url.pathname === "/api/e") return event(request, env);
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html") && !/bot|crawl|spider|preview/i.test(request.headers.get("User-Agent") || "")) record(env, request, "pageview", url.searchParams.get("utm_source") || "");
    return env.ASSETS.fetch(request);
  }
};
export {
  channelFromReferrer,
  channelFromUtm,
  sourceTagFor,
  worker_default as default
};
//# sourceMappingURL=worker.js.map
