// Makes the page installable and usable with no signal (common at these beaches).
// Page and forecast: newest from the network, saved copy if the network fails or is slow.
// Photos and icons: saved copy first, refreshed in the background.
const PREFIX = "strait-surf-";   // other projects share this github.io origin, so only touch our own caches
const CACHE = PREFIX + "v2";
const SHELL = ["./", "forecast.json", "manifest.webmanifest", "icons/icon-192.png", "icons/apple-touch-icon.png",
  "vendor/leaflet/leaflet.js", "vendor/leaflet/leaflet.css",
  "img/elwha.jpg", "img/crescent.jpg", "img/jordan.jpg"];
const SLOW_MS = 5000;

// Satellite tiles for the opening map view, so it works offline from the start. Others are saved as they're seen.
const TILES = [];
for (let x = 38; x <= 41; x++) for (let y = 87; y <= 91; y++) TILES.push(`tiles/8/${x}/${y}.webp`);
for (let x = 76; x <= 82; x++) for (let y = 174; y <= 182; y++) TILES.push(`tiles/9/${x}/${y}.webp`);

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, { cache: "no-cache" })))).then(() => self.skipWaiting()));
  e.waitUntil(caches.open(CACHE).then(c => Promise.allSettled(TILES.map(t => c.add(t)))));
});

self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k.startsWith(PREFIX) && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

async function fetchAndSave(request, key) {
  const res = await fetch(request, { cache: "no-cache" });
  if (res.ok) await (await caches.open(CACHE)).put(key, res.clone());
  return res;
}

// Tells the page it got a saved copy, so it can say so.
async function savedCopy(key) {
  const res = await caches.match(key);
  if (!res) return null;
  const headers = new Headers(res.headers);
  headers.set("X-Saved-Copy", "1");
  return new Response(res.body, { status: res.status, headers });
}

async function newest(event, key) {
  const network = fetchAndSave(event.request, key);
  event.waitUntil(network.catch(() => {}));   // a slow download still updates the saved copy
  const slow = new Promise(r => setTimeout(r, SLOW_MS, null));
  const res = await Promise.race([network.catch(() => null), slow]);
  if (res && res.ok) return res;
  return (await savedCopy(key)) || network;
}

self.addEventListener("fetch", event => {
  const { request } = event, url = new URL(request.url);
  if (request.method !== "GET" || !url.href.startsWith(self.registration.scope)) return;
  if (request.mode === "navigate") {
    // Only the app page itself; anything else under this path loads normally.
    if (url.pathname === new URL(self.registration.scope).pathname || url.pathname.endsWith("/index.html")) event.respondWith(newest(event, "./"));
  } else if (url.pathname.endsWith("/forecast.json")) {
    event.respondWith(newest(event, "forecast.json"));
  } else if (/\/(tiles|vendor)\//.test(url.pathname)) {   // these never change under the same name
    event.respondWith(caches.match(request).then(hit => hit || fetchAndSave(request, request)));
  } else {
    const update = fetchAndSave(request, request);
    event.waitUntil(update.catch(() => {}));
    event.respondWith(caches.match(request).then(hit => hit || update));
  }
});
