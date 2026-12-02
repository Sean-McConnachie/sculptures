// sculptures.jmcc.nz service worker (built by `python -m website`; do not edit)
const CACHE = 'site-910923769f';
const PRECACHE = ["./", "arena/", "arena/data/philosophy-maths-nature.json", "arena/data/vanilla.json", "arena/media/philosophy-maths-nature/p11/art.webp", "arena/media/philosophy-maths-nature/p11/steps/step-1.webp", "arena/media/philosophy-maths-nature/p11/steps/step-2.webp", "arena/media/philosophy-maths-nature/p11/steps/step-3.webp", "arena/media/philosophy-maths-nature/p11/steps/step-4.webp", "arena/media/philosophy-maths-nature/p11/steps/step-5.webp", "arena/media/philosophy-maths-nature/p16/art.webp", "arena/media/philosophy-maths-nature/p16/steps/step-1.webp", "arena/media/philosophy-maths-nature/p16/steps/step-2.webp", "arena/media/philosophy-maths-nature/p16/steps/step-3.webp", "arena/media/philosophy-maths-nature/p16/steps/step-4.webp", "arena/media/philosophy-maths-nature/p24/art.webp", "arena/media/philosophy-maths-nature/p24/steps/step-1.webp", "arena/media/philosophy-maths-nature/p24/steps/step-2.webp", "arena/media/philosophy-maths-nature/p24/steps/step-3.webp", "arena/media/philosophy-maths-nature/p24/steps/step-4.webp", "arena/media/vanilla/p15/art.webp", "arena/media/vanilla/p15/steps/step-1.webp", "arena/media/vanilla/p15/steps/step-2.webp", "arena/media/vanilla/p15/steps/step-3.webp", "arena/media/vanilla/p15/steps/step-4.webp", "arena/media/vanilla/p17/art.webp", "arena/media/vanilla/p17/steps/step-1.webp", "arena/media/vanilla/p17/steps/step-2.webp", "arena/media/vanilla/p17/steps/step-3.webp", "arena/media/vanilla/p17/steps/step-4.webp", "arena/media/vanilla/p26/art.webp", "arena/media/vanilla/p26/steps/step-1.webp", "arena/media/vanilla/p26/steps/step-2.webp", "arena/media/vanilla/p26/steps/step-3.webp", "arena/media/vanilla/p26/steps/step-4.webp", "assets/perp_same.glb", "assets/reflect_reflect.glb", "assets/room.sog", "assets/rotate180_reflect.glb", "bundle.js", "fonts/OFL.txt", "fonts/space-grotesk-latin.woff2", "icons/icon-192.png", "icons/icon-512.png", "manifest.webmanifest", "media/arena-philosophy-maths-nature-p11.webp", "media/arena-philosophy-maths-nature-p16.webp", "media/arena-philosophy-maths-nature-p24.webp", "media/arena-vanilla-p15.webp", "media/arena-vanilla-p17.webp", "media/arena-vanilla-p26.webp", "media/showroom-backdrop.webp", "showroom/"];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    // The old showroom-only worker served / cache-first; reload its pages under this one.
    const migrating = keys.some((k) => k.startsWith('showroom-'));
    await Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
    if (migrating) {
      for (const w of await self.clients.matchAll({ type: 'window' })) w.navigate(w.url);
    }
  })());
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;  // analytics and other hosts: straight to the network
  const fresh = req.mode === 'navigate' || url.pathname.endsWith('/') ||
                /\.(html|json|webmanifest)$/.test(url.pathname);
  if (fresh) {
    e.respondWith(fetch(req).then((res) => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    }).catch(() => caches.match(req, { ignoreSearch: true })));
  } else {
    e.respondWith(caches.match(req, { ignoreSearch: true }).then((r) => r || fetch(req)));
  }
});
