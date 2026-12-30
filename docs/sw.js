// ai-art.jmcc.nz service worker (built by `python -m website`; do not edit)
const CACHE = 'site-0cc3a6e2d9';
const PRECACHE = ["./", "arena/", "arena/data/contemporary.json", "arena/data/philosophy-maths-nature.json", "arena/data/topics-2027.json", "arena/data/vanilla.json", "arena/media/contemporary/p08/art.py", "arena/media/contemporary/p08/art.webp", "arena/media/contemporary/p08/steps/step-1.webp", "arena/media/contemporary/p08/steps/step-2.webp", "arena/media/contemporary/p08/steps/step-3.webp", "arena/media/contemporary/p19/art.py", "arena/media/contemporary/p19/art.webp", "arena/media/contemporary/p19/steps/step-1.webp", "arena/media/contemporary/p19/steps/step-2.webp", "arena/media/contemporary/p19/steps/step-3.webp", "arena/media/contemporary/p19/steps/step-4.webp", "arena/media/contemporary/p23/art.py", "arena/media/contemporary/p23/art.webp", "arena/media/contemporary/p23/steps/step-1.webp", "arena/media/contemporary/p23/steps/step-2.webp", "arena/media/contemporary/p23/steps/step-3.webp", "arena/media/contemporary/p23/steps/step-4.webp", "arena/media/philosophy-maths-nature/p11/art.py", "arena/media/philosophy-maths-nature/p11/art.webp", "arena/media/philosophy-maths-nature/p11/steps/step-1.webp", "arena/media/philosophy-maths-nature/p11/steps/step-2.webp", "arena/media/philosophy-maths-nature/p11/steps/step-3.webp", "arena/media/philosophy-maths-nature/p11/steps/step-4.webp", "arena/media/philosophy-maths-nature/p11/steps/step-5.webp", "arena/media/philosophy-maths-nature/p16/art.py", "arena/media/philosophy-maths-nature/p16/art.webp", "arena/media/philosophy-maths-nature/p16/steps/step-1.webp", "arena/media/philosophy-maths-nature/p16/steps/step-2.webp", "arena/media/philosophy-maths-nature/p16/steps/step-3.webp", "arena/media/philosophy-maths-nature/p16/steps/step-4.webp", "arena/media/philosophy-maths-nature/p24/art.py", "arena/media/philosophy-maths-nature/p24/art.webp", "arena/media/philosophy-maths-nature/p24/steps/step-1.webp", "arena/media/philosophy-maths-nature/p24/steps/step-2.webp", "arena/media/philosophy-maths-nature/p24/steps/step-3.webp", "arena/media/philosophy-maths-nature/p24/steps/step-4.webp", "arena/media/topics-2027/p542/art.py", "arena/media/topics-2027/p542/steps/step-1.webp", "arena/media/topics-2027/p542/steps/step-2.webp", "arena/media/topics-2027/p542/steps/step-3.webp", "arena/media/topics-2027/p542/steps/step-4.webp", "arena/media/topics-2027/p542/steps/step-5.webp", "arena/media/topics-2027/p542/view.webp", "arena/media/topics-2027/p545/art.py", "arena/media/topics-2027/p545/steps/step-1.webp", "arena/media/topics-2027/p545/steps/step-2.webp", "arena/media/topics-2027/p545/steps/step-3.webp", "arena/media/topics-2027/p545/steps/step-4.webp", "arena/media/topics-2027/p545/steps/step-5.webp", "arena/media/topics-2027/p545/view.webp", "arena/media/topics-2027/p561/art.py", "arena/media/topics-2027/p561/steps/step-1.webp", "arena/media/topics-2027/p561/steps/step-2.webp", "arena/media/topics-2027/p561/steps/step-3.webp", "arena/media/topics-2027/p561/steps/step-4.webp", "arena/media/topics-2027/p561/steps/step-5.webp", "arena/media/topics-2027/p561/view.webp", "arena/media/vanilla/p15/art.py", "arena/media/vanilla/p15/art.webp", "arena/media/vanilla/p15/steps/step-1.webp", "arena/media/vanilla/p15/steps/step-2.webp", "arena/media/vanilla/p15/steps/step-3.webp", "arena/media/vanilla/p15/steps/step-4.webp", "arena/media/vanilla/p17/art.py", "arena/media/vanilla/p17/art.webp", "arena/media/vanilla/p17/steps/step-1.webp", "arena/media/vanilla/p17/steps/step-2.webp", "arena/media/vanilla/p17/steps/step-3.webp", "arena/media/vanilla/p17/steps/step-4.webp", "arena/media/vanilla/p26/art.py", "arena/media/vanilla/p26/art.webp", "arena/media/vanilla/p26/steps/step-1.webp", "arena/media/vanilla/p26/steps/step-2.webp", "arena/media/vanilla/p26/steps/step-3.webp", "arena/media/vanilla/p26/steps/step-4.webp", "assets/perp_same.glb", "assets/reflect_reflect.glb", "assets/room.sog", "assets/rotate180_reflect.glb", "bundle.js", "fonts/OFL.txt", "fonts/space-grotesk-latin.woff2", "icons/icon-192.png", "icons/icon-512.png", "manifest.webmanifest", "media/arena-contemporary-p08.webp", "media/arena-contemporary-p19.webp", "media/arena-contemporary-p23.webp", "media/arena-philosophy-maths-nature-p11.webp", "media/arena-philosophy-maths-nature-p16.webp", "media/arena-philosophy-maths-nature-p24.webp", "media/arena-topics-2027-p542.webp", "media/arena-topics-2027-p545.webp", "media/arena-topics-2027-p561.webp", "media/arena-vanilla-p15.webp", "media/arena-vanilla-p17.webp", "media/arena-vanilla-p26.webp", "media/showroom-backdrop.webp", "showroom/"];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    // Drop older caches (incl. the retired showroom-* worker's) and take over quietly.
    // Never navigate or reload open pages: an update must not interrupt anyone.
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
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
