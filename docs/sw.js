const CACHE = 'showroom-9e99734b79';
const ASSETS = [".", "assets/perp_same.glb", "assets/reflect_reflect.glb", "assets/room.sog", "assets/rotate180_reflect.glb", "bundle.js", "icons/icon-192.png", "icons/icon-512.png", "index.html", "manifest.webmanifest"];
self.addEventListener('install', (e) => {
    e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS))
        .then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
    e.waitUntil(caches.keys().then((keys) => Promise.all(
        keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))
    )).then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
    if (e.request.method !== 'GET') return;
    e.respondWith(caches.match(e.request, { ignoreSearch: true })
        .then((r) => r || fetch(e.request)));
});
