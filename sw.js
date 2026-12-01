// sw.js at the old Pages path: unregister and reload open tabs onto the redirect.
// Returning visitors' browsers fetch this in place of the showroom's caching
// worker (scope /sculptures/). It drops that worker's precache (~32 MB), then
// lets go, and the reload lands on index.html / 404.html, which redirect.
self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil((async () => {
  // Cache Storage is shared by every Pages site on this origin: delete ours only.
  for (const k of await caches.keys()) if (k.startsWith('showroom-')) await caches.delete(k)
  await self.registration.unregister()
  for (const c of await self.clients.matchAll({ type: 'window' })) c.navigate(c.url)
})()))
