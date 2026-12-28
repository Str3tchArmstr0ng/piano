const C='gsfx-keys-11',SHELL=['./','index.html','catalog.json','manifest.webmanifest','icon.png'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('gsfx-keys')&&x!==C).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
/* the songbook reader and camera helper are big and rarely change, so they are kept separately and downloaded once */
const T='gsfx-tools-1',big=u=>/\/(omr|vis|snd)\//.test(u.pathname);
/* these two headers let the songbook reader use every processor core */
const iso=r=>{if(!r||!r.body||r.type==='opaque')return r;const h=new Headers(r.headers);h.set('Cross-Origin-Opener-Policy','same-origin');h.set('Cross-Origin-Embedder-Policy','credentialless');return new Response(r.body,{status:r.status,statusText:r.statusText,headers:h})};
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin)return;
if(big(u))return e.respondWith(caches.open(T).then(async c=>{const h=await c.match(u.pathname);if(h)return iso(h);const r=await fetch(e.request);if(r.ok&&r.status===200)await c.put(u.pathname,r.clone()).catch(()=>{});return iso(r)}));
e.respondWith(fetch(e.request).then(r=>{if(r.ok){const k=r.clone();caches.open(C).then(c=>c.put(e.request,k))}return r}).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(r=>r||(e.request.mode==='navigate'?caches.match('index.html'):Response.error()))).then(iso))});
