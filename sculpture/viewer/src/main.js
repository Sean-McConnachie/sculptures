/**
 * Showroom viewer — place sculpture GLBs inside a 3-D gaussian-splat room scan.
 *
 * Everything arrives pre-embedded in window.SHOWROOM_DATA (built by
 * sculpture/showroom.py): a SOG splat bundle plus one or more GLB models, all
 * base64.  Assets are handed to the engine as in-memory `contents`, so the page
 * makes zero network requests — it works from file://, an iframe, or any
 * locked-down CSP host.
 *
 * Controls: left-drag looks around, right-drag orbits, Shift+drag / middle-drag
 * pans, wheel zooms, WASD / arrow keys fly.  On touch, one-finger drag looks
 * around, two fingers pan/pinch-zoom, and an on-screen arrow pad walks.  Click a
 * sculpture (or use the list) to select it; 1/2/3 switch move/rotate/scale
 * gizmos; F focuses the camera on the selection; Esc deselects.  "Room" selects
 * the splat scan itself so the room can be levelled/scaled against the
 * sculptures' true metric size.  Layouts autosave to localStorage and export
 * as JSON.
 */
import * as pc from 'playcanvas';
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';
import { ShadowCatcher } from 'playcanvas/scripts/esm/shadow-catcher.mjs';

const DATA = window.SHOWROOM_DATA;
const LS_KEY = 'sculpture-showroom:' + (DATA.title || 'untitled');
const SETTINGS_KEY = 'sculpture-showroom:settings';

const DEFAULT_SETTINGS = {
    moveSpeed: 1.5,     // m/s — walking pace; WASD fly + pan speed
    renderScale: 1,     // device pixel ratio cap; <1 undersamples for speed
    shadows: 1024,      // shadow map resolution; 0 = off
    antialias: false    // MSAA is a context attribute: needs reload to change
};
function loadSettings() {
    try {
        return Object.assign({}, DEFAULT_SETTINGS,
            JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}'));
    } catch (e) {
        return Object.assign({}, DEFAULT_SETTINGS);
    }
}
const settings = loadSettings();
function saveSettings() {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (e) { }
}

const $ = (id) => document.getElementById(id);
const COARSE = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
const setStatus = (msg) => { const el = $('loading-status'); if (el) el.textContent = msg; };

function fail(err) {
    console.error(err);
    const el = $('loading');
    if (el) {
        el.classList.add('error');
        el.innerHTML = '<div><strong>Could not start the showroom viewer</strong><br>' +
            String(err && err.message ? err.message : err) + '</div>';
    }
}

function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
}

async function fetchBytes(url, label) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`fetching ${label} failed (${resp.status})`);
    if (!resp.body) return new Uint8Array(await resp.arrayBuffer());
    const total = parseInt(resp.headers.get('content-length') || '0', 10);
    const reader = resp.body.getReader();
    const chunks = [];
    let got = 0;
    for (; ;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        got += value.length;
        setStatus(`Loading ${label}… ${(got / 1048576).toFixed(1)}` +
            (total ? ` / ${(total / 1048576).toFixed(1)}` : '') + ' MB');
    }
    const out = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
}

// Payloads are either embedded base64 (single-file build) or a relative URL
// (the multi-file / PWA site build).
async function loadPayload(spec, label) {
    if (spec.b64) {
        setStatus(`Decoding ${label} (${(spec.b64.length * 0.75 / 1048576).toFixed(0)} MB)…`);
        await nextFrame();
        const bytes = b64ToBytes(spec.b64);
        spec.b64 = null;
        return bytes;
    }
    if (spec.url) return fetchBytes(spec.url, label);
    throw new Error(`no data or url for ${label}`);
}

const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r)));

// ------------------------------------------------------------------ engine --
async function createApp(canvas) {
    const device = await pc.createGraphicsDevice(canvas, {
        deviceTypes: ['webgl2'],
        antialias: !!settings.antialias,
        powerPreference: 'high-performance'
    });
    device.maxPixelRatio = settings.renderScale;

    const opts = new pc.AppOptions();
    opts.graphicsDevice = device;
    opts.mouse = new pc.Mouse(canvas);
    opts.touch = new pc.TouchDevice(canvas);
    opts.keyboard = new pc.Keyboard(window);
    opts.componentSystems = [
        pc.RenderComponentSystem,
        pc.CameraComponentSystem,
        pc.LightComponentSystem,
        pc.ScriptComponentSystem,
        pc.GSplatComponentSystem
    ];
    opts.resourceHandlers = [
        pc.TextureHandler,
        pc.ContainerHandler,
        pc.RenderHandler,
        pc.MaterialHandler,
        pc.GSplatHandler
    ];
    const app = new pc.AppBase(canvas);
    app.init(opts);
    app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
    app.setCanvasResolution(pc.RESOLUTION_AUTO);
    window.addEventListener('resize', () => app.resizeCanvas());
    return app;
}

// Soft indoor image-based lighting from a tiny painted equirect (so the
// plywood/metal PBR materials get believable ambience + reflections).
function applyEnvLighting(app) {
    try {
        const c = document.createElement('canvas');
        c.width = 128; c.height = 64;
        const ctx = c.getContext('2d');
        const g = ctx.createLinearGradient(0, 0, 0, 64);
        g.addColorStop(0.0, '#dfe9f2');
        g.addColorStop(0.45, '#cfc4b2');
        g.addColorStop(0.55, '#6e675c');
        g.addColorStop(1.0, '#403c35');
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, 128, 64);
        ctx.fillStyle = 'rgba(255,252,240,0.95)';   // a bright "window"
        ctx.fillRect(18, 14, 26, 20);
        ctx.fillStyle = 'rgba(255,250,235,0.5)';
        ctx.fillRect(80, 16, 18, 16);

        const tex = new pc.Texture(app.graphicsDevice, {
            width: c.width, height: c.height,
            format: pc.PIXELFORMAT_SRGBA8, mipmaps: false
        });
        tex.setSource(c);
        const source = pc.EnvLighting.generateLightingSource(tex);
        app.scene.envAtlas = pc.EnvLighting.generateAtlas(source);
        source.destroy();
        tex.destroy();
    } catch (e) {
        console.warn('env lighting unavailable, using flat ambient', e);
    }
    app.scene.ambientLight = new pc.Color(0.22, 0.22, 0.24);
}

function addLights(app) {
    const sun = new pc.Entity('sun');
    sun.addComponent('light', {
        type: 'directional',
        color: new pc.Color(1.0, 0.96, 0.88),
        intensity: 1.5,
        castShadows: settings.shadows > 0,
        shadowResolution: settings.shadows || 1024,
        shadowDistance: 14,
        shadowBias: 0.2,
        normalOffsetBias: 0.05,
        shadowIntensity: 0.6
    });
    sun.setEulerAngles(-55, 35, 0);
    app.root.addChild(sun);

    // transparent plane at floor level so sculpture shadows darken the splat
    // (drawBucket 0 = render after the gaussian-splat ground; see engine script docs)
    const catcher = new pc.Entity('shadow-catcher');
    catcher.addComponent('script');
    catcher.script.create(ShadowCatcher, {
        properties: { scale: new pc.Vec3(24, 1, 24), drawBucket: 0 }
    });
    catcher.setLocalPosition(0, 0.005, 0);
    app.root.addChild(catcher);

    const fill = new pc.Entity('fill');
    fill.addComponent('light', {
        type: 'directional',
        color: new pc.Color(0.75, 0.8, 0.9),
        intensity: 0.45,
        castShadows: false
    });
    fill.setEulerAngles(-30, -140, 0);
    app.root.addChild(fill);
    return sun;
}

// ------------------------------------------------------------------- assets --
function loadAsset(app, asset) {
    return new Promise((resolve, reject) => {
        asset.on('load', () => resolve(asset));
        asset.on('error', (err) => reject(new Error(`loading ${asset.name}: ${err}`)));
        app.assets.add(asset);
        app.assets.load(asset);
    });
}

// ---------------------------------------------------------------- transforms --
const getT = (e) => ({
    position: e.getLocalPosition().toArray(),
    rotation: e.getLocalEulerAngles().toArray(),
    scale: e.getLocalScale().toArray()
});
const setT = (e, t) => {
    if (!t) return;
    if (t.position) e.setLocalPosition(...t.position);
    if (t.rotation) e.setLocalEulerAngles(...t.rotation);
    if (t.scale) e.setLocalScale(...t.scale);
};

function worldAabb(entity) {
    let aabb = null;
    for (const r of entity.findComponents('render')) {
        for (const mi of r.meshInstances) {
            if (!aabb) { aabb = new pc.BoundingBox(); aabb.copy(mi.aabb); }
            else aabb.add(mi.aabb);
        }
    }
    return aabb;
}

// -------------------------------------------------------------------- main --
async function main() {
    if (!DATA || !(DATA.splat_b64 || DATA.splat_url)) {
        throw new Error('no embedded showroom data found');
    }
    const canvas = $('showroom-canvas');

    setStatus('Starting renderer…');
    await nextFrame();
    const app = await createApp(canvas);

    applyEnvLighting(app);
    const sun = addLights(app);

    // camera + controls
    const camera = new pc.Entity('camera');
    camera.addComponent('camera', {
        clearColor: new pc.Color(0.07, 0.075, 0.09),
        fov: 65,
        nearClip: 0.02,
        farClip: 200
    });
    app.root.addChild(camera);
    camera.setLocalPosition(2.8, 1.7, 2.8);
    camera.addComponent('script');
    const controls = camera.script.create(CameraControls);
    controls.pitchRange = new pc.Vec2(-89, 89);
    controls.focusPoint = new pc.Vec3(0, 0.7, 0);
    const applyMoveSpeed = () => {
        controls.moveSpeed = settings.moveSpeed;
        controls.moveFastSpeed = settings.moveSpeed * 2.5;
        controls.moveSlowSpeed = settings.moveSpeed * 0.4;
    };
    applyMoveSpeed();

    // Left-drag looks around, right-drag orbits (the engine hard-codes the
    // opposite), Shift+left-drag keeps panning.  CameraControls picks its mode
    // from the desktop input's button deltas, so remap them as they are read:
    // physical left <-> right, except while Shift is held.  The mapping is
    // chosen at press time and kept until release so a mid-drag Shift change
    // cannot unbalance the accumulated button state.
    let shiftDown = false;
    window.addEventListener('keydown', (e) => { if (e.key === 'Shift') shiftDown = true; });
    window.addEventListener('keyup', (e) => { if (e.key === 'Shift') shiftDown = false; });
    const desktopInput = controls._desktopInput;
    if (desktopInput && desktopInput.read) {
        const readInput = desktopInput.read.bind(desktopInput);
        const heldAs = {};                       // physical button -> mapped index
        desktopInput.read = () => {
            const out = readInput();
            const b = out.button;
            const nb = [0, b[1], 0];             // middle (pan) passes through
            for (const phys of [0, 2]) {
                if (b[phys] === 1) {
                    heldAs[phys] = (phys === 0)
                        ? (shiftDown ? 0 : 2)    // left: look, or pan with Shift
                        : (shiftDown ? 2 : 0);   // right: orbit
                    nb[heldAs[phys]] += 1;
                } else if (b[phys] === -1) {
                    nb[heldAs[phys] !== undefined ? heldAs[phys] : phys] -= 1;
                    delete heldAs[phys];
                }
            }
            out.button = nb;
            return out;
        };
    }

    // Touch: a one-finger drag looks around too.  The engine routes single
    // touches to the orbit controller only, so steal one-finger deltas from
    // the multi-touch source, force fly mode, and re-inject them as the dual
    // gesture source's look input (the engine reads the orbit source before
    // the fly source each frame).  Two fingers keep the orbit path, so pan
    // and pinch-zoom are unchanged.
    const dpadHeld = new Set();     // also guards mode restores, see below
    const orbitTouch = controls._orbitMobileInput;
    const flyTouch = controls._flyMobileInput;
    if (orbitTouch && flyTouch && controls._setMode) {
        const readOrbitTouch = orbitTouch.read.bind(orbitTouch);
        const readFlyTouch = flyTouch.read.bind(flyTouch);
        let fingers = 0;
        const look = [0, 0];
        orbitTouch.read = () => {
            const out = readOrbitTouch();
            fingers = Math.max(0, fingers + out.count[0]);
            if (fingers === 1) {
                look[0] += out.touch[0];
                look[1] += out.touch[1];
                out.touch[0] = 0;
                out.touch[1] = 0;
                controls._setMode('fly');
            } else if (fingers > 1 ||
                (fingers === 0 && out.count[0] < 0 && dpadHeld.size === 0)) {
                controls._setMode('orbit');
            }
            return out;
        };
        flyTouch.read = () => {
            const out = readFlyTouch();
            // native dual-gesture (screen-half joysticks) is replaced by the
            // whole-screen look above and the on-screen arrow pad
            out.leftInput[0] = 0; out.leftInput[1] = 0;
            out.rightInput[0] = look[0]; out.rightInput[1] = look[1];
            look[0] = 0; look[1] = 0;
            return out;
        };
    }

    app.start();

    // ---- load the room splat ----
    const sogBytes = await loadPayload(
        { b64: DATA.splat_b64, url: DATA.splat_url }, 'room scan');
    DATA.splat_b64 = null;
    setStatus('Unpacking gaussian splats…');
    await nextFrame();
    const roomAsset = new pc.Asset('room', 'gsplat', {
        url: 'room.sog', filename: 'room.sog', contents: sogBytes.buffer
    });
    const roomReady = loadAsset(app, roomAsset);

    // ---- load the sculpture GLBs (in parallel with the splat) ----
    const models = [];
    for (const m of DATA.models || []) {
        const bytes = await loadPayload(m, m.name);
        const asset = new pc.Asset(m.name, 'container', {
            url: m.name + '.glb', filename: m.name + '.glb', contents: bytes.buffer
        });
        models.push({ name: m.name, asset });
    }
    setStatus('Building the scene…');
    const modelReady = Promise.all(models.map((m) => loadAsset(app, m.asset)));

    const room = new pc.Entity('room');
    room.setLocalEulerAngles(180, 0, 0);   // gaussian-splat scans are y-down
    app.root.addChild(room);

    await roomReady;
    room.addComponent('gsplat', { asset: roomAsset });
    await modelReady;

    const n = models.length;
    models.forEach((m, i) => {
        const holder = new pc.Entity(m.name);
        const inst = m.asset.resource.instantiateRenderEntity();
        holder.addChild(inst);
        holder.setLocalPosition((i - (n - 1) / 2) * 2.2, 0, 0);
        app.root.addChild(holder);
        m.entity = holder;
    });

    // ---- layout: localStorage > embedded layout > defaults ----
    const applyLayout = (layout) => {
        if (!layout) return;
        setT(room, layout.room);
        for (const m of models) setT(m.entity, layout.models && layout.models[m.name]);
        if (layout.camera) {
            if (layout.camera.position) camera.setLocalPosition(...layout.camera.position);
            if (layout.camera.target) {
                controls.focusPoint = new pc.Vec3(...layout.camera.target);
            }
        }
    };
    const currentLayout = () => ({
        room: getT(room),
        models: Object.fromEntries(models.map((m) => [m.name, getT(m.entity)])),
        camera: {
            position: camera.getLocalPosition().toArray(),
            target: controls.focusPoint.toArray()
        }
    });
    applyLayout(DATA.layout);
    try {
        const saved = localStorage.getItem(LS_KEY);
        if (saved) applyLayout(JSON.parse(saved));
    } catch (e) { /* private mode etc. */ }
    const persist = () => {
        try { localStorage.setItem(LS_KEY, JSON.stringify(currentLayout())); } catch (e) { }
    };

    // ---- gizmos ----
    const gizmoLayer = pc.Gizmo.createLayer(app);
    camera.camera.layers = camera.camera.layers.concat(gizmoLayer.id);
    const gizmos = {
        move: new pc.TranslateGizmo(camera.camera, gizmoLayer),
        rotate: new pc.RotateGizmo(camera.camera, gizmoLayer),
        scale: new pc.ScaleGizmo(camera.camera, gizmoLayer)
    };
    let gizmoBusy = false;
    for (const g of Object.values(gizmos)) {
        g.on('transform:start', () => { gizmoBusy = true; controls.enabled = false; });
        g.on('transform:move', () => refreshTransformInputs());
        g.on('transform:end', () => {
            controls.enabled = true;
            setTimeout(() => { gizmoBusy = false; }, 0);
            refreshTransformInputs();
            persist();
        });
    }
    const snapping = { move: 0.1, rotate: 15, scale: 0.1 };

    let mode = 'move';
    let selected = null;    // { name, entity } or the room pseudo-model

    const roomModel = { name: 'Room', entity: room, isRoom: true };

    function refreshGizmo() {
        for (const g of Object.values(gizmos)) g.detach();
        if (selected) gizmos[mode].attach([selected.entity]);
        document.querySelectorAll('#mode-bar button[data-mode]').forEach((b) => {
            b.classList.toggle('active', b.dataset.mode === mode);
        });
        document.querySelectorAll('#object-list button').forEach((b) => {
            b.classList.toggle('active', !!selected && b.dataset.name === selected.name);
        });
        $('hint').textContent = selected
            ? `${selected.name} — 1 move · 2 rotate · 3 scale · F focus · Esc deselect`
            : (COARSE
                ? 'Tap a sculpture to select it · drag looks around · two fingers pan/zoom · arrows walk'
                : 'Click a sculpture to select it · drag looks around · right-drag orbits · Shift+drag pans · scroll zooms · WASD flies');
    }
    function select(model) {
        selected = model;
        if (model) $('transform-details').open = true;
        refreshGizmo();
        refreshTransformInputs();
    }
    function setMode(m) {
        mode = m;
        refreshGizmo();
    }

    // ---- selection by click ----
    let downX = 0, downY = 0;
    canvas.addEventListener('pointerdown', (e) => { downX = e.clientX; downY = e.clientY; });
    canvas.addEventListener('pointerup', (e) => {
        if (gizmoBusy) return;
        if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;   // was a drag
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left, y = e.clientY - rect.top;
        const from = camera.camera.screenToWorld(x, y, camera.camera.nearClip);
        const to = camera.camera.screenToWorld(x, y, camera.camera.farClip);
        const dir = to.clone().sub(from).normalize();
        const ray = new pc.Ray(from, dir);
        const hit = new pc.Vec3();
        let best = null, bestDist = Infinity;
        for (const m of models) {
            const aabb = worldAabb(m.entity);
            if (aabb && aabb.intersectsRay(ray, hit)) {
                const d = hit.distance(from);
                if (d < bestDist) { bestDist = d; best = m; }
            }
        }
        select(best);
    });

    // ---- keyboard ----
    window.addEventListener('keydown', (e) => {
        if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName)) return;
        if (e.key === '1') setMode('move');
        else if (e.key === '2') setMode('rotate');
        else if (e.key === '3') setMode('scale');
        else if (e.key === 'Escape') select(null);
        else if (e.key === 'f' || e.key === 'F') {
            const target = selected && !selected.isRoom ? worldAabb(selected.entity) : null;
            const p = target ? target.center : new pc.Vec3(0, 0.7, 0);
            controls.focus(p, false);
        }
    });

    // ---- UI ----
    const list = $('object-list');
    for (const m of [...models, roomModel]) {
        const b = document.createElement('button');
        b.textContent = m.isRoom ? '⌂ Room' : m.name;
        b.dataset.name = m.name;
        if (m.isRoom) b.classList.add('room-btn');
        b.addEventListener('click', () => select(selected === m ? null : m));
        list.appendChild(b);
    }
    document.querySelectorAll('#mode-bar button[data-mode]').forEach((b) => {
        b.addEventListener('click', () => setMode(b.dataset.mode));
    });

    // ---- absolute transform fields ----
    const tInputs = {
        px: $('t-px'), py: $('t-py'), pz: $('t-pz'),
        rx: $('t-rx'), ry: $('t-ry'), rz: $('t-rz'),
        s: $('t-s')
    };
    function refreshTransformInputs() {
        const active = document.activeElement;
        const e = selected && selected.entity;
        for (const el of Object.values(tInputs)) el.disabled = !e;
        $('t-hint').textContent = e ? 'metres / degrees' : 'select a piece first';
        if (!e) {
            for (const el of Object.values(tInputs)) el.value = '';
            return;
        }
        const p = e.getLocalPosition(), r = e.getLocalEulerAngles(), s = e.getLocalScale();
        const put = (el, v, digits) => {
            if (el !== active) el.value = v.toFixed(digits);   // don't fight the user's typing
        };
        put(tInputs.px, p.x, 2); put(tInputs.py, p.y, 2); put(tInputs.pz, p.z, 2);
        put(tInputs.rx, r.x, 1); put(tInputs.ry, r.y, 1); put(tInputs.rz, r.z, 1);
        put(tInputs.s, s.x, 2);
    }
    function applyTransformInputs() {
        if (!selected) return;
        const e = selected.entity;
        const num = (el, fallback) => {
            const v = parseFloat(el.value);
            return Number.isFinite(v) ? v : fallback;
        };
        const p = e.getLocalPosition(), r = e.getLocalEulerAngles(), s0 = e.getLocalScale().x;
        e.setLocalPosition(num(tInputs.px, p.x), num(tInputs.py, p.y), num(tInputs.pz, p.z));
        e.setLocalEulerAngles(num(tInputs.rx, r.x), num(tInputs.ry, r.y), num(tInputs.rz, r.z));
        const s = Math.max(num(tInputs.s, s0), 0.01);
        e.setLocalScale(s, s, s);
        persist();
    }
    for (const el of Object.values(tInputs)) {
        el.addEventListener('change', () => { applyTransformInputs(); refreshTransformInputs(); });
    }

    // ---- settings ----
    const bindSelect = (id, value, onChange) => {
        const el = $(id);
        el.value = String(value);
        el.addEventListener('change', () => onChange(el.value));
    };
    bindSelect('set-move', settings.moveSpeed, (v) => {
        settings.moveSpeed = parseFloat(v); saveSettings(); applyMoveSpeed();
    });
    bindSelect('set-scale', settings.renderScale, (v) => {
        settings.renderScale = parseFloat(v); saveSettings();
        app.graphicsDevice.maxPixelRatio = settings.renderScale;
        app.resizeCanvas();
    });
    bindSelect('set-shadows', settings.shadows, (v) => {
        settings.shadows = parseInt(v, 10); saveSettings();
        sun.light.castShadows = settings.shadows > 0;
        if (settings.shadows > 0) sun.light.shadowResolution = settings.shadows;
    });
    bindSelect('set-aa', settings.antialias ? 'on' : 'off', (v) => {
        settings.antialias = v === 'on'; saveSettings();
        $('gpu-line').innerHTML = 'Antialias takes effect after a reload.<br>' + gpuLineText();
    });
    const gpuLineText = () => {
        const r = app.graphicsDevice.unmaskedRenderer || 'unknown renderer';
        const integrated = /intel|iris|uhd\s?graphics|radeon.*graphics|llvmpipe|swiftshader/i.test(r)
            && !/nvidia|geforce|rtx|gtx/i.test(r);
        return 'GPU: ' + r + (integrated
            ? ' <span class="warn">(integrated — launch the browser on your dedicated GPU for full speed)</span>'
            : '');
    };
    $('gpu-line').innerHTML = gpuLineText();
    $('chk-snap').addEventListener('change', (e) => {
        for (const [k, g] of Object.entries(gizmos)) {
            g.snap = e.target.checked;
            g.snapIncrement = snapping[k];
        }
    });
    $('btn-copy').addEventListener('click', async () => {
        const json = JSON.stringify(currentLayout(), null, 2);
        try {
            await navigator.clipboard.writeText(json);
            $('btn-copy').textContent = 'Copied ✓';
        } catch (e) {
            window.prompt('Copy the layout JSON:', json);
        }
        setTimeout(() => { $('btn-copy').textContent = 'Copy layout'; }, 1500);
    });
    $('btn-download').addEventListener('click', () => {
        const blob = new Blob([JSON.stringify(currentLayout(), null, 2)],
            { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'placements.json';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    });
    // ---- collapsible panel ----
    const PANEL_KEY = 'sculpture-showroom:panel';
    const uiPanel = $('ui');
    const collapseBtn = $('btn-collapse');
    const setCollapsed = (c, save) => {
        uiPanel.classList.toggle('collapsed', c);
        collapseBtn.setAttribute('aria-expanded', String(!c));
        collapseBtn.title = c ? 'Expand panel' : 'Collapse panel';
        if (save) { try { localStorage.setItem(PANEL_KEY, c ? '1' : '0'); } catch (e) { } }
    };
    let startCollapsed = COARSE;    // phones start with the panel tucked away
    try {
        const savedPanel = localStorage.getItem(PANEL_KEY);
        if (savedPanel !== null) startCollapsed = savedPanel === '1';
    } catch (e) { }
    setCollapsed(startCollapsed, false);
    $('panel-head').addEventListener('click', () => {
        setCollapsed(!uiPanel.classList.contains('collapsed'), true);
    });

    // ---- on-screen arrow pad (touch devices) ----
    // The buttons synthesize ArrowUp/Down/Left/Right on window; the engine's
    // KeyboardMouseSource maps event.code, so walking shares the fly path and
    // the move-speed setting.  Key movement flips CameraControls into fly
    // mode, which mutes two-finger pan/pinch — restore orbit once released.
    const dpadKey = (code, down) => {
        window.dispatchEvent(new KeyboardEvent(down ? 'keydown' : 'keyup', { code }));
        if (down) dpadHeld.add(code); else dpadHeld.delete(code);
        if (!down && dpadHeld.size === 0 && controls._setMode) controls._setMode('orbit');
    };
    document.querySelectorAll('#dpad button').forEach((b) => {
        const code = b.dataset.code;
        b.addEventListener('pointerdown', (e) => {
            e.preventDefault();
            try { b.setPointerCapture(e.pointerId); } catch (err) { }
            dpadKey(code, true);
        });
        const release = () => { if (dpadHeld.has(code)) dpadKey(code, false); };
        b.addEventListener('pointerup', release);
        b.addEventListener('pointercancel', release);
        b.addEventListener('contextmenu', (e) => e.preventDefault());
    });

    $('btn-reset').addEventListener('click', () => {
        try { localStorage.removeItem(LS_KEY); } catch (e) { }
        room.setLocalPosition(0, 0, 0);
        room.setLocalEulerAngles(180, 0, 0);
        room.setLocalScale(1, 1, 1);
        models.forEach((m, i) => {
            m.entity.setLocalPosition((i - (n - 1) / 2) * 2.2, 0, 0);
            m.entity.setLocalEulerAngles(0, 0, 0);
            m.entity.setLocalScale(1, 1, 1);
        });
        applyLayout(DATA.layout);
        refreshGizmo();
    });

    refreshGizmo();
    refreshTransformInputs();
    window.__showroom = { app, camera, controls, models, room };   // debug / tests
    $('loading').style.display = 'none';
    $('ui').style.display = '';
}

main().catch(fail);
