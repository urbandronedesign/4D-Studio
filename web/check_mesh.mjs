// Check of the mesh player (mesh.html) without a GPU job: writes a small animated GLB, serves it with mesh.html on a
// local port, opens the page in headless Edge/Chrome and checks that the mesh loads, that it has its joints and its
// animation, and that the animation really moves the vertices. No dependencies.
//   node check_mesh.mjs [--joints 1024] [--frames 48] [--keep <folder>] [--glb <file.glb>] [--shot <file.png>]
// --joints 1024 is the joint count of ActionMeshV2's skin. --glb checks a real file instead of the synthetic one.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const arg = (name, dflt) => { const k = process.argv.indexOf(`--${name}`); return k > 0 ? process.argv[k + 1] : dflt; };
const JOINTS = Number(arg('joints', 1024)), FRAMES = Number(arg('frames', 48)), FPS = 24;

// ---------- a synthetic skinned GLB: a tube with one joint per ring, a bending wave running along it ----------
function makeGlb(joints, frames) {
  const SEG = 12, R = 0.12, H = 2, step = H / (joints - 1);
  const pos = [], nrm = [], jnt = [], wgt = [], idx = [];
  for (let r = 0; r < joints; r++) for (let s = 0; s < SEG; s++) {
    const a = 2 * Math.PI * s / SEG;
    pos.push(R * Math.cos(a), r * step, R * Math.sin(a)); nrm.push(Math.cos(a), 0, Math.sin(a));
    jnt.push(r, 0, 0, 0); wgt.push(1, 0, 0, 0);
  }
  for (let r = 0; r < joints - 1; r++) for (let s = 0; s < SEG; s++) {
    const a = r * SEG + s, b = r * SEG + (s + 1) % SEG, c = a + SEG, d = b + SEG;
    idx.push(a, c, b, b, c, d);
  }
  // joints are flat (all children of the scene root), each animated in translation: x = wave(y, t)
  const ibm = [], times = [], trans = [];
  for (let r = 0; r < joints; r++) ibm.push(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -r * step, 0, 1);
  for (let f = 0; f < frames; f++) times.push(f / FPS);
  for (let r = 0; r < joints; r++) for (let f = 0; f < frames; f++) {
    const y = r * step;
    trans.push(0.35 * (y / H) * Math.sin(2 * Math.PI * (f / (frames - 1)) + 3 * y), y, 0);
  }
  const chunks = [], views = [], accessors = [];
  let offset = 0;
  const add = (typed, type, comp, extra = {}) => {
    const buf = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
    const pad = (4 - buf.length % 4) % 4;
    chunks.push(buf, Buffer.alloc(pad));
    views.push({ buffer: 0, byteOffset: offset, byteLength: buf.length });
    offset += buf.length + pad;
    const per = { SCALAR: 1, VEC3: 3, VEC4: 4, MAT4: 16 }[type];
    accessors.push({ bufferView: views.length - 1, componentType: comp, count: typed.length / per, type, ...extra });
    return accessors.length - 1;
  };
  const F = 5126, U16 = 5123, U32 = 5125;
  const aPos = add(new Float32Array(pos), 'VEC3', F, { min: [-R, 0, -R], max: [R, H, R] });
  const aNrm = add(new Float32Array(nrm), 'VEC3', F);
  const aJnt = add(new Uint16Array(jnt), 'VEC4', U16);
  const aWgt = add(new Float32Array(wgt), 'VEC4', F);
  const aIdx = add(new Uint32Array(idx), 'SCALAR', U32);
  const aIbm = add(new Float32Array(ibm), 'MAT4', F);
  const aTime = add(new Float32Array(times), 'SCALAR', F, { min: [0], max: [times.at(-1)] });
  const samplers = [], channels = [];
  for (let r = 0; r < joints; r++) {
    const out = add(new Float32Array(trans.slice(r * frames * 3, (r + 1) * frames * 3)), 'VEC3', F);
    samplers.push({ input: aTime, output: out, interpolation: 'LINEAR' });
    channels.push({ sampler: r, target: { node: 1 + r, path: 'translation' } });
  }
  const nodes = [{ name: 'tube', mesh: 0, skin: 0 }];
  for (let r = 0; r < joints; r++) nodes.push({ name: `joint_${r}`, translation: [0, r * step, 0] });
  const json = { asset: { version: '2.0', generator: '4D Studio check_mesh.mjs' }, scene: 0,
    scenes: [{ nodes: nodes.map((_, k) => k) }], nodes,
    meshes: [{ primitives: [{ attributes: { POSITION: aPos, NORMAL: aNrm, JOINTS_0: aJnt, WEIGHTS_0: aWgt }, indices: aIdx }] }],
    skins: [{ joints: nodes.slice(1).map((_, k) => k + 1), inverseBindMatrices: aIbm }],
    animations: [{ name: 'wave', samplers, channels }],
    buffers: [{ byteLength: offset }], bufferViews: views, accessors };
  let jb = Buffer.from(JSON.stringify(json));
  jb = Buffer.concat([jb, Buffer.alloc((4 - jb.length % 4) % 4, 0x20)]);
  const bin = Buffer.concat(chunks);
  const head = Buffer.alloc(12), jh = Buffer.alloc(8), bh = Buffer.alloc(8);
  head.writeUInt32LE(0x46546C67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(12 + 8 + jb.length + 8 + bin.length, 8);
  jh.writeUInt32LE(jb.length, 0); jh.writeUInt32LE(0x4E4F534A, 4);
  bh.writeUInt32LE(bin.length, 0); bh.writeUInt32LE(0x004E4942, 4);
  return Buffer.concat([head, jh, jb, bh, bin]);
}

// ---------- a folder with the GLB, served with mesh.html ----------
const dir = arg('keep') ? path.resolve(arg('keep')) : fs.mkdtempSync(path.join(os.tmpdir(), 'mesh-check-'));
fs.mkdirSync(dir, { recursive: true });
const real = arg('glb');
const glb = real ? fs.readFileSync(real) : makeGlb(JOINTS, FRAMES);
fs.writeFileSync(path.join(dir, 'animated.glb'), glb);
const server = http.createServer((req, res) => {
  const p = new URL(req.url, 'http://x').pathname;
  if (p === '/' || p === '/index.html') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); return fs.createReadStream(path.join(HERE, 'mesh.html')).pipe(res); }
  if (p === '/animated.glb') { res.writeHead(200, { 'Content-Type': 'model/gltf-binary', 'Content-Length': glb.length }); return res.end(glb); }
  if (p === '/models.json' && !real) { res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify({ title: 'Synthetic tube', mesh: { frames: FRAMES, fps: FPS, bytes: glb.length } })); }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;

// ---------- headless browser over the DevTools protocol (as check_player.mjs) ----------
const exe = ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((b) => fs.existsSync(b));
if (!exe) { console.error('no Edge or Chrome found'); process.exit(2); }
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'mesh-check-profile-'));
const port = 9334;
try { await fetch(`http://127.0.0.1:${port}/json/version`); console.error(`port ${port} already in use (stale browser?)`); process.exit(2); } catch { /* free */ }
const proc = spawn(exe, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--window-size=1280,800',
  '--use-angle=d3d11', '--ignore-gpu-blocklist', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const problems = [];
let code = 1;
try {
  let targets;
  for (let i = 0; i < 50 && !targets; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); } }
  const ws = new WebSocket(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r, { once: true }));
  let id = 0; const pending = new Map();
  const send = (method, params = {}) => new Promise((resolve) => { pending.set(++id, resolve); ws.send(JSON.stringify({ id, method, params })); });
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); return; }
    if (m.method === 'Runtime.exceptionThrown') problems.push(`exception: ${m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text}`);
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') problems.push(`console.error: ${m.params.args.map((a) => a.value ?? a.description).join(' ')}`);
  });
  const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.value;
  await send('Runtime.enable');
  await send('Page.navigate', { url });
  let st = null;
  for (let i = 0; i < 150; i++) { await sleep(200); st = await evaluate('JSON.stringify(window.__mesh ?? null)'); st = st ? JSON.parse(st) : null; if (st?.ready || st?.error) break; }
  if (!st?.ready) problems.push(`the mesh did not load: ${st?.error ?? 'timeout after 30 s'}`);
  else {
    console.log(`loaded: ${st.vertices} vertices, ${st.triangles} triangles, ${st.joints} joints, ${st.clips} animation(s), ${st.duration.toFixed(3)} s, ${st.frames} frames`);
    if (!real) {
      if (st.joints !== JOINTS) problems.push(`expected ${JOINTS} joints, the player has ${st.joints}`);
      if (Math.abs(st.duration - (FRAMES - 1) / FPS) > 1e-3) problems.push(`expected ${(FRAMES - 1) / FPS} s, the player has ${st.duration}`);
    }
    if (st.clips < 1) problems.push('no animation in the file');
    const t1 = await evaluate('window.__mesh.time'); await sleep(1200); const t2 = await evaluate('window.__mesh.time');
    if (!(t2 !== t1)) problems.push(`the clock does not advance while playing (${t1} -> ${t2})`);
    // the picture must change between two moments of the animation: compare two screenshots, paused
    const shotAt = async (frac) => {
      await evaluate(`(() => { const s = document.getElementById('seek'); s.value = ${frac * 1000}; s.dispatchEvent(new Event('input')); })()`);
      await sleep(600);
      return (await send('Page.captureScreenshot', { format: 'png' })).data;
    };
    const a = await shotAt(0.1), b = await shotAt(0.6);
    if (a === b) problems.push('the picture is the same at 10 % and 60 % of the animation: the mesh does not move');
    if (arg('shot')) { fs.writeFileSync(arg('shot'), Buffer.from(b, 'base64')); console.log(`screenshot: ${arg('shot')}`); }
  }
  ws.close();
  code = problems.length ? 1 : 0;
} finally {
  if (process.platform === 'win32') spawn('taskkill', ['/pid', String(proc.pid), '/T', '/F'], { stdio: 'ignore' }); else proc.kill();
  server.close();
  if (!arg('keep')) fs.rmSync(dir, { recursive: true, force: true });
}
for (const p of problems) console.log(`PROBLEM: ${p}`);
console.log(problems.length ? `FAILED (${problems.length})` : `OK: mesh.html plays ${real ?? `a ${JOINTS}-joint skinned mesh over ${FRAMES} frames`}`);
process.exit(code);
