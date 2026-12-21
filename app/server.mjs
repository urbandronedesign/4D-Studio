// 4D app server: upload a video, turn it into a streamable 4D Gaussian model, play it. No dependencies.
//   node server.mjs [port=7870] [host=127.0.0.1]
// Jobs run one at a time in a Docker container and are kept in <FDA_DATA>/app/jobs.json. Each job names its pipeline:
// 4DAnyone (one person: pipeline.sh in the fdanyone service, the default), 4DAnything (any single object:
// pipeline_a4d.sh in the a4d service, optional) or ActionMeshV2 (any subject as an animated mesh: pipeline_amv2.sh in
// the amv2 service, optional). See README.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');                         // repository root
// FDA_DATA (the host folder mounted at /app/data in the container) comes from the environment or docker/.env
const fromEnvFile = (key) => {
  try { return fs.readFileSync(path.join(ROOT, 'docker', '.env'), 'utf8').match(new RegExp(`^\\s*${key}\\s*=\\s*(.+?)\\s*$`, 'm'))?.[1]; }
  catch { return undefined; }
};
const DATA_ROOT = process.env.FDA_DATA ?? fromEnvFile('FDA_DATA');
if (!DATA_ROOT) { console.error('FDA_DATA is not set: run setup.ps1 or create docker/.env (see docker/.env.example)'); process.exit(1); }
const DATA = path.resolve(DATA_ROOT);
const MODELS_ROOT = process.env.FDA_MODELS ?? fromEnvFile('FDA_MODELS');     // only to tell whether 4DAnything is installed
const WEB = path.join(ROOT, 'web');
const DOCKER = path.join(ROOT, 'docker');
const UPLOADS = path.join(DATA, 'source', 'uploads');
const ASSETS = path.join(DATA, 'source', 'assets');             // meshes given to ActionMeshV2 to animate
const STATE = path.join(DATA, 'app', 'jobs.json');
const [portArg = '7870', host = '127.0.0.1'] = process.argv.slice(2);

const PRESETS = {
  fast: { label: 'Fast', views: 12, vpl: 6, pitches: '[0,30]', steps: 20000, minutes: 45, weights: [0.3, 0.65] },
  best: { label: 'Best', views: 48, vpl: 16, pitches: '[-10,15,35]', steps: 100000, minutes: 190, weights: [0.24, 0.73] },
};
// 4DAnything reconstructs the whole clip (or the trimmed part) in one forward pass, from exactly `frames` frames spread
// evenly over it. GPU memory grows with the frame count: measured on an RTX 6000 Ada, 24 frames of a small object took
// 21 GB and 11 min; 31 frames of a large one 27 min. 4DAnything's README gives about 24 GB for 32 frames and 48 GB for
// 50. Max (48 frames) is offered only on a GPU with that much memory free (gb).
const A4D_PRESETS = {
  fast: { label: 'Fast', frames: 24, minutes: 12, weights: [0.18, 0.8] },
  best: { label: 'Best', frames: 32, minutes: 25, weights: [0.18, 0.8] },
  max: { label: 'Max', frames: 48, minutes: 45, weights: [0.12, 0.86], gb: 44 },
};
// ActionMeshV2 follows every `stride`-th frame of the clip (or of the trimmed part), up to `maxFrames`, 16 at a time,
// so its time grows with the frame count. Measured on an RTX 6000 Ada (2026-12-21, its 91-frame alien example): 88 s
// in all, of which masks 19 s, the mesh from the first frame 11 s and the motion 0.43 s per frame; 18.8 GB of GPU
// memory at most. The first job also copies the weights to the cache volume (+1.8 min).
const AMV2_PRESETS = {
  fast: { label: 'Fast', stride: 2, maxFrames: 150, minutes: 2, weights: [0.25, 0.7] },
  best: { label: 'Best', stride: 1, maxFrames: 300, minutes: 3, weights: [0.25, 0.7] },
};
// The same model's other output: coloured 3D Gaussians, decoded again at every frame (about 260k per frame, 15 MB),
// so fewer frames are kept.
const AMV2_GS_PRESETS = {
  fast: { label: 'Fast', stride: 2, maxFrames: 60, minutes: 3, weights: [0.2, 0.75] },
  best: { label: 'Best', stride: 1, maxFrames: 150, minutes: 6, weights: [0.2, 0.75] },
};
// Presets that need a large GPU: available when the card has `gb` GB in total; usable now when that much is free.
function presetStatus(p) {
  if (!p.gb) return { available: true, reason: null };
  const g = gpuMemory();
  if (!g) return { available: false, reason: 'No NVIDIA GPU found (nvidia-smi).' };
  const total = g.totalMB / 1024, free = (g.totalMB - g.usedMB) / 1024;
  if (total < p.gb + 2) return { available: false, reason: `Needs a GPU with about ${p.gb} GB of memory (this one has ${Math.round(total)} GB).` };
  if (free < p.gb && !active) return { available: false, busy: true,
    reason: `Needs about ${p.gb} GB of free GPU memory; ${Math.round(free)} GB are free. Close the program holding the rest (ComfyUI keeps models loaded).` };
  return { available: true, reason: null };
}
// service = the docker compose service (also the container name prefix); model = the file that marks a finished job.
const PIPELINES = {
  '4danyone': { label: '4DAnyone', what: 'One person, whole body', service: 'fdanyone', profile: null, script: 'pipeline.sh',
    model: 'model_sh3.s4d', presets: PRESETS, steps: ['Tracking', 'Views', '4D fit', 'Packaging'] },
  '4danything': { label: '4DAnything', what: 'Any single object · experimental', service: 'a4d', profile: '4danything',
    script: 'pipeline_a4d.sh', model: 'model_sh0.s4d', presets: A4D_PRESETS, steps: ['Object', 'Cameras', '4D', 'Packaging'] },
  'actionmeshv2': { label: 'ActionMeshV2', what: 'Any subject, as an animated mesh · experimental', service: 'amv2', profile: 'actionmeshv2',
    script: 'pipeline_amv2.sh', model: 'animated.glb', presets: AMV2_PRESETS, steps: ['Frames', 'Subject', 'Motion', 'Packaging'] },
  'actionmeshv2-gs': { label: 'ActionMeshV2 · Gaussians', what: 'Any subject, as coloured Gaussians · experimental', service: 'amv2',
    profile: 'actionmeshv2', script: 'pipeline_amv2.sh', model: 'frames.json', presets: AMV2_GS_PRESETS, representation: 'gaussians',
    steps: ['Frames', 'Subject', 'Motion', 'Packaging'] },
};
const DEFAULT_PIPELINE = '4danyone';
const pipelineOf = (j) => PIPELINES[j.pipeline] ?? PIPELINES[DEFAULT_PIPELINE];
const presetOf = (j) => pipelineOf(j).presets[j.preset] ?? pipelineOf(j).presets.fast;
// 4DAnything and ActionMeshV2 are optional: each is usable once its image is built and its weights are downloaded
// (setup.ps1 -With4DAnything, -WithActionMeshV2). `weights` are files under the models folder that mark a finished download.
const OPTIONAL = {
  '4danything': { image: '4danything:latest', flag: '-With4DAnything',
    weights: ['4danything/checkpoints/4danything/decoder.pt', '4danything/checkpoints/sam3d_objscale/pipeline.yaml'] },
  'actionmeshv2': { image: 'actionmeshv2:latest', flag: '-WithActionMeshV2', weights: ['actionmeshv2/.mesh-ready'] },
  'actionmeshv2-gs': { image: 'actionmeshv2:latest', flag: '-WithActionMeshV2', weights: ['actionmeshv2/.gaussians-ready'] },
};
// The image check runs in the background (docker can take seconds to answer, or hang when Docker Desktop is stopped);
// callers get the last known answer.
const imageState = {};
function checkImage(image) {
  const s = imageState[image] ??= { image: null, docker: true, checking: false, t: 0 };
  if (s.checking || Date.now() - s.t < 30000) return s;
  s.checking = true;
  const p = spawn('docker', ['image', 'inspect', '-f', '{{.Id}}', image], { windowsHide: true });
  let err = '';
  p.stderr.on('data', (d) => { err += d; });
  const done = (code) => {
    if (!s.checking) return;
    Object.assign(s, { image: code === 0, checking: false, t: Date.now(),
      docker: !/error during connect|Cannot connect to the Docker daemon|dockerDesktopLinuxEngine/.test(err) });
  };
  p.on('error', () => done(-1));
  p.on('close', done);
  setTimeout(() => { if (s.checking) { p.kill(); done(-1); } }, 15000);
  return s;
}
function pipelineStatus(id) {
  const opt = OPTIONAL[id];
  if (!opt) return { available: true, reason: null };
  const s = checkImage(opt.image), label = PIPELINES[id].label;
  const weights = Boolean(MODELS_ROOT) && opt.weights.every((f) => fs.existsSync(path.join(path.resolve(MODELS_ROOT), f)));
  if (weights && s.image) return { available: true, reason: null };
  if (weights && s.image === null) return { available: false, reason: `Checking the ${label} install…` };
  if (weights && !s.docker) return { available: false, reason: 'Docker Desktop is not running.' };
  const missing = [s.image === false && 'image not built', !weights && 'weights missing'].filter(Boolean).join(', ');
  return { available: false, reason: `Not installed on this computer: run  .\\setup.ps1 ${opt.flag}  (${missing}).` };
}
function pipelinesInfo() {
  return Object.fromEntries(Object.entries(PIPELINES).map(([id, p]) => [id, { label: p.label, what: p.what, steps: p.steps,
    presets: Object.fromEntries(Object.entries(p.presets).map(([k, v]) => [k, { ...v, ...presetStatus(v) }])),
    default: id === DEFAULT_PIPELINE, ...pipelineStatus(id) }]));
}

// ---------- job state ----------------------------------------------------------------------------------
fs.mkdirSync(UPLOADS, { recursive: true });
fs.mkdirSync(path.dirname(STATE), { recursive: true });
let jobs = fs.existsSync(STATE) ? JSON.parse(fs.readFileSync(STATE, 'utf8')) : [];
const save = () => fs.writeFileSync(STATE, JSON.stringify(jobs, null, 1));
const READONLY = process.env.FDA_READONLY === '1';   // test instance: never starts, stops or saves jobs
// Jobs run in detached containers that write their own log, so the app can restart without touching them.
// On start-up a running job is re-adopted if its container still exists; otherwise its outcome is read from disk.
const container = (j) => `${pipelineOf(j).service}-${j.run}`;
function containerState(j) {
  const r = spawnSync('docker', ['inspect', '-f', '{{.State.Status}} {{.State.ExitCode}}', container(j)], { encoding: 'utf8', windowsHide: true });
  if (r.status !== 0) return null;                       // no such container
  const [status, code] = r.stdout.trim().split(' ');
  return { status, code: Number(code) };
}
const modelReady = (j) => {
  const f = path.join(DATA, 'web', j.run, pipelineOf(j).model);
  return fs.existsSync(f) && (!j.started || fs.statSync(f).mtimeMs >= Date.parse(j.started) - 60000);
};
let pendingAdopt = READONLY ? [] : jobs.filter((j) => j.status === 'running');
if (!READONLY) save();

const slug = (s) => s.toLowerCase().replace(/\.[^.]+$/, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 24) || 'clip';
const newId = () => Math.random().toString(36).slice(2, 6);
const logOf = (j) => path.join(DATA, `${j.run}.log`);
const now = () => new Date().toISOString();

// ---------- progress from the logs -------------------------------------------------------------------------
function tailText(file, bytes = 65536) {
  try {
    const fd = fs.openSync(file, 'r'), size = fs.fstatSync(fd).size, len = Math.min(bytes, size);
    const buf = Buffer.alloc(len); fs.readSync(fd, buf, 0, len, size - len); fs.closeSync(fd);
    return buf.toString('utf8');
  } catch { return ''; }
}
// Stages shown in the UI: 0 queued, 1 body tracking, 2 views, 3 4D fit, 4 packaging, 5 ready.
function progress(j) {
  const service = pipelineOf(j).service;
  const r = service === 'a4d' ? progressA4d(j) : service === 'amv2' ? progressAmv2(j) : progressRaw(j);
  const step = j.status === 'done' ? 5 : j.status === 'queued' ? 0
    : /Packaging/.test(r.stage) ? 4 : /Fitting|4D fit|Reconstructing|Animating|Generating the mesh/.test(r.stage) ? 3
    : /Generating|depth and cameras|Masking/.test(r.stage) ? 2 : 1;
  if (pipelineOf(j).representation === 'gaussians') r.stage = String(r.stage).replace('the mesh', 'the Gaussians');
  return { ...r, step };
}
// ActionMeshV2: frames, subject masks ([masks] k/n), then video_to_4d.py: its motion model prints a progress bar
// ("Motion diffusion:  45%"), and each of its stages one line when it ends.
function progressAmv2(j) {
  const [wMask, wAnim] = presetOf(j).weights;
  if (j.status === 'done') return { pct: 100, stage: 'Ready' };
  if (j.status === 'queued') return { pct: 0, stage: j.note ?? 'Waiting for the GPU' };
  if (j.status !== 'running') return { pct: j.pct ?? 0, stage: j.error ?? j.status };
  const log = tailText(logOf(j)).replace(/\x1b\[[0-9;]*m/g, '');
  const last = (re) => [...log.split(/[\r\n]/).join('\n').matchAll(re)].pop();
  if (/START web export/.test(log)) return { pct: 99, stage: 'Packaging for the web' };
  if (/START actionmeshv2/.test(log)) {
    const m = last(/Motion diffusion:\s+(\d+)%/g);
    if (/\[ActionMeshV2\] Node sequence generation/.test(log)) return { pct: Math.round(100 * (wMask + wAnim * 0.95)), stage: 'Animating the mesh · saving' };
    if (m) return { pct: Math.round(100 * (wMask + wAnim * (0.35 + 0.6 * Number(m[1]) / 100))), stage: `Animating the mesh · ${m[1]}%` };
    if (/\[ActionMeshV2\] (Reference generated|Factorization)/.test(log)) return { pct: Math.round(100 * (wMask + wAnim * 0.3)), stage: 'Animating the mesh' };
    // the first job copies about 19 GB of weights to the cache volume (see pipeline_amv2.sh); every job then loads them
    if (!/\[ActionMeshV2\] (Video|\{Video|First frame for the mesh)/.test(log)) return { pct: Math.round(100 * (wMask + wAnim * 0.1)),
      stage: /copying .* to the weights cache/.test(log) && !/\[ActionMeshV2\]/.test(log) ? 'Animating the mesh · copying the models (first run only)' : 'Animating the mesh · loading the models' };
    return { pct: Math.round(100 * (wMask + wAnim * 0.25)), stage: j.asset ? 'Animating the mesh' : 'Generating the mesh from the first frame' };
  }
  const k = last(/\[masks\] (\d+)\/(\d+)/g);
  if (k) return { pct: Math.round(100 * wMask * (0.2 + 0.8 * Number(k[1]) / Number(k[2]))), stage: 'Masking the subject' };
  if (/START masks/.test(log)) return { pct: Math.round(100 * wMask * 0.15), stage: 'Masking the subject' };
  return { pct: 1, stage: 'Extracting the frames' };
}
// 4DAnything: precompute (object masks, then depth and cameras), one reconstruction pass, export. Read from the log
// lines its scripts print ([precompute] …, [4danything] …) and the pipeline's own START lines.
function progressA4d(j) {
  const [wPre, wRec] = presetOf(j).weights;
  if (j.status === 'done') return { pct: 100, stage: 'Ready' };
  if (j.status === 'queued') return { pct: 0, stage: j.note ?? 'Waiting for the GPU' };
  if (j.status !== 'running') return { pct: j.pct ?? 0, stage: j.error ?? j.status };
  const log = tailText(logOf(j)).replace(/\x1b\[[0-9;]*m/g, '');
  if (/START web export/.test(log)) return { pct: 99, stage: 'Packaging for the web' };
  if (/\[4danything\] done/.test(log)) return { pct: Math.round(100 * (wPre + wRec)), stage: 'Reconstructing in 4D · saving' };
  if (/START 4danything/.test(log)) return { pct: Math.round(100 * (wPre + wRec * 0.3)), stage: 'Reconstructing in 4D' };
  if (/\[precompute\] masks/.test(log)) return { pct: Math.round(100 * wPre * 0.6), stage: 'Estimating depth and cameras' };
  if (/START precompute|\[precompute\]/.test(log)) return { pct: Math.round(100 * wPre * 0.2), stage: 'Finding the object' };
  return { pct: 1, stage: 'Starting' };
}
function progressRaw(j) {
  const p = presetOf(j), [wViews, wFit] = p.weights;
  if (j.status === 'done') return { pct: 100, stage: 'Ready' };
  if (j.status === 'queued') return { pct: 0, stage: j.note ?? 'Waiting for the GPU' };
  if (j.status !== 'running') return { pct: j.pct ?? 0, stage: j.error ?? j.status };
  const log = tailText(logOf(j)).replace(/\x1b\[[0-9;]*m/g, '');
  // stages are also read from files on disk, so progress survives a log that stopped updating
  const newer = (f) => { try { return fs.statSync(f).mtimeMs >= Date.parse(j.started ?? 0) - 60000; } catch { return false; } };
  if (/START web export/.test(log) || newer(path.join(DATA, 'web', j.run))) return { pct: 99, stage: 'Packaging for the web' };
  if (/START 4DGS fit/.test(log) || newer(path.join(DATA, '4dgs', j.run, 'train.jsonl'))) {
    let step = 0;
    const jl = tailText(path.join(DATA, '4dgs', j.run, 'train.jsonl'), 4096).trim().split('\n').pop();
    try { step = JSON.parse(jl).step ?? 0; } catch { /* not started */ }
    const f = Math.min(1, step / p.steps);
    return { pct: Math.round(100 * (wViews + wFit * f)), stage: step ? `Fitting 4D Gaussians · ${Math.round(f * 100)}%` : 'Preparing the 4D fit' };
  }
  const m = [...log.split(/[\r\n]/).join('\n').matchAll(/Generate (\d+) target views:\s+(\d+)%/g)].pop();
  if (m) return { pct: Math.round(100 * wViews * (0.15 + 0.85 * Number(m[2]) / 100)), stage: `Generating ${m[1]} views · ${m[2]}%` };
  return { pct: 1, stage: 'Tracking the body' };
}
// ---------- failure diagnosis ------------------------------------------------------------------------------
// The server writes a marker line into the job log before every attempt, so a retried job is diagnosed from its last attempt only.
const MARK = '##### 4D Studio:';
const appendLog = (j, text) => { try { fs.appendFileSync(logOf(j), `\n${MARK} ${text}\n`); } catch { /* data folder unavailable */ } };
// Log text as a person would read it: no colour codes, and progress bars (\r updates) reduced to their last state.
function cleanLines(file, bytes = 1 << 20) {
  let text = tailText(file, bytes);
  try { if (fs.statSync(file).size > bytes) text = text.slice(text.indexOf('\n') + 1); } catch { /* no log */ }
  return text.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '').split('\n')
    .map((l) => l.split('\r').filter((s) => s.trim()).pop() ?? '').filter((l) => l.trim());
}
function attemptLines(j) {
  const lines = cleanLines(logOf(j));
  const k = lines.findLastIndex((l) => l.startsWith(`${MARK} attempt`));
  return k >= 0 ? lines.slice(k + 1) : lines;
}
// Exceptions that only wrap the real error (a worker process failing inside the pipeline).
const WRAPPER = /^(subprocess\.)?CalledProcessError\b|^SystemExit\b|^KeyboardInterrupt\b/;
// Known failures and what to do about them, matched against the whole attempt log.
const HINTS = [
  [/No valid frames for input framing analysis/,
    'The body tracker could not match a person to the foreground mask in any frame. The tracker keeps the largest person it detects, so other people in the clip (even small, in the background) are usually the cause; a figure that is not recognised as a person (very non-human proportions) is the other. Use a clip with a single person or humanoid and nobody else in frame.'],
  [/GVHMR tracker produced no usable person track/,
    'No person was detected in the clip, so the whole frame was used as the person box. Make sure one person or humanoid is clearly visible, whole body in frame.'],
  [/timestamps contain a gap/,
    'The video has an uneven frame rate (common for generated, edited or screen-recorded clips). Re-encode it to a constant frame rate and upload it again, for example:  ffmpeg -i in.mp4 -vf fps=30 -c:v libx264 -crf 16 out.mp4'],
  [/(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory)[\s\S]*FAILED during: (Reconstructing in 4D|Finding the object)/,
    'The GPU ran out of memory. 4DAnything needs more memory with more frames and with larger objects: close other programs using the GPU (ComfyUI keeps models loaded) and Retry, or start the clip again with a lower quality (Production uses 32 frames, Preview 24).'],
  [/(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory)[\s\S]*FAILED during: (Animating the mesh|Masking the subject)/,
    'The GPU ran out of memory. Close other programs using the GPU (ComfyUI keeps models loaded, even after its window is closed) and Retry. A shorter part of the clip, or Preview, also needs less.'],
  [/CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory/,
    'The GPU ran out of memory. Another program is probably using it (for example ComfyUI keeps models loaded): unload or close it and Retry. The view stage needs about 24-30 GB.'],
  [/at least 4\.1 s is needed/, 'The clip is too short: 4DAnyone needs 121 frames, which is at least 4.1 s at 30 fps.'],
  [/could not start Docker|error during connect|dockerDesktopLinuxEngine|Cannot connect to the Docker daemon/,
    'Docker Desktop is not running. Start it, wait until it says the engine is running, then Retry.'],
  [/no GPU visible|CUDA driver version is insufficient|Found no NVIDIA driver|torch\.cuda\.is_available\(\) is False/,
    'The container cannot see the GPU. Restart Docker Desktop; if that does not help, update the NVIDIA driver.'],
  [/No space left on device/, 'The disk holding the data folder (or Docker\'s disk image) is full. Free some space and Retry.'],
  [/SMPLX_NEUTRAL|body_models.*No such file/, 'The SMPL-X body model is missing. Run  .\\setup.ps1 -SmplxZip <path to models_smplx_v1_1.zip>  and Retry.'],
  // 4DAnything
  [/GatedRepoError|Access to model .* is restricted|401 Client Error|Cannot access gated repo|User Access Token .* is expired/,
    '4DAnything needs two gated Hugging Face models (facebook/sam-3d-objects, facebook/VGGT-Omega). Accept their terms on huggingface.co with the account of your token, check that the token has not expired (huggingface.co/settings/tokens), then run  .\\setup.ps1 -With4DAnything  again.'],
  [/checkpoints\/(4danything|sam3d_objscale)\/.*(No such file|not found)|No such file or directory: 'checkpoints/,
    'The 4DAnything weights are missing. Run  .\\setup.ps1 -With4DAnything  and Retry.'],
  [/no such service: a4d|pull access denied for 4danything|4danything:latest.*not found|No such image: 4danything/,
    'The 4DAnything image is not built. Run  .\\setup.ps1 -With4DAnything  and Retry.'],
  [/no object found|empty mask|No object detected|masks are empty/i,
    '4DAnything found no object to follow. Name it in the Object field (for example "dog"), or use a clip where one object stands out clearly.'],
  [/clip is too short for 4DAnything/, 'The clip has too few frames: 4DAnything needs at least 8.'],
  // ActionMeshV2
  [/no such service: amv2|pull access denied for actionmeshv2|actionmeshv2:latest.*not found|No such image: actionmeshv2/,
    'The ActionMeshV2 image is not built. Run  .\\setup.ps1 -WithActionMeshV2  and Retry.'],
  [/clip is too short for ActionMeshV2/, 'The clip has too few frames: ActionMeshV2 needs at least 16 (32 in the source clip with Preview, which keeps one frame in two).'],
  [/no subject found in frame|a frame has an empty alpha mask|mask covers the whole of frame/,
    'The subject could not be cut out of its background in at least one frame. Use a clip where one subject stands out clearly and stays in frame, against a plain background if possible.'],
  [/not a 3D Gaussian splatting PLY|cannot load .*\.(glb|obj)|no such file: .*source\/assets/i,
    'The mesh given with the clip could not be read. Use a GLB or OBJ file, Y up, posed as the first frame of the part of the clip that is used.'],
];
function diagnose(j, exitCode = j.exitCode) {
  const lines = attemptLines(j);
  const tracebacks = [];
  for (let i = 0; i < lines.length; i++) {
    if (!/^Traceback \(most recent call last\):/.test(lines[i])) continue;
    let k = i + 1;
    while (k < lines.length && /^\s/.test(lines[k])) k++;   // frames are indented; the exception line is not
    tracebacks.push({ text: lines.slice(i, k + 1).join('\n'), exception: (lines[k] ?? '').trim() });
    i = k;
  }
  const errorLine = [...lines].reverse().find((l) => /^(error|fatal)\b|^\w+(Error|Exception)\b.*:|CUDA out of memory/i.test(l.trim()));
  const root = tracebacks.find((t) => !WRAPPER.test(t.exception)) ?? tracebacks.at(-1);
  let summary = root?.exception || errorLine?.trim() || j.error || lines.at(-1)?.trim() || 'failed (empty log)';
  if (exitCode === 137 && !root) summary = 'The process was killed (exit code 137), usually because the computer ran out of memory.';
  const all = lines.join('\n');
  const hint = HINTS.filter(([re]) => re.test(all) || re.test(summary)).map(([, h]) => h)[0]
    ?? (exitCode === 137 ? 'Out of system RAM: close other programs, or raise the WSL memory limit in %UserProfile%\\.wslconfig.' : null);
  const failed = [...lines].reverse().find((l) => /^FAILED during: /.test(l))?.replace(/^FAILED during: /, '');
  const started = [...lines].reverse().find((l) => / START /.test(l)) ?? '';
  const stage = failed ?? (/web export/.test(started) ? 'Packaging for the web' : /4DGS fit/.test(started) ? '4D fit'
    : /START 4danything/.test(started) ? 'Reconstructing in 4D' : /START precompute/.test(started) ? 'Finding the object'
    : /START actionmeshv2/.test(started) ? 'Animating the mesh' : /START masks/.test(started) ? 'Masking the subject'
    : /Generate \d+ target views/.test(all) ? 'Generating views' : /START inference/.test(started) ? 'Tracking the body'
    : lines.length ? 'Checking the video' : 'Starting');
  return { summary: summary.slice(0, 600), stage, hint, exitCode: exitCode ?? null,
    traceback: tracebacks.map((t) => t.text).join('\n\n'), errorLine: errorLine?.trim() ?? null };
}
// A running job whose log and training file have not changed for a while is probably starved or hung.
function idleMinutes(j) {
  const t = [logOf(j), path.join(DATA, '4dgs', j.run, 'train.jsonl')].map((f) => { try { return fs.statSync(f).mtimeMs; } catch { return 0; } });
  const last = Math.max(...t, Date.parse(j.started ?? 0) || 0);
  return last ? (Date.now() - last) / 60000 : 0;
}
const STALL_MIN = 15;
// GPU memory, to warn when another program (e.g. ComfyUI) holds it. Cached: nvidia-smi takes ~100 ms.
let gpuCache = { t: 0, v: null };
function gpuMemory() {
  if (Date.now() - gpuCache.t < 10000) return gpuCache.v;
  let v = null;
  const r = spawnSync('nvidia-smi', ['--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
    { encoding: 'utf8', windowsHide: true, timeout: 4000 });
  if (r.status === 0) {
    const [usedMB, totalMB, util] = r.stdout.trim().split('\n')[0].split(',').map((s) => Number(s.trim()));
    if (totalMB) v = { usedMB, totalMB, util };
  }
  gpuCache = { t: Date.now(), v };
  return v;
}

// ---------- runner (one job at a time) ---------------------------------------------------------------------
let active = null;   // { job }
function gzipModels(run) {
  const dir = path.join(DATA, 'web', run);
  for (const f of fs.readdirSync(dir).filter((f) => f.endsWith('.s4d'))) {
    const src = path.join(dir, f);
    fs.writeFileSync(src + '.gz', zlib.gzipSync(fs.readFileSync(src), { level: 9 }));
  }
}
function pump() {
  if (active || READONLY) return;
  const j = jobs.find((x) => x.status === 'queued');
  if (!j) return;
  const p = presetOf(j), pl = pipelineOf(j);
  j.status = 'running'; j.started = now(); delete j.note; clearFailure(j); save();
  spawnSync('docker', ['rm', '-f', container(j)], { windowsHide: true });           // leftover from an earlier attempt
  const src = j.src ?? `data/source/uploads/${j.file}`;
  appendLog(j, `attempt started ${j.started} · ${pl.label} · preset ${j.preset} · ${src}${j.trim ? ` · ${j.trim[0]}-${j.trim[1]} s` : ''}`);
  const q = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
  // run a private copy: bash reads scripts lazily, so editing a pipeline script must not affect a running job
  const trim = j.trim ? `TRIM_IN=${Number(j.trim[0])} TRIM_OUT=${Number(j.trim[1])} ` : '';
  const run = pl.service === 'a4d'
    ? `${trim}bash /tmp/pipeline.sh ${q(src)} ${q(j.run)} ${p.frames} ${q(j.prompt ?? '')}`
    : pl.service === 'amv2'
    ? `${trim}bash /tmp/pipeline.sh ${q(src)} ${q(j.run)} ${p.stride} ${p.maxFrames} ${q(j.asset ? `data/source/assets/${j.asset}` : '')} ${pl.representation ?? 'mesh'}`
    : `${trim}bash /tmp/pipeline.sh ${q(src)} ${q(j.run)} ${p.vpl} ${q(p.pitches)} ${p.steps}`;
  const cmd = `cp /app/appsrc/${pl.script} /tmp/pipeline.sh && ${run} >> ${q(`/app/data/${j.run}.log`)} 2>&1`;
  const args = ['compose', ...(pl.profile ? ['--profile', pl.profile] : []), 'run', '-d', '-T', '--name', container(j),
    '-v', `${WEB.replace(/\\/g, '/')}:/app/web:ro`, '-v', `${HERE.replace(/\\/g, '/')}:/app/appsrc:ro`,
    pl.service, 'bash', '-c', cmd];
  const r = spawnSync('docker', args, { cwd: DOCKER, encoding: 'utf8', windowsHide: true });
  if (r.status !== 0) {
    const out = (r.stderr || r.stdout || String(r.error ?? '')).trim();
    appendLog(j, `could not start Docker (exit ${r.status}):\n${out}`);
    j.status = 'failed'; j.error = `could not start Docker: ${out.split('\n').pop()}`; j.errorStage = 'Starting'; j.failedAt = now(); save(); return;
  }
  active = { job: j };
}
function clearFailure(j) { for (const k of ['error', 'errorStage', 'errorHint', 'exitCode', 'failedAt']) delete j[k]; }
// Called every few seconds: notice when the active container has finished (or vanished) and record the outcome.
function watch() {
  for (const j of pendingAdopt.splice(0)) {             // jobs that were running when the app (re)started
    if (!active && containerState(j)?.status === 'running') active = { job: j };
    else if (!containerState(j)) finish(j, modelReady(j) ? 0 : 1);
    else finish(j, containerState(j).code);
  }
  if (!active) return pump();
  const j = active.job, st = containerState(j);
  if (st?.status === 'running' || st?.status === 'created') return;
  finish(j, st ? st.code : (modelReady(j) ? 0 : 1));
}
function finish(j, code) {
  if (active?.job === j) active = null;
  spawnSync('docker', ['rm', '-f', container(j)], { windowsHide: true });
  if (j.status === 'cancelled') { save(); return pump(); }
  if (code === 0 && modelReady(j)) {
    try { gzipModels(j.run); j.status = 'done'; j.finished = now(); }
    catch (e) { j.status = 'failed'; j.error = `export: ${e.message}`; j.errorStage = 'Packaging for the web'; j.failedAt = now(); }
  } else {
    appendLog(j, `container exited with code ${code}`);
    const d = diagnose(j, code);
    j.pct = progress({ ...j, status: 'running' }).pct; j.status = 'failed';
    Object.assign(j, { error: d.summary, errorStage: d.stage, errorHint: d.hint ?? undefined, exitCode: code, failedAt: now() });
    console.error(`[${j.run}] failed during ${d.stage} (exit ${code}): ${d.summary}`);
  }
  save(); pump();
}
if (!READONLY) setInterval(watch, 4000);
// Jobs that failed before failures were diagnosed: replace the old last-error-line message with the root cause.
if (!READONLY) {
  for (const j of jobs.filter((x) => x.status === 'failed' && !x.errorStage && fs.existsSync(logOf(x)))) {
    const d = diagnose(j);
    Object.assign(j, { error: d.summary, errorStage: d.stage, errorHint: d.hint ?? undefined });
  }
  save();
}

// Background: gzip any model that has no .gz yet (models exported outside the app), one at a time.
async function precompress() {
  const root = path.join(DATA, 'web');
  if (!fs.existsSync(root)) return;
  for (const d of fs.readdirSync(root, { withFileTypes: true }).filter((x) => x.isDirectory())) {
    for (const f of fs.readdirSync(path.join(root, d.name)).filter((x) => x.endsWith('.s4d'))) {
      const src = path.join(root, d.name, f);
      if (fs.existsSync(src + '.gz')) continue;
      const data = await fs.promises.readFile(src);
      const gz = await new Promise((ok, fail) => zlib.gzip(data, { level: 9 }, (e, r) => (e ? fail(e) : ok(r))));
      await fs.promises.writeFile(src + '.gz.tmp', gz);
      await fs.promises.rename(src + '.gz.tmp', src + '.gz');
    }
  }
}

// Finished runs made outside the app (e.g. full48b) also show up in the library.
function library() {
  const known = new Set(jobs.map((j) => j.run));
  const dir = path.join(DATA, 'web');
  const extra = fs.existsSync(dir) ? fs.readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && !known.has(d.name) && fs.readdirSync(path.join(dir, d.name)).some((f) => f.endsWith('.s4d') || f === 'animated.glb' || f === 'frames.json'))
    .map((d) => ({ id: d.name, run: d.name, status: 'done', preset: 'best', external: true,
      example: d.name.startsWith('ex-'), name: d.name.replace(/^ex-/, ''),
      finished: fs.statSync(path.join(dir, d.name)).mtime.toISOString() })) : [];
  const videoOf = (j) => j.src ? `/media/${j.src.split('/').slice(-2).map(encodeURIComponent).join('/')}`
    : j.file ? `/media/uploads/${encodeURIComponent(j.file)}` : null;
  const posterOf = (j) => {
    if (fs.existsSync(path.join(DATA, 'web', j.run, 'poster.webp'))) return `/play/${encodeURIComponent(j.run)}/poster.webp`;
    const ex = j.src && j.src.includes('/pexels/') ? path.basename(j.src).replace(/\.[^.]+$/, '') : null;   // example clip still
    return ex && fs.existsSync(path.join(POSTERS, ex + '.jpg')) ? `/examples/${encodeURIComponent(ex)}.jpg` : null;
  };
  const stalled = (j) => { if (j.status !== 'running') return null; const m = idleMinutes(j); return m >= STALL_MIN ? Math.round(m) : null; };
  return [...jobs, ...extra].map((j) => ({ ...j, title: displayName(j), ...progress(j), eta: eta(j), stalled: stalled(j), video: videoOf(j),
    poster: posterOf(j), cutout: fs.existsSync(path.join(DATA, 'web', j.run, 'poster.webp')), info: modelInfo(j.run) }))
    .sort((a, b) => {   // in progress first, then your captures (newest first), then the bundled examples
      const rank = (j) => (j.status === 'running' ? 0 : j.status === 'queued' ? 1 : j.example ? 3 : 2);
      return rank(a) - rank(b) || (b.created ?? b.finished ?? '').localeCompare(a.created ?? a.finished ?? '');
    });
}
// Human-friendly names: a user-set title, else the file / example name without the run suffix.
// Drops camera-file noise ("uhd", "3840", "2160", "24fps", "(1)") but keeps a leading clip number.
const pretty = (s) => {
  const words = s.replace(/^ex-/, '').replace(/\(\d+\)/g, ' ').split(/[-_\s]+/).filter(Boolean);
  const keep = words.filter((w, k) => k === 0 || !/^(uhd|fhd|hd|sd|4k|8k|\d+fps|\d+p|\d{1,4}|copy|final|v\d+)$/i.test(w));
  return keep.join(' ').replace(/\b[a-z]/g, (c) => c.toUpperCase()) || s;
};
function displayName(j) {
  if (j.title) return j.title;
  if (j.external) return pretty(j.run);
  return pretty(String(j.name ?? j.run).replace(/\.[^.]+$/, ''));
}
// Model facts from the .s4d header (cached by file mtime): duration, frames, fps, Gaussians, download size.
const infoCache = new Map();
function modelInfo(run) {
  const dir = path.join(DATA, 'web', run);
  const file = ['model_sh3.s4d', 'model_sh0.s4d'].map((f) => path.join(dir, f)).find((f) => fs.existsSync(f));
  if (!file) return meshInfo(run) ?? seqInfo(run);
  const key = `${file}:${fs.statSync(file).mtimeMs}`;
  if (infoCache.has(key)) return infoCache.get(key);
  let info = null;
  try {
    const fd = fs.openSync(file, 'r'), head = Buffer.alloc(8);
    fs.readSync(fd, head, 0, 8, 0);
    const hl = head.readUInt32LE(4), hb = Buffer.alloc(hl);
    fs.readSync(fd, hb, 0, hl, 8); fs.closeSync(fd);
    const h = JSON.parse(hb.toString('utf8'));
    const gz = fs.existsSync(file + '.gz') ? fs.statSync(file + '.gz').size : fs.statSync(file).size;
    info = { frames: h.frames, fps: h.fps, seconds: +(h.frames / h.fps).toFixed(2), gaussians: h.count, mb: +(gz / 1048576).toFixed(1) };
  } catch { /* unreadable */ }
  infoCache.set(key, info);
  return info;
}
// An animated mesh (ActionMeshV2): facts from mesh.json, written beside animated.glb by app/poster_amv2.py.
function meshInfo(run) {
  const dir = path.join(DATA, 'web', run), glb = path.join(dir, 'animated.glb');
  if (!fs.existsSync(glb)) return null;
  const size = fs.statSync(glb).size;
  let m = {};
  try { m = JSON.parse(fs.readFileSync(path.join(dir, 'mesh.json'), 'utf8')); } catch { /* the poster step failed: the file alone */ }
  return { mesh: true, frames: m.frames ?? null, fps: m.fps ?? null, seconds: m.seconds ?? null, vertices: m.vertices ?? null,
    faces: m.faces ?? null, joints: m.joints ?? null, bytes: size, mb: +(size / 1048576).toFixed(1) };
}
// A sequence of Gaussian frames (ActionMeshV2 · Gaussians): facts from frames.json, written by app/amv2_export_gs.py.
function seqInfo(run) {
  try {
    const m = JSON.parse(fs.readFileSync(path.join(DATA, 'web', run, 'frames.json'), 'utf8'));
    return { seq: true, frames: m.count ?? m.frames.length, fps: m.fps, seconds: m.seconds ?? +(m.frames.length / m.fps).toFixed(2),
      gaussians: m.gaussians ?? null, bytes: m.bytes ?? null, mb: m.bytes ? +(m.bytes / 1048576).toFixed(0) : null };
  } catch { return null; }
}
const isSeqRun = (run) => fs.existsSync(path.join(DATA, 'web', run, 'frames.json'))
  && !fs.readdirSync(path.join(DATA, 'web', run)).some((f) => f.endsWith('.s4d'));
const isMeshRun = (run) => fs.existsSync(path.join(DATA, 'web', run, 'animated.glb'))
  && !fs.readdirSync(path.join(DATA, 'web', run)).some((f) => f.endsWith('.s4d'));
function eta(j) {
  if (j.status !== 'running' || !j.started) return null;
  const pct = progress(j).pct, mins = (Date.now() - Date.parse(j.started)) / 60000;
  return pct > 3 ? Math.round(mins / pct * (100 - pct)) : presetOf(j).minutes;
}

// ---------- example input clips (the 4DAnyone Pexels excerpts) ------------------------------------------------
const EXAMPLES_SRC = path.join(DATA, 'source', 'pexels');
const POSTERS = path.join(DATA, 'app', 'examples');
// Clips where the whole body, feet included, stays in frame (checked by eye). They give the best 4D results.
const FULL_BODY = new Set(JSON.parse(fs.existsSync(path.join(HERE, 'examples.json'))
  ? fs.readFileSync(path.join(HERE, 'examples.json'), 'utf8') : '{"full_body":[]}').full_body);
function examples() {
  if (!fs.existsSync(EXAMPLES_SRC)) return [];
  return fs.readdirSync(EXAMPLES_SRC).filter((f) => /\.mp4$/i.test(f)).sort().map((f) => {
    const base = f.replace(/\.[^.]+$/, '');
    return { clip: f, id: base.split(/[-_]/)[0], fullBody: FULL_BODY.has(base.split(/[-_]/)[0]), video: `/media/pexels/${encodeURIComponent(f)}`,
             poster: fs.existsSync(path.join(POSTERS, base + '.jpg')) ? `/examples/${encodeURIComponent(base)}.jpg` : null };
  }).sort((a, b) => Number(b.fullBody) - Number(a.fullBody));
}

// The pipeline, quality and (4DAnything) object name asked for by /api/start and /api/upload.
// A job without "pipeline" (every job made before 4DAnything was added) is a 4DAnyone job.
function jobChoice(url) {
  const id = PIPELINES[url.searchParams.get('pipeline')] ? url.searchParams.get('pipeline') : DEFAULT_PIPELINE;
  const st = pipelineStatus(id);
  if (!st.available) return { error: `${PIPELINES[id].label}: ${st.reason}` };
  const preset = PIPELINES[id].presets[url.searchParams.get('preset')] ? url.searchParams.get('preset') : 'fast';
  const ps = presetStatus(PIPELINES[id].presets[preset]);
  if (!ps.available && !ps.busy) return { error: `${PIPELINES[id].label} ${PIPELINES[id].presets[preset].label}: ${ps.reason}` };
  const fields = { preset };
  // optional trim, in seconds of the source clip: [trimIn, trimOut)
  const tin = Number(url.searchParams.get('trimIn')), tout = Number(url.searchParams.get('trimOut'));
  if (url.searchParams.has('trimIn') || url.searchParams.has('trimOut')) {
    if (!(Number.isFinite(tin) && Number.isFinite(tout) && tin >= 0 && tout > tin + 0.2 && tout < 36000)) return { error: 'Invalid trim range.' };
    fields.trim = [Math.round(tin * 1000) / 1000, Math.round(tout * 1000) / 1000];
  }
  if (id !== DEFAULT_PIPELINE) fields.pipeline = id;
  const prompt = String(url.searchParams.get('prompt') ?? '').replace(/[^\p{L}\p{N} ,.'-]/gu, '').trim().slice(0, 60);
  if (id === '4danything' && prompt) fields.prompt = prompt;
  // ActionMeshV2: a mesh uploaded through /api/asset, to animate instead of one generated from the first frame
  const asset = url.searchParams.get('asset');
  if (id === 'actionmeshv2' && asset) {        // (the Gaussians variant takes no asset)
    if (!/^[\w-]+\.(glb|obj)$/.test(asset) || !fs.existsSync(path.join(ASSETS, asset))) return { error: 'The mesh given with the clip was not found: choose it again.' };
    fields.asset = asset;
  }
  return { fields };
}

// ---------- HTTP -------------------------------------------------------------------------------------------
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.json': 'application/json', '.s4d': 'application/octet-stream',
  '.glb': 'model/gltf-binary' };
const json = (res, code, body) => { res.writeHead(code, { 'Content-Type': TYPES['.json'], 'Cache-Control': 'no-store' }); res.end(JSON.stringify(body)); };
function sendFile(req, res, file, cache = 'no-store') {
  const headers = { 'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'Cache-Control': cache };
  if (file.endsWith('.s4d') && !fs.existsSync(file + '.gz')) {     // models exported outside the app: compress once
    fs.writeFileSync(file + '.gz', zlib.gzipSync(fs.readFileSync(file), { level: 9 }));
  }
  if (file.endsWith('.s4d') && /\bgzip\b/.test(req.headers['accept-encoding'] ?? '') && fs.existsSync(file + '.gz')) {
    file += '.gz'; headers['Content-Encoding'] = 'gzip'; headers['Vary'] = 'Accept-Encoding';
  }
  headers['Content-Length'] = fs.statSync(file).size;
  res.writeHead(200, headers);
  fs.createReadStream(file).pipe(res);
}
function models(run) {
  const dir = path.join(DATA, 'web', run);
  return { run, models: fs.readdirSync(dir).filter((f) => f.endsWith('.s4d')).sort().reverse().map((f) => ({
    file: f, sh: Number(f.match(/_sh(\d)/)?.[1] ?? 3), bytes: fs.statSync(path.join(dir, f)).size,
    gz: fs.existsSync(path.join(dir, f + '.gz')) ? fs.statSync(path.join(dir, f + '.gz')).size : undefined })) };
}

http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const p = decodeURIComponent(url.pathname);
  try {
    if (p === '/' || p === '/index.html') return sendFile(req, res, path.join(HERE, 'index.html'));
    if (p === '/api/jobs' && req.method === 'GET') {
      const all = library();
      const busy = all.find((j) => j.status === 'running');
      return json(res, 200, { jobs: all, presets: PRESETS, pipelines: pipelinesInfo(),
        gpu: busy ? { id: busy.id, title: busy.title, pct: busy.pct, stage: busy.stage } : null,
        gpuMem: gpuMemory(), queued: all.filter((j) => j.status === 'queued').length });
    }
    // Everything known about a job's outcome: root error, failing stage, hint, Python tracebacks, end of the log.
    const det = p.match(/^\/api\/jobs\/([\w-]+)\/details$/);
    if (det && req.method === 'GET') {
      const j = jobs.find((x) => x.id === det[1]);
      if (!j) return json(res, 404, { error: 'no such job' });
      const d = diagnose(j);
      const failed = j.status === 'failed';
      return json(res, 200, { id: j.id, run: j.run, status: j.status, title: displayName(j), preset: j.preset,
        pipeline: j.pipeline ?? DEFAULT_PIPELINE, prompt: j.prompt ?? null, trim: j.trim ?? null,
        created: j.created ?? null, started: j.started ?? null, failedAt: j.failedAt ?? null,
        summary: failed ? ((j.errorStage ? j.error : null) ?? d.summary) : null, stage: failed ? (j.errorStage ?? d.stage) : progress(j).stage,
        hint: failed ? (j.errorHint ?? d.hint) : null, exitCode: j.exitCode ?? null, traceback: d.traceback, errorLine: d.errorLine,
        idleMin: j.status === 'running' ? Math.round(idleMinutes(j)) : null, stallMin: STALL_MIN,
        logFile: logOf(j), logBytes: fs.existsSync(logOf(j)) ? fs.statSync(logOf(j)).size : 0, logTail: attemptLines(j).slice(-60).join('\n') });
    }
    // The job log: cleaned last lines (?lines=N, default 800), or the raw file as a download (?download=1).
    const lg = p.match(/^\/api\/jobs\/([\w-]+)\/log$/);
    if (lg && req.method === 'GET') {
      const j = jobs.find((x) => x.id === lg[1]);
      if (!j) return json(res, 404, { error: 'no such job' });
      const file = logOf(j);
      if (!fs.existsSync(file)) { res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }); return res.end('No log yet.'); }
      if (url.searchParams.get('download')) {
        res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8', 'Content-Length': fs.statSync(file).size,
          'Content-Disposition': `attachment; filename="${j.run}.log"`, 'Cache-Control': 'no-store' });
        return fs.createReadStream(file).pipe(res);
      }
      const n = Math.min(20000, Math.max(1, Number(url.searchParams.get('lines')) || 800));
      res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' });
      return res.end(cleanLines(file, 4 << 20).slice(-n).join('\n'));
    }
    if (p === '/api/examples' && req.method === 'GET') return json(res, 200, { examples: examples() });
    const poster = p.match(/^\/examples\/([\w.-]+\.jpg)$/);
    if (poster && fs.existsSync(path.join(POSTERS, poster[1]))) {
      res.writeHead(200, { 'Content-Type': 'image/jpeg', 'Cache-Control': 'max-age=86400' });
      return fs.createReadStream(path.join(POSTERS, poster[1])).pipe(res);
    }
    const media = p.match(/^\/media\/(pexels|uploads)\/([\w.-]+\.(?:mp4|mov|webm|mkv|avi|m4v))$/i);
    if (media) {                                                 // source videos, with Range support for seeking
      const file = path.join(DATA, 'source', media[1], media[2]);
      if (!fs.existsSync(file)) return json(res, 404, { error: 'no such video' });
      const size = fs.statSync(file).size;
      const type = { '.webm': 'video/webm', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska' }[path.extname(file).toLowerCase()] ?? 'video/mp4';
      const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
      if (range) {
        const start = range[1] ? Number(range[1]) : size - Number(range[2]);
        const end = range[1] && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
        res.writeHead(206, { 'Content-Type': type, 'Content-Range': `bytes ${start}-${end}/${size}`, 'Accept-Ranges': 'bytes', 'Content-Length': end - start + 1 });
        return fs.createReadStream(file, { start, end }).pipe(res);
      }
      res.writeHead(200, { 'Content-Type': type, 'Content-Length': size, 'Accept-Ranges': 'bytes' });
      return fs.createReadStream(file).pipe(res);
    }
    if (p === '/api/start' && req.method === 'POST') {          // start a job from an example clip (no upload)
      const ex = examples().find((e) => e.clip === url.searchParams.get('clip'));
      if (!ex) return json(res, 404, { error: 'no such example' });
      const choice = jobChoice(url);
      if (choice.error) return json(res, 409, { error: choice.error });
      const id = newId(), run = `ex${ex.id}-${id}`;
      const job = { id, run, name: `Example ${ex.id}`, src: `data/source/pexels/${ex.clip}`, ...choice.fields, status: 'queued', created: now() };
      jobs.push(job); save(); pump();
      return json(res, 200, { job });
    }
    if (p === '/api/upload' && req.method === 'POST') {
      const name = String(url.searchParams.get('name') ?? 'clip.mp4');
      const choice = jobChoice(url);
      if (choice.error) return json(res, 409, { error: choice.error });
      const ext = (path.extname(name).toLowerCase().match(/^\.(mp4|mov|webm|mkv|avi|m4v)$/) ?? ['.mp4'])[0];
      const id = newId(), run = `${slug(name)}-${id}`, file = `${run}${ext}`;
      const dst = path.join(UPLOADS, file);
      await new Promise((ok, fail) => { const w = fs.createWriteStream(dst); req.pipe(w); w.on('finish', ok); w.on('error', fail); req.on('error', fail); });
      const job = { id, run, name: name.slice(0, 80), file, ...choice.fields, status: 'queued', created: now(), bytes: fs.statSync(dst).size };
      jobs.push(job); save(); pump();
      return json(res, 200, { job });
    }
    if (p === '/api/asset' && req.method === 'POST') {          // a mesh for ActionMeshV2 to animate; answers its stored name
      if (READONLY) return json(res, 409, { error: 'read-only test instance' });
      const ext = path.extname(String(url.searchParams.get('name') ?? '')).toLowerCase();
      if (!['.glb', '.obj'].includes(ext)) return json(res, 400, { error: 'The mesh must be a GLB or OBJ file.' });
      fs.mkdirSync(ASSETS, { recursive: true });
      const asset = `${slug(String(url.searchParams.get('name')))}-${newId()}${ext}`, dst = path.join(ASSETS, asset);
      await new Promise((ok, fail) => { const w = fs.createWriteStream(dst); req.pipe(w); w.on('finish', ok); w.on('error', fail); req.on('error', fail); });
      if (fs.statSync(dst).size > 512 * 1048576) { fs.unlinkSync(dst); return json(res, 413, { error: 'The mesh is larger than 512 MB.' }); }
      return json(res, 200, { asset });
    }
    const ren = p.match(/^\/api\/jobs\/([\w-]+)\/rename$/);
    if (ren && req.method === 'POST') {                        // body: { title }
      let body = ''; for await (const c of req) body += c;
      const title = String(JSON.parse(body || '{}').title ?? '').trim().slice(0, 80);
      let j = jobs.find((x) => x.id === ren[1]);
      if (!j) {                                                // a library entry made outside the app: adopt it
        const ext = library().find((x) => x.id === ren[1] && x.external);
        if (!ext) return json(res, 404, { error: 'no such job' });
        j = { id: ext.id, run: ext.run, name: ext.name, status: 'done', preset: 'best', external: true, example: ext.example, finished: ext.finished };
        jobs.push(j);
      }
      if (title) j.title = title; else delete j.title;
      save();
      return json(res, 200, { ok: true });
    }
    const act = p.match(/^\/api\/jobs\/([\w-]+)\/(cancel|retry|remove)$/);
    if (act && req.method === 'POST') {
      const j = jobs.find((x) => x.id === act[1]);
      if (!j) return json(res, 404, { error: 'no such job' });
      if (act[2] === 'cancel' && ['queued', 'running'].includes(j.status)) {
        const wasRunning = j.status === 'running';
        j.status = 'cancelled'; save();
        if (wasRunning) spawn('docker', ['stop', '-t', '5', container(j)], { stdio: 'ignore', windowsHide: true });
      } else if (act[2] === 'retry' && ['failed', 'cancelled'].includes(j.status)) {
        j.status = 'queued'; clearFailure(j); save(); pump();
      } else if (act[2] === 'remove' && ['failed', 'cancelled', 'done'].includes(j.status)) {
        jobs = jobs.filter((x) => x !== j); save();      // forgets the job; files on disk are kept
      }
      return json(res, 200, { ok: true });
    }
    const play = p.match(/^\/play\/([\w-]+)\/(.*)$/);
    if (play) {
      const [, run, rest] = play;
      const dir = path.join(DATA, 'web', run);
      if (!fs.existsSync(dir)) return json(res, 404, { error: 'no such run' });
      const mesh = isMeshRun(run);                                // an animated mesh opens in the mesh player
      if (!mesh && isSeqRun(run)) {                               // Gaussian frames open in the per-frame player
        if (rest === '' || rest === 'index.html') return sendFile(req, res, path.join(WEB, 'index.html'));
        if (rest === 'frames.json' || /^frame_\d+\.ply$/.test(rest)) {
          const f = path.join(dir, rest);
          if (!fs.existsSync(f)) return json(res, 404, { error: 'no such frame' });
          res.writeHead(200, { 'Content-Type': rest.endsWith('.json') ? TYPES['.json'] : 'application/octet-stream',
            'Content-Length': fs.statSync(f).size, 'Cache-Control': rest.endsWith('.json') ? 'no-store' : 'max-age=3600' });
          return fs.createReadStream(f).pipe(res);
        }
      }
      if (rest === '' || rest === 'index.html') return sendFile(req, res, path.join(WEB, mesh ? 'mesh.html' : '4d.html'));
      if (rest === '4d-worker.js') return sendFile(req, res, path.join(WEB, '4d-worker.js'));
      if (rest === 'models.json') {
        const entry = library().find((x) => x.run === run);
        return json(res, 200, { ...models(run), title: entry?.title ?? pretty(run), info: entry?.info ?? null, mesh: mesh ? meshInfo(run) : undefined });
      }
      if (rest === 'animated.glb' && fs.existsSync(path.join(dir, rest))) {
        if (url.searchParams.get('download')) {
          const title = (library().find((x) => x.run === run)?.title ?? run).replace(/[^\w -]+/g, '').trim() || run;
          res.setHeader('Content-Disposition', `attachment; filename="${title}.glb"`);
        }
        return sendFile(req, res, path.join(dir, rest));
      }
      if (/^poster\.(webp|png)$/.test(rest) && fs.existsSync(path.join(dir, rest))) {
        res.writeHead(200, { 'Content-Type': rest.endsWith('webp') ? 'image/webp' : 'image/png', 'Cache-Control': 'max-age=300' });
        return fs.createReadStream(path.join(dir, rest)).pipe(res);
      }
      if (/^[\w.-]+\.s4d$/.test(rest) && fs.existsSync(path.join(dir, rest))) return sendFile(req, res, path.join(dir, rest), 'max-age=3600');
    }
    if (/^\/play\/[\w-]+$/.test(p)) { res.writeHead(302, { Location: p + '/' }); return res.end(); }
    json(res, 404, { error: 'not found' });
  } catch (err) {
    json(res, 500, { error: String(err.message ?? err) });
  }
}).listen(Number(portArg), host, () => {
  console.log(`4D app: http://${host}:${portArg}/   (data: ${DATA})`);
  if (!READONLY) watch();
  if (!READONLY) precompress();
});
