# 4D Studio

Turn one ordinary video of a person into a **4D Gaussian splat** you can orbit, scrub and stream in a web browser.

```
video ──► 4DAnyone (12–48 synthetic views) ──► 4DGS fit (20k–100k steps) ──┬──► web 4D model (.s4d) ──► 4d.html player
          Docker, 15–45 min                   Docker, 25–140 min            │    ~20 MB, streams once
                                                                            └──► per-frame splats (.sog), optional
                                                                                 LichtFeld Studio, ~1.6 min/frame
```

It is a small local app (Node, no dependencies) around [4DAnyone](https://github.com/ant-research/4DAnyone), which runs in Docker,
plus a custom WebGL2 player that evaluates the whole 4D model in the browser.
An optional second pipeline, [4DAnything](https://github.com/nathalie000/4DAnything), handles **any single object**
(an animal, a prop, a vehicle) instead of a person: each capture chooses one or the other (section 2b).
An optional third one, [ActionMeshV2](https://github.com/facebookresearch/ActionMeshV2), gives an **animated mesh**
(a GLB file for Blender or a game engine) instead of Gaussians (section 2c).
Timings are for an RTX 5090.

> **Licence warning:** several components (Wan2.2 Turbo LoRA: CC BY-NC-SA, GVHMR, SMPL-X) are **non-commercial**.
> This setup is for **research and personal use only**. See [CREDITS.md](CREDITS.md).
>
> 4D Studio's own code is MIT ([LICENSE](LICENSE)). The components it downloads and runs keep their own licences.

---

## 1. Install on a new machine

### Requirements

| | |
|---|---|
| OS | Windows 10/11 (the scripts are PowerShell; the pipeline itself runs in a Linux container) |
| GPU | NVIDIA, **24 GB VRAM or more** (the Best preset uses ~20 GB), recent driver. Ampere, Ada, Hopper or Blackwell (RTX 3090 / 4090 / 5090, A6000, L40S, H100) |
| Docker | [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the **WSL2 backend** (GPU support is built in) |
| Node.js | 18 or newer ([nodejs.org](https://nodejs.org)) |
| Git | to clone this repository |
| Disk | a **fast SSD** with ~80 GB free: image ~25 GB, weights ~25 GB, each Best capture a few GB |
| Account | a free [SMPL-X](https://smpl-x.is.tue.mpg.de) registration (body model licence) |

Put Docker Desktop's disk image (*Settings → Resources → Disk image location*), the models folder and the data folder on an SSD.
On a slow hard drive, builds and model loading crawl.

### Setup (one command, ~1 h, mostly downloads and the image build)

```powershell
git clone https://github.com/urbandronedesign/4D-Studio.git
cd 4D-Studio
.\setup.ps1 -Data D:\4DStudio\data -Models D:\4DStudio\models
```

`setup.ps1` is safe to re-run; each step skips what is already done:

1. checks Docker, Node and the GPU;
2. writes `docker\.env` with your two folders (template: [docker/.env.example](docker/.env.example));
3. builds the Docker image `4danyone:spike` (CUDA 12.8, PyTorch 2.8, gsplat; 4DAnyone pinned to commit `1b5c707`) and checks that the GPU is visible inside it;
4. downloads the weights pinned by 4DAnyone (Hugging Face `AntResearch/4DAnyone` revision `4c80e87`, BiRefNet, VGG-19);
5. installs **SMPL-X**: it asks for your SMPL-X login, or use `-SmplxZip <path>\models_smplx_v1_1.zip` after downloading it yourself;
6. downloads the 20 example clips and the 6 ready-made example 4D models, and prepares their thumbnails and posters (`-SkipExamples` to skip).

If PowerShell refuses to run scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Start

```powershell
.\app\start.ps1          # opens http://127.0.0.1:7870/
.\app\start.ps1 -Lan     # also reachable from other devices on the local network (no password: trusted networks only)
```

### Moving to another machine with existing results

Code lives in this repository; everything else is in the two folders from `docker\.env`.
To carry captures over, copy the data folder (at least `web\`, `source\` and `app\jobs.json`) and point `FDA_DATA` at it.
The models folder can be copied too, or simply downloaded again by `setup.ps1`.

---

## 2. The app

Drop a video, choose **Preview** (12 views, 20k steps, about 45 min) or **Production** (48 views, 100k steps, about 3 h), and wait.
When the job is done, **Open** plays the 4D result in the streaming player.

- **Layout:** a header with the GPU status and **New capture**, a create area (drop zone and example videos), and a **library** of poster cards.
  - Tabs filter the library: All, In progress, Ready and Examples.
  - Each card's **⋯** menu has Open, Rename, Source video, Retry, Cancel and Remove.
  - Cards in progress show the stage (Tracking, Views, 4D fit, Packaging), the percentage and the time left.
- **Preview first:** choosing a file (drop or browse) or an **example video** opens the New capture dialog.
  It shows the video, a name field and the quality choice, and checks the length and resolution automatically.
  Nothing is uploaded or started until **Start processing**.
- **Good source clips** show the **full body**, feet visible the whole time, against a plain background.
  With a half-body clip the model invents the legs differently in each view (about 4–5 dB lower PSNR).
- **Clip length:** 4DAnyone needs 121 frames. A clip that has fewer at its own frame rate but lasts at least 4.1 s is resampled to 30 fps automatically. Shorter clips are refused.
- **Posters:** `app\poster.py` renders each finished model from its front camera on a transparent background.
- **Player:** title and details panel (I), progress ring while streaming, time in seconds, speed (1–4) and quality menus, loop (L), reset view (R), fullscreen (F), shortcuts (?).
- **Examples:** the 20 Pexels clips bundled with 4DAnyone (full-body ones first, list in `app\examples.json`) and 6 ready-made models that open without training.
- **Queue:** jobs run one at a time on the GPU.
- **Jobs survive app restarts:** each job runs in a detached container (`fdanyone-<run>`) that writes its own log.
  The server only polls the container's state and re-adopts running jobs, so closing or updating the app never interrupts processing.
  Each job runs a private copy of `pipeline.sh`, so the script can be edited while a job runs.
- **Failures:** a failed job shows the error line from its log, `<data>\<run>.log`. **Retry** resumes it: finished views are skipped and the 4DGS fit resumes from its last checkpoint.
- **Library:** runs exported by hand into `<data>\web\<run>\` also appear in the list.
- **How it works:** `app\server.mjs` starts
  `docker compose run -d fdanyone bash pipeline.sh <video> <run> <views/layer> <pitches> <steps>`.
  [app/pipeline.sh](app/pipeline.sh) generates the views, fits the 4DGS, exports `model_sh3` and `model_sh1` and renders the poster. The server then gzips the models.

---

## 2b. Optional: 4DAnything, for any single object

[4DAnything](https://github.com/nathalie000/4DAnything) (CMU, 2026) reconstructs one object from a video in a single forward
pass, from 24 to 48 frames. It is not related to 4DAnyone and is optional: nothing changes until it is installed, and
4DAnyone stays the default. Once installed, the New capture dialog offers a **Pipeline** choice for every capture.

| | 4DAnyone (default) | 4DAnything (optional, experimental) |
|---|---|---|
| Subject | one person, whole body | any single object, picked automatically or named in the **Object** field |
| Frames | the first 121 (about 5 s) of the clip or of the part kept | 24 (Preview), 32 (Production) or 48 (Max), evenly spaced over the clip or the part kept |
| Best clips | 4–10 s | 1–4 s, at least 8 frames used per second; aspect ratio between 1:2 and 2:1 |
| Result | the person, SH degree 3 and 1 | the object only (no background), SH degree 0, in frame 0's camera, relative scale; every Gaussian, 10 bytes per Gaussian per frame (about 130 MB, 60 MB gzipped, for a large object over 31 frames) |
| Time and GPU | 45 min to 3 h, about 24 GB | 11 to 27 min for 24 to 32 frames, 21 GB and more (measured below); Max needs about 44 GB free; the first job also compiles gsplat once (+4 min) |
| Container | `fdanyone` | `a4d` (profile `4danything`, image `4danything:latest`) |

**Install** (on top of a normal setup):

```powershell
.\setup.ps1 -With4DAnything     # builds the a4d image (36 GB), then downloads 28 GB of weights into <models>\4danything
```

**Trim:** under the preview, the two handles (or **Set start** / **Set end** at the current frame) keep a part of the clip,
for either pipeline. The dialog shows its length, its frame count (from the frame rate measured while the preview
plays) and, for 4DAnything, ticks at the frames that will be used. It warns when they are fewer than 8 per second: the
player moves each Gaussian in a straight line between frames, so fast motion between sparse frames looks floaty.

Two weight repositories are **gated** on Hugging Face: with the account of your token, accept the terms of
[facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects) and [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega)
first. The script asks for the token (or reads `HF_TOKEN`) and passes it to the container without putting it on a command line.

**How it runs:** `[TRIM_IN=<s> TRIM_OUT=<s>] app\pipeline_a4d.sh <video> <run> <frames> [object]` in the `a4d` container
picks exactly `<frames>` evenly spaced frames of the clip (or of the trimmed part), extracts them with ffmpeg and writes
their source times to `selection.json`. It then runs 4DAnything's `precompute.py` (object masks with BiRefNet or
Grounding-DINO + SAM 2.1, depth and cameras with VGGT-Omega) and `infer.py`. Then `web\export_a4d.py` writes the web
model in the track layout (S4D3, below), timed from `selection.json`, and `app\poster_a4d.py` renders the poster. Retry
skips the steps already done; a run made before exact frame picking keeps its frames.

**Measured** (2026-12-03, RTX 6000 Ada, 4DAnything's own 2 s kangaroo example: 48 frames at 24 fps, so 24 used):

- object masks, depth and cameras: 1.9 min;
- reconstruction: 9.1 min;
- export and poster: about 10 s;
- peak GPU memory: 21 GB.

SAM 3D Objects gave 152k Gaussians per frame. A larger object (a 31-frame robot clip) gave 455k Gaussians and took
27 min. The first exporter wrote one record per Gaussian per frame, capped at 2 M records, which kept only 14 % of
them on that clip. The track layout keeps them all, in about the same download (62 MB gzipped). Rendered in the player
from the source camera, it matches 4DAnything's own gsplat render at 36 dB PSNR.

**The image:** 4DAnything pins torch 2.6 / CUDA 12.4, which has no kernels for the RTX 5090. `docker\Dockerfile.a4d` keeps
its code at a fixed commit and re-pins the same packages to torch 2.8 / CUDA 12.8 (xformers 0.0.32.post2, spconv-cu126
2.3.8, pytorch3d 0.7.9+pt2.8.0cu128). The re-pinned stack is verified on Ada (sm_89, the run above). The image also
carries Blackwell kernels, but has not been run on an RTX 5090 yet.

**Licences:** 4DAnything's code is MIT; SAM 3D Objects and its 4DAnything fine-tune are under the SAM License; VGGT-Omega
is FAIR Noncommercial Research. As with 4DAnyone, the result is for research and personal use. See [CREDITS.md](CREDITS.md).

---

## 2c. Optional: ActionMeshV2, for an animated mesh

[ActionMeshV2](https://github.com/facebookresearch/ActionMeshV2) (Meta Reality Labs, UCL, 2026) makes a 3D mesh of the
subject from the first frame, then moves it to follow the video, 16 frames at a time, with no limit on the length. The
result is not a Gaussian splat but one file, `animated.glb`: a mesh with a glTF skin (1,024 joints) and its animation,
which opens in Blender and in glTF viewers. It is optional: nothing changes until it is installed. Once installed, the
New capture dialog offers it as a third **Pipeline**.

| | ActionMeshV2 (optional, experimental) |
|---|---|
| Subject | any single subject that stands out from its background, whole in frame the whole time |
| Frames | every frame (Production, up to 300) or one in two (Preview, up to 150) of the clip or of the part kept; at least 16 |
| Result | `animated.glb`, played in the app's mesh player and downloadable from the card's menu (**Download GLB**) |
| Texture | none on a generated mesh (TripoSG makes the shape only). Give **your own mesh** (GLB or OBJ) in the dialog to keep its topology, UVs and textures: it must be posed as the first frame used, Y up |
| Container | `amv2` (profile `actionmeshv2`, image `actionmeshv2:latest`) |

**Install** (on top of a normal setup; `-Only` skips the steps of the normal setup):

```powershell
.\setup.ps1 -Only -WithActionMeshV2     # builds the amv2 image (30 GB), then downloads 27 GB of weights (mesh and Gaussians) into <models>\actionmeshv2
```

None of the weights is gated, so no Hugging Face token is asked for.

**How it runs:** `[TRIM_IN=<s> TRIM_OUT=<s>] app\pipeline_amv2.sh <video> <run> <stride> <max frames> [mesh]` in the `amv2`
container extracts the frames (long side at most 1280 px), cuts the subject out of each with BiRefNet
(`app\amv2_mask.py`, which writes RGBA frames), and runs ActionMeshV2's `inference/video_to_4d.py` on them.
`app\poster_amv2.py` then renders the poster and writes `mesh.json` (frames, fps, vertices, faces) beside the GLB in
`<data>\web\<run>\`. Retry skips the steps already done. ActionMeshV2's own background removal (RMBG-1.4) is never
loaded: it only handles flat backgrounds, and its licence is non-commercial.

**The mesh player** (`web\mesh.html`, served at the same address as the 4D player for a mesh capture): drag to orbit,
right-drag or shift-drag to pan, wheel to zoom; Space plays or pauses, ←/→ step one frame, L loop, W wireframe, R reset
view, F fullscreen. It uses the PlayCanvas engine, loaded from a CDN as the SOG player does.

**Measured** (2026-12-21, RTX 6000 Ada, ActionMeshV2's own `alien` example: 91 frames at 12 fps, through the app):

- frames and subject masks: 21 s;
- loading the models: 8 s;
- the mesh from the first frame: 11 s;
- the motion: 39 s (0.43 s per frame);
- saving, export and poster: 9 s;
- in all **88 s**, with at most **18.8 GB** of GPU memory.

The result has 99,970 faces and 1,025 joints, and weighs 5.9 MB. Preview (one frame in two, so 46 frames) gives 4.7 MB.

**The weights cache.** The models memory-map their weights, which is very slow on the models folder as the container
sees it: the same job took 6.9 min, 5.6 of them loading (one 6.5 GB file: 172 s, against 1.9 s from Docker's own
disk). So the first job copies the weights (19 GB, 1.8 min) into a Docker volume, `docker_amv2-weights`, and every job
reads them there. The copy is redone after the weights are downloaded again. To free the space:
`docker volume rm docker_amv2-weights`.

**A sharper mesh.** ActionMeshV2 crops every frame with one box, the one that holds the subject over the whole clip,
and makes the mesh from the first of these crops: a subject that moves across the picture is small in it.
`app\amv2_run.py` (its `inference/video_to_4d.py` with this one change) makes the mesh from the subject alone, then
animates it as a given mesh. The source still sets the limit: under about 500 px of subject, expect a soft shape. And
one mesh is deformed for the whole clip, so a subject that changes shape (a transformation) cannot be followed.

**Colour.** A generated mesh has none. Two ways to get it:

- **Your own mesh** (checked with the repo's kangaroo: clip and `kangaroo.glb`, 48 s): textures and UVs are kept.
- **ActionMeshV2 · Gaussians**, a fourth choice in the dialog: the same motion drives coloured 3D Gaussians
  (TripoSplat) instead of a mesh. The model decodes them again at every frame, about 262,000 each time, with no link
  from one frame to the next, so the result is a sequence of ordinary 3DGS files: `<data>\web\<run>\frame_NNNN.ply`
  (14 MB each) and `frames.json`. It opens in the per-frame player (`web\index.html`, section 6), which reads the PLY
  files as they are; real-time playback needs about 170 MB/s at 12 fps, so it is for this computer or a wired
  network. Preview keeps one frame in two, up to 60; Production every frame, up to 150.
  Measured on the repo's `robot_dance` example (91 frames, RTX 6000 Ada): 2.9 min (models 15 s, Gaussians from the
  first frame 26 s, motion 60 s, decoding the frames 40 s, export 14 s), **25.3 GB** of GPU memory at most, 1.3 GB
  on disk.

**Not measured yet:** a clip from the stage, an RTX 5090, and a GPU with less than 20 GB, where the pipeline adds
`--low_vram` (each model on the GPU only while it is used).

**The image:** `docker\Dockerfile.amv2` installs torch 2.8 / CUDA 12.8 as the other images do. `diso`, which TripoSG
needs, builds its CUDA code only when a GPU is visible, which is never the case during `docker build`: the image sets
`FORCE_CUDA=1` for it.

**Licences:** ActionMeshV2's code and weights are under the FAIR Noncommercial Research License, which also covers what
it produces; the image clones the code at a fixed commit and none of it is copied here. TripoSG is MIT; `diso` is
CC BY-NC 4.0. The result is for research and teaching use. See [CREDITS.md](CREDITS.md).

---

## 3. Repository layout

| Path | What |
|---|---|
| `setup.ps1` | one-time setup (above) |
| `app\` | the app: `server.mjs` (API, job queue, static files), `index.html` (UI), `pipeline.sh`, `poster.py`, `examples.sh`, `examples.json`, `start.ps1`; for 4DAnything: `pipeline_a4d.sh`, `poster_a4d.py`, `a4d_weights.sh`; for ActionMeshV2: `pipeline_amv2.sh`, `amv2_mask.py` (masks), `amv2_run.py` (the model), `poster_amv2.py` (mesh poster), `amv2_export_gs.py` (Gaussian frames and poster), `amv2_weights.sh` |
| `web\` | the 4D player (`4d.html`, `4d-worker.js`), the mesh player (`mesh.html`, tested by `check_mesh.mjs`), the exporters `export_4d.py` (4DAnyone) and `export_a4d.py` (4DAnything, tested by `test_export_a4d.py`), the SOG player (`index.html`), the standalone server `serve.mjs`, helper scripts, `fidelity\` checks |
| `docker\` | `Dockerfile`, `Dockerfile.a4d` and `Dockerfile.amv2` (optional), `compose.yaml` (services `fdanyone` and, with the `4danything` and `actionmeshv2` profiles, `a4d` and `amv2`), `.env.example`, `config.ps1` (reads `.env` for the PowerShell scripts) |
| `lichtfeld\` | optional per-frame 3DGS scripts for LichtFeld Studio |
| `CREDITS.md` | every borrowed component and its licence |

Not in the repository (created by `setup.ps1`): `docker\.env`, the models folder (mounted at `/app/models`) and the data folder (mounted at `/app/data`).
Inside the container the working directory is `/app` (the 4DAnyone checkout), so `data/...` there is `<data>\...` on the host.

Data folders for a run called `<run>`:

| Path | Produced by |
|---|---|
| `<data>\source\pexels\`, `<data>\source\uploads\` | example and uploaded videos |
| `<data>\4danyone\<run>\` | synthetic multi-view videos |
| `<data>\4dgs\<run>\checkpoints\latest.npz` | the 4DGS model (about 30 MB) |
| `<data>\4danything\<run>\precompute\`, `recon\` | 4DAnything jobs: frames, masks, cameras; per-frame Gaussians |
| `<data>\actionmeshv2\<run>\input\`, `frames\`, `result\` | ActionMeshV2 jobs: frames, the same with the subject cut out, `animated.glb` and `nodes.npz` |
| `<data>\web\<run>\animated.glb`, `mesh.json` | ActionMeshV2: the animated mesh and its facts |
| `<data>\source\assets\` | meshes given to ActionMeshV2 to animate |
| `<data>\<run>.log` | the job log |
| `<data>\web\<run>\model_sh{3,1}.s4d(.gz)`, `poster.webp` | streamable 4D models and poster |
| `<data>\app\jobs.json` | the app's job list |
| `<data>\lichtfeld\sequence\<run>\frame_NNNNNN.sog` | optional per-frame splats |

---

## 4. Running the pipeline by hand

The same script the app uses, from `docker\`:

```powershell
cd docker
docker compose run --rm -T -v "${PWD}\..\web:/app/web:ro" -v "${PWD}\..\app:/app/appsrc:ro" fdanyone `
  bash /app/appsrc/pipeline.sh data/source/<clip>.mp4 <run> 16 '[-10,15,35]' 100000 *> <data>\<run>.log
```

Arguments: views per layer, layer pitches in degrees, 4DGS steps. The app's presets are `6 '[0,30]' 20000` (Preview) and `16 '[-10,15,35]' 100000` (Production).

Watch progress in a second window (stage markers, view progress, 4DGS step and ETA):

```powershell
.\lichtfeld\watch_pipeline.ps1 -Run <run>
```

| Stage (Production) | Time | Notes |
|---|---|---|
| 48-view inference | about 41–45 min | |
| 4DGS fit, 100k steps | about 140 min | about 19.5 GB of VRAM |

Re-export an existing 4DGS model for the web (about 1 min), and play it standalone:

```powershell
cd web
.\make_4d.ps1 -Run <run>          # writes <data>\web\<run>\model_sh3/sh1.s4d, plus .gz copies
.\play.ps1 -Run <run>             # http://127.0.0.1:8081/   (-Lan for the local network)
```

---

## 5. Web streaming: how the 4D player works

The 4DGS model already describes the whole clip, so the browser downloads it **once** and evaluates every moment itself.
For each Gaussian at time t:
- position(t) = mean + velocity · (t − t0)
- opacity(t) = opacity · exp(−½((t − t0)/σt)²)
- colour: SH coefficients (degree 3), evaluated for the viewing direction

The renderer is WebGL2: Gaussians are stored in an RGBA32UI texture, drawn as instanced quads with EWA projection and front-to-back blending.
A worker culls by time and depth-sorts (16-bit counting sort, about 9 ms).

**In the player:**
- Quality menu: High (SH3) or Standard (SH1); URL `?q=sh3|sh1`.
- Mouse: drag to orbit; right-drag or shift-drag to pan; wheel to zoom.
- Keyboard: Space plays or pauses; ←/→ step one frame; 1–4 speed; L loop; R reset view; F fullscreen; I details; ? shortcuts.
- While downloading, playback starts after the first 1–2 MB and never runs past the part of the clip that has arrived (records are sorted by first-visible time).

Measured on `full48b` (531k Gaussians, 121 frames at 25 fps):

| Model | Raw | gzip (what is sent) |
|---|---|---|
| SH3 (default) | 42 MB | **22.8 MB** |
| SH1 (data saver) | 24 MB | 19.4 MB |
| *for comparison: per-frame SOG sequence* | | *504 MB* |

| Connection | Behaviour (SH3) |
|---|---|
| Local / 40 Mbit/s | playing within 3 s |
| 10 Mbit/s | plays progressively behind the download, real time from about 17 s |

About 30–45k Gaussians are visible at any moment; the full model needs about 60 MB of GPU memory.

### Rendering fidelity: the web player matches the training rasterizer

`web\fidelity\` renders the same training cameras with gsplat (`ref_render.py`) and with the web player in `?eval` mode (`web_render.mjs`), and `compare.py` reports the PSNR.

| Measured on full48b (4 cameras × 4 frames) | RGB PSNR | Alpha PSNR |
|---|---|---|
| First web renderer | 41.5 dB | 40.0 dB |
| **Current renderer + S4D2 format (SH3)** | **43.4 dB** | **54.1 dB** |
| S4D2 with SH1 | 36.3 dB | 54.1 dB |
| S4D2 with SH0 | 33.8 dB | 54.1 dB |

What closed the gap, matching gsplat 1.5.3 and 4DAnyone exactly:
- **Temporal cut:** a Gaussian is drawn only while its temporal marginal is at least 0.05 (`marginal_threshold`).
- **Alpha:** α = min(0.999, o·e^(−½d²)), skipped below 1/255.
- **Footprint:** 3.33σ.
- **Colour:** clamped after adding all SH bands, so the base colour is stored as f16.

Quantisation choices changed results by less than 0.1 dB; **dropping SH bands costs 7–10 dB**, so SH3 stays the default.

To rerun the check after changing the renderer (Edge or Chrome required):

```powershell
cd docker
# 1. reference renders (GPU)
docker compose run --rm -T -v "${PWD}\..\web:/app/web:ro" -e PYTHONPATH=/app --entrypoint python fdanyone `
  /app/web/fidelity/ref_render.py --npz /app/data/4dgs/<run>/checkpoints/latest.npz --out /app/data/web/<run>/eval
# 2. web renders: serve the eval folder, which must contain the .s4d to test (e.g. a copy of model_sh3.s4d)
node ..\web\serve.mjs <data>\web\<run>\eval 8090        # in its own window
node ..\web\fidelity\web_render.mjs "http://127.0.0.1:8090/4d.html?eval&file=model_sh3.s4d" <data>\web\<run>\eval mine
# 3. compare
docker compose run --rm -T -v "${PWD}\..\web:/app/web:ro" --entrypoint python fdanyone /app/web/fidelity/compare.py /app/data/web/<run>/eval mine
```

URL switches: `?marginal=<x>` overrides the temporal cut, `?legacy` brings back the first renderer's rules, `?file=<name>.s4d` loads a specific file.

### File format (`.s4d`, written by `export_4d.py`)

`"S4D2"` magic, a `u32` header length, a JSON header, then fixed-size records.

- Header: bbox, time range, fps, SH degree and per-band SH scales (`sh_scales`), `marginal_threshold`, home camera, the training cameras, the record encoding (`enc`) and a `progress` table.
- Records are sorted by the time each Gaussian first becomes visible, so a partial download is a complete scene up to some time; `progress` gives that time per record count.
- Record fields: mean (u16 ×3, quantised in the bbox), t0 (u16), velocity (f16 ×3), σt (f16), log-scale (f16 ×3), quaternion (i16 ×4), SH DC colour (f16 ×3, unclamped), opacity (u8), padding, SH bands 1..d (i8 each).
- Coordinates are 4DAnyone's world: Y up, metres (the exporter multiplies the npz's training units by `space_scale` 0.1).
- The older `S4D1` layout (i8 quaternion, u8 RGBA) is still readable; `export_4d.py --v1` writes it.
- `export_a4d.py --format records` writes 4DAnything models in this layout:
  - one record per Gaussian per frame interval, moving linearly between the two frames;
  - `marginal_threshold` 0.98, so each record shows only during its interval;
  - `sync_sort` in the header: the player draws at the time the sort was made for, so a late sort never selects
    records that have already faded out. 4DAnyone models keep drawing at the current time.

**Track layout (`"S4D3"`, the default of `export_a4d.py`).** For a model whose Gaussians persist and move, as
4DAnything's do: `"S4D3"` magic, a `u32` header length, a JSON header, then:

- a static block: per Gaussian, log-scale (f16 ×3, object space), colour (f16 ×3), opacity (u8), 3 padding bytes;
- one block per frame (10 bytes per Gaussian):
  - positions: u16 ×3, quantised in `bbox`;
  - object-space rotations: i8 ×4;
  - frame 0 is stored as is, later frames as the change from the previous frame;
  - positions are written axis by axis, as a low-byte plane then a high-byte plane, which halves the gzipped size.
- The header also holds:
  - `key_times`, the frame times in seconds, which need not be evenly spaced;
  - `frame_xf`, the object-to-world rotation (wxyz) and scale of each frame;
  - `bytes`, the static and per-frame block sizes.
- The player keeps every frame on the GPU (one texture array layer per frame) and interpolates position and rotation
  between the two frames around the current time. Playback starts once the static block and the first frames arrive.

### Hosting it online

The player is static files:

1. Copy `web\4d.html`, `web\4d-worker.js` and the contents of `<data>\web\<run>\` (the `.s4d` files, their `.gz` copies and `models.json`) into one folder. The local server writes `models.json` on the first visit.
2. Make sure the host compresses the `.s4d` files (gzip or brotli), or serves the `.gz` copies with `Content-Encoding: gzip`. Otherwise SH3 costs 42 MB instead of 23 MB.

---

## 6. Per-frame splats with LichtFeld Studio (optional)

For ordinary static 3DGS files per frame (LichtFeld, SuperSplat, PlayCanvas).
It builds a COLMAP dataset per frame from the synthetic views, initialises it from the 4DGS slice at that time, trains, and exports SOG.
Requires [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) v0.5.5; set `LICHTFELD_EXE` in `docker\.env`.

```powershell
cd lichtfeld
.\run_sequence.ps1 -Run <run>                    # all frames: 20k steps, 200k splat cap, SOG + JSON only (resumable)
.\run_sequence.ps1 -Run <run> -Start 0 -End 9    # a range of frames
.\run_frame.ps1 -Run <run> -Frame 0 -Open        # one frame, kept for inspection, opened in LichtFeld
```

What one frame does:
1. `prepare_frame.py` writes a COLMAP dataset (RGBA images with the mask as alpha; world rotated 180° about X into LichtFeld's Y-down convention).
2. `fourdgs_to_ply.py` slices the 4DGS at that time into `init_4dgs.ply`.
3. LichtFeld trains with `--mask-mode segment --pose-opt --init init_4dgs.ply --min-track-length 0`.
4. `evaluate.ps1` measures masked PSNR and LPIPS on all views.

The reference frame first runs a quick pass, and views that disagree with the others (more than 3 dB below the median, robust z above 2.5, at most 6) are excluded for the whole sequence (`sequence.json`).

| Setting (frame 0, 10k steps) | PSNR | LPIPS |
|---|---|---|
| Baseline | 26.3 | 0.150 |
| + pose optimisation | 27.2 | 0.139 |
| + init from the 4DGS slice | 29.5 | 0.055 |
| + inconsistent views excluded | 30.6 | 0.044 |

On `full48b`: 121 frames, PSNR 34.6–36.1 (average 35.3), LPIPS about 0.039, about 1.6 min per frame, 504 MB in total.

Play the SOG sequence (streams a moving window of 40 frames; needs about 104 MB/s at 25 fps, so local or wired only):

```powershell
cd web\tools; npm ci; cd ..                       # once: PlayCanvas splat-transform
.\make_lite.ps1 -Run <run>                        # lighter copies without SH bands: SH1 375 MB, SH0 289 MB
.\play.ps1 -Run <run> -Sog                        # http://127.0.0.1:8080/  (?q=sh0|sh1, ?ahead=40&start=12)
```

---

## 7. Testing the players

```powershell
cd web
node check_player.mjs "http://127.0.0.1:8081/?q=sh3" out.png 20              # headless Edge/Chrome: console errors + screenshot
$env:SAMPLES="6"; node check_player.mjs "http://127.0.0.1:8081/" out.png 24   # also prints the status line every few seconds
$env:THROTTLE_MBPS="10"; node serve.mjs <data>\web\<run> 8082                # simulate a 10 Mbit/s connection
```

Headless browsers render with software GL, so playback there is slower than in a real browser.

The 4DAnything exporter has its own check, which needs only numpy (no GPU, no Docker):

```powershell
python web\test_export_a4d.py                      # synthetic clip, both layouts: positions, cameras, covariances, no gaps in time
python web\test_export_a4d.py --visual --keep out  # also writes out\model_sh0.s4d, a coloured shell to open in the player
```

The mesh player has one too (Node and Edge or Chrome, no GPU job): it writes a skinned mesh with as many joints as
ActionMeshV2's, opens it in the headless browser and checks that it loads, has its joints and moves.

```powershell
node web\check_mesh.mjs                            # 1,024 joints, 48 frames; --glb <file> checks a real animated.glb
```

---

## 8. Known limits and next steps

- The app has **no authentication**: keep it on `127.0.0.1`, or a trusted network / VPN (for example Tailscale) with `-Lan`.
- 4DAnything: not yet run on an RTX 5090; Max (48 frames) not yet measured. One pass covers at most 48 frames, so a long
  shot is sampled sparsely: trim it, or make several short captures. Results are only as good as SAM 3D Objects'
  shape: one object that keeps its shape, whole in frame. An object that changes shape (a transformation) or is cut off
  by the frame edges comes out blurred.
- Tested on Windows with an RTX 5090. Linux would need shell equivalents of the PowerShell scripts (the server and pipeline are portable).
- The 4D player has been tested on desktop browsers; phones have less GPU memory and slower CPUs for the sort.
- Each new clip needs the GPU pipeline; only playback runs in the browser.
- Ideas: run the pipeline on a cloud GPU with the same image; smaller downloads (drop near-transparent Gaussians, entropy-code the records).
