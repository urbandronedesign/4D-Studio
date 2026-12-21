# Credits

This project assembles open work by others. Their licences apply to their parts; several are **non-commercial**.

| Component | Used for | Licence |
|---|---|---|
| [4DAnyone](https://github.com/ant-research/4DAnyone) (Ant Research) | Video → multi-view generation, 4DGS training code, example clips and models | Apache-2.0 (code); assets have their own terms |
| [4D Gaussian Splatting](https://github.com/LogosIntelligenceLab/4d-gaussian-splatting) (Fudan Zhang Vision Group) | The 4D Gaussian representation 4DAnyone implements | see repository |
| [gsplat](https://github.com/nerfstudio-project/gsplat) (nerfstudio) | Training rasterizer, poster and reference renders | Apache-2.0 |
| [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Video diffusion base model | Apache-2.0 |
| [Wan2.2-TI2V-5B-Turbo](https://huggingface.co/quanhaol/Wan2.2-TI2V-5B-Turbo) (LoRA via [Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy)) | 4-step accelerated generation | **CC BY-NC-SA 4.0** |
| [GVHMR](https://github.com/zju3dv/GVHMR) | Human motion recovery | **non-commercial** (research / education) |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/) | Body model | **non-commercial** licence |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | Foreground masks | MIT |
| [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | Inference runtime vendored by 4DAnyone | Apache-2.0 |
| YOLO / ViTPose / HMR2 (via GVHMR) | Detection and pose | AGPL-3.0 (YOLO) and others |
| [antimatter15/splat](https://github.com/antimatter15/splat) | Design reference for the WebGL splat renderer (projection, quad, sort) | MIT |
| [PlayCanvas engine](https://github.com/playcanvas/engine) and [splat-transform](https://github.com/playcanvas/splat-transform) | Per-frame SOG player and SH reduction | MIT |
| [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) | Per-frame 3DGS training and SOG export | GPL-3.0 |
| [Pexels](https://www.pexels.com/license/) | Example videos (free to use and modify) | Pexels licence |
| [4DAnything](https://github.com/nathalie000/4DAnything) (CMU) · optional | Any single object: video → per-frame Gaussians | MIT (code) |
| [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) and the [4DAnything weights](https://huggingface.co/ncc2/4DAnything) · optional | 4DAnything backbone and decoder | SAM License (gated) |
| [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) · optional | 4DAnything depth and cameras | **FAIR Noncommercial Research** (gated) |
| [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large), [Grounding-DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), BiRefNet via [rembg](https://github.com/danielgatis/rembg) · optional | 4DAnything object masks | Apache-2.0, Apache-2.0, MIT |
| [PAD3R](https://github.com/pad3r/pad3r-public), [TRELLIS](https://github.com/microsoft/TRELLIS), [MoGe](https://github.com/microsoft/MoGe) · optional | used inside 4DAnything | see repositories |
| [ActionMeshV2](https://github.com/facebookresearch/ActionMeshV2) (Meta Reality Labs, UCL, SpAItial) and [its weights](https://huggingface.co/facebook/ActionMeshV2) · optional | Video → animated mesh | **FAIR Noncommercial Research License** (code, weights and outputs); cloned by the image, not copied here |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) (VAST) · optional | ActionMeshV2's mesh from the first frame, and its mesh VAE | MIT |
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) (VAST) and [its weights](https://huggingface.co/VAST-AI/TripoSplat) · optional | ActionMeshV2's Gaussians from the first frame, and their VAE | MIT; the weights bundle DINOv3 and a FLUX.2 VAE, under their own terms |
| [TripoSplat-Training](https://github.com/runjie-yan/TripoSplat-Training) · optional | the code of that VAE | no licence file in the repository |
| [DINOv2](https://huggingface.co/facebook/dinov2-large) · optional | ActionMeshV2's video encoder | Apache-2.0 |
| [diso](https://github.com/SarahWeiii/diso) · optional | mesh extraction inside TripoSG | **CC BY-NC 4.0** |

Because of the CC BY-NC-SA, GVHMR and SMPL-X terms, the whole pipeline is for **research and personal use only**.
The optional 4DAnything pipeline adds VGGT-Omega's non-commercial terms: the same rule applies to its results.
The optional ActionMeshV2 pipeline is under the FAIR Noncommercial Research License, which covers its results too.
