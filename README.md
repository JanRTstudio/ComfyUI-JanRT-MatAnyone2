# ComfyUI-JanRT-MatAnyone2

[MatAnyone 2](https://github.com/pq-yang/MatAnyone2) video matting (CVPR 2026) in ComfyUI. You give it the subject's mask on one frame, for example from core **SAM 3.1**, and it carries a soft, steady matte through the whole clip. From the JanRT Studio video on video background removal in ComfyUI.

- **The official code, unchanged.** `matanyone2/` is the official network and inference code at commit `0079197a`. The node replays the official `process_video` step for step. On our test clips its masks are identical to the official script's on every frame.
- **Key frame, both ways.** Give it the mask from the frame where the subject is most visible. It runs forward and backward from there, so parts that turn into view later aren't lost.
- **Checked weights.** On first load the node hashes the model file and refuses anything but the official release.

> **Why a separate pack?** When we made the video, MatAnyone 2 had no node in core ComfyUI. This one is small enough to read in one sitting (about 200 lines of ours).
> - It has **no network access**: no downloads, no update checks, no telemetry. The official code's ImageNet download is switched off; every weight comes from the release file.
> - It is frozen: it never updates itself, so nothing new reaches your ComfyUI unless you pull a new version yourself.
>
> When ComfyUI supports MatAnyone 2 natively, prefer that.

## Licence first

MatAnyone 2 (code and weights) is under the **NTU S-Lab License 1.0: non-commercial use only**. See `LICENSE_MatAnyone2_S-Lab.txt`. Our own code (`nodes.py`, `__init__.py`) is MIT, but it can't change the model's terms.

## Install

Made on ComfyUI v0.48.0. Update ComfyUI first.

```
cd ComfyUI/custom_nodes
git clone --branch v0.1.0 https://github.com/JanRTstudio/ComfyUI-JanRT-MatAnyone2
```

No git? On this page, **Releases > v0.1.0 > Source code (zip)**, and unzip it into `ComfyUI/custom_nodes`.

It needs `omegaconf`, `imageio`, `opencv-python`, `huggingface_hub` and `tqdm`. Most ComfyUI installs already have them. If the console says `[JanRT MatAnyone2] not loaded`, run this with ComfyUI's Python (portable: `python_embeded\python.exe`):

```
python -m pip install -r ComfyUI/custom_nodes/ComfyUI-JanRT-MatAnyone2/requirements.txt
```

Restart ComfyUI: the nodes are under **JanRT/background removal**.

Don't install another MatAnyone pack beside it: both would load a package named `matanyone2`. If that happens, this pack says so in the console.

## Weights: `ComfyUI/models/matanyone2/`

| File | Size | SHA-256 |
|---|---|---|
| [`matanyone2.pth`](https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth) | 141 MB | `5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914` |

It is the authors' own release file. ComfyUI loads it weights-only (no code inside the file can run).

## Nodes

**Load MatAnyone 2** loads `matanyone2.pth`.

**MatAnyone 2 Video Matte** takes the clip's frames and the subject's mask, and outputs a `mask` per frame where the subject is white, the same as core **Remove Background**. So the next steps are the same: **Invert Mask**, then **Join Image with Alpha** with your frames, then save them as PNGs (or put them on a new background).

A ready-made workflow is in `example_workflows/video_background_removal.json` (the video's demo: BiRefNet frame by frame, then SAM 3.1 + MatAnyone 2): in ComfyUI, open **Templates**, then this pack. Its clips and models are listed in the [workflow's folder](https://github.com/JanRTstudio/comfyui-workflows/tree/main/2612-video-background-removal).

The mask: core **SAM 3.1** gives one. Load the SAM 3.1 checkpoint, type what to keep ("person", "bouquet"), run **SAM3 Video Track**, then **SAM3 Track To Mask**. You can also draw it yourself.

| Input | Meaning |
|---|---|
| `mask` | The subject's mask: white = keep. One mask, or one per frame (from SAM 3.1): then the one at `mask_frame` is used. |
| `mask_frame` | The frame the mask belongs to. **Pick the frame where the subject is most visible.** Above 0, it runs forward and backward from there. |
| `n_warmup` | Official 10: that frame is repeated to settle the memory before the clip starts. |
| `r_erode`, `r_dilate` | Official 10: the mask's edge is grown and shrunk before it starts, so a rough mask works. |
| `max_size` | Cap on the shortest side, to save memory. -1 = full resolution (official). |

## What it's good at

These results come from our tests on a 16 GB card (RTX 4070 Ti SUPER), 120 frames of 1080p video in about 45s (SAM 3.1 included), about 10 GB of VRAM:

- **Hard backgrounds:** on curly hair in a dark room, about 6 times fewer frame-to-frame jumps than BiRefNet run frame by frame. The dark shoulder against the dark room stays clean.
- **Products:** the smoothest edges on a bouquet turning on black and on a wine glass, and it keeps a rose that only turns into view halfway through.
- **You choose the subject:** whatever SAM 3.1 finds for your words is what it keeps.
- **Watch for:** very thin bits past the outline, like lashes and flyaway strands. It smooths the outline and can drop them. On a plain background, a frame-by-frame remover (core BiRefNet) keeps them.

## Licence

Our code (`nodes.py`, `__init__.py`) is MIT (see `LICENSE`, `NOTICE.md`). `matanyone2/` and the weights are MatAnyone 2's, NTU S-Lab License 1.0, non-commercial (`LICENSE_MatAnyone2_S-Lab.txt`).
