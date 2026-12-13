"""MatAnyone 2 video matting (pq-yang, CVPR 2026) in ComfyUI. A small pinned node by JanRT Studio.

matanyone2/ is the official network and InferenceCore from github.com/pq-yang/MatAnyone2 @ 0079197a, unchanged
(NTU S-Lab License 1.0, non-commercial). MatAnyone2VideoMatte replays the official InferenceCore.process_video step
for step, with ComfyUI frames in and a MASK batch out: the subject's mask -> dilate r -> erode r (the official
gen_dilate/gen_erosion), n_warmup copies of the first frame, step(mask) + step(first_frame_pred) on it, first_frame_pred
during warm-up, plain step() after. mask_frame > 0 starts from that frame and runs forward and backward from it.
Weights: the official release matanyone2.pth (or a .safetensors of it) in models/matanyone2, hash-checked, loaded
weights-only. Offline: the ResNet ImageNet download is switched off (every weight comes from the checkpoint).
"""
import hashlib
import json
import logging
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import comfy.model_management as mm
import comfy.utils
import folder_paths

LOG = "[JanRT MatAnyone2]"
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # the official code keeps its absolute imports (matanyone2.*)
import matanyone2  # noqa: E402

if not os.path.abspath(matanyone2.__file__).startswith(HERE):  # another pack's copy got there first
    raise ImportError(f"another 'matanyone2' package is loaded ({matanyone2.__file__}); remove the other MatAnyone pack")
from matanyone2.model.matanyone2 import MatAnyone2  # noqa: E402
from matanyone2.inference.inference_core import InferenceCore  # noqa: E402
from matanyone2.utils.inference_utils import gen_dilate, gen_erosion  # noqa: E402
from matanyone2.utils.device import safe_autocast  # noqa: E402

folder_paths.add_model_folder_path("matanyone2", os.path.join(folder_paths.models_dir, "matanyone2"))

# The official release (github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth) and our safetensors
# copy of it (562/562 tensors equal, converted with torch.load(weights_only=True)). Any other file is refused.
KNOWN_SHA256 = {
    "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914": "matanyone2.pth (official v1.0.0, 141 MB)",
    "70d3bf1d85d0aaf2020f9ef3577239f4f83b77c2ba47fca1eebaaf872f9ad40f": "matanyone2.safetensors (same weights)",
}
VERIFIED = ".janrt_verified.json"


def weight_files():
    names = [f for f in folder_paths.get_filename_list("matanyone2") if f.lower().endswith((".pth", ".safetensors"))]
    if not names:
        logging.warning("%s no matanyone2.pth found. Looked in: %s", LOG, "; ".join(folder_paths.get_folder_paths("matanyone2")))
    return names


def check_weights(path):
    """Hash the file once (about a second), remember it beside the file, then re-check only its size and date."""
    st = os.stat(path)
    stamp = os.path.join(os.path.dirname(path), VERIFIED)
    try:
        with open(stamp, encoding="utf-8") as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    rec = seen.get(os.path.basename(path))
    if rec and rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime) and rec.get("sha256") in KNOWN_SHA256:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    if digest not in KNOWN_SHA256:
        raise ValueError(f"{LOG} {os.path.basename(path)}: SHA-256 {digest} is not the released MatAnyone 2 file. "
                         "Download matanyone2.pth from the official v1.0.0 release (link in the pack's README).")
    seen[os.path.basename(path)] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": digest}
    try:
        with open(stamp, "w", encoding="utf-8") as f:
            json.dump(seen, f, indent=1)
    except OSError:
        pass  # read-only folder: hash again next time


def official_cfg():
    """eval_matanyone_config.yaml + model/base.yaml as hydra composes them (without the hydra run keys)."""
    cfg = OmegaConf.load(os.path.join(HERE, "matanyone2", "config", "eval_matanyone_config.yaml"))
    for k in ("defaults", "hydra"):
        cfg.pop(k, None)
    cfg.model = OmegaConf.load(os.path.join(HERE, "matanyone2", "config", "model", "base.yaml"))
    cfg.model.pretrained_resnet = False  # no ImageNet download at build time: every weight comes from the checkpoint
    return cfg


class JanRTLoadMatAnyone2:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (weight_files(), {"tooltip": "matanyone2.pth from the official release, in models/matanyone2"})}}

    @classmethod
    def VALIDATE_INPUTS(cls, model_name):
        return True  # a name saved on Windows (with \) still loads elsewhere

    RETURN_TYPES = ("MATANYONE2_MODEL",)
    FUNCTION = "load"
    CATEGORY = "JanRT/background removal"

    def load(self, model_name):
        path = folder_paths.get_full_path_or_raise("matanyone2", model_name.replace("\\", "/"))
        check_weights(path)
        sd = comfy.utils.load_torch_file(path, safe_load=True)  # .pth: torch.load(weights_only=True)
        net = MatAnyone2(official_cfg(), single_object=True).eval()
        net.load_weights(sd)
        return (net,)


class JanRTMatAnyone2VideoMatte:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "matanyone2_model": ("MATANYONE2_MODEL",),
            "images": ("IMAGE", {"tooltip": "the video's frames, in order"}),
            "mask": ("MASK", {"tooltip": "the subject's mask (white = keep), e.g. from SAM 3.1. One mask, or one per frame: "
                                         "then the one at mask_frame is used"}),
            "mask_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                                   "tooltip": "the frame the mask belongs to. Pick the frame where the subject is most visible: "
                                              "above 0, it runs forward and backward from there"}),
            "n_warmup": ("INT", {"default": 10, "min": 0, "max": 100, "tooltip": "official 10: that frame repeated to settle the memory"}),
            "r_erode": ("INT", {"default": 10, "min": 0, "max": 100, "tooltip": "official 10: shrinks the mask's edge before it starts"}),
            "r_dilate": ("INT", {"default": 10, "min": 0, "max": 100, "tooltip": "official 10: grows the mask's edge before it starts"}),
            "max_size": ("INT", {"default": -1, "min": -1, "max": 4096, "tooltip": "cap on the shortest side; -1 = full resolution (official)"}),
        }}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    CATEGORY = "JanRT/background removal"

    @torch.inference_mode()
    def run(self, matanyone2_model, images, mask, mask_frame, n_warmup, r_erode, r_dilate, max_size):
        dev = mm.get_torch_device()
        n = images.shape[0]
        k = min(mask_frame, n - 1)
        m = mask[min(k, mask.shape[0] - 1)] if mask.shape[0] > 1 else mask[0]
        if tuple(m.shape) != tuple(images.shape[1:3]):
            raise ValueError(f"{LOG} the mask is {tuple(m.shape)}, the frames are {tuple(images.shape[1:3])}: they must match")
        matanyone2_model.to(dev)
        try:
            with safe_autocast():
                if k == 0:
                    return (self._run(matanyone2_model, images, m, n_warmup, r_erode, r_dilate, max_size, dev),)
                fwd = self._run(matanyone2_model, images[k:], m, n_warmup, r_erode, r_dilate, max_size, dev)
                bwd = self._run(matanyone2_model, images[:k + 1].flip(0), m, n_warmup, r_erode, r_dilate, max_size, dev)
                return (torch.cat([bwd.flip(0)[:k], fwd], 0),)
        finally:
            matanyone2_model.to(mm.unet_offload_device())
            mm.soft_empty_cache()

    def _run(self, model, images, first_mask, n_warmup, r_erode, r_dilate, max_size, dev):
        proc = InferenceCore(model, cfg=model.cfg, device=dev)
        N, H, W, _ = images.shape
        # frames as the official reader gives them: RGB uint8 values as float, TCHW
        vframes = (images[..., :3] * 255).round().permute(0, 3, 1, 2).float()
        vframes = torch.cat([vframes[:1].repeat(n_warmup, 1, 1, 1), vframes], 0)
        new_h, new_w = H, W
        if max_size > 0 and min(H, W) > max_size:
            new_h, new_w = int(H / min(H, W) * max_size), int(W / min(H, W) * max_size)
            vframes = F.interpolate(vframes, size=(new_h, new_w), mode="area")
        m = (first_mask.cpu().numpy() * 255).round().astype(np.uint8).astype(np.float32)
        if r_dilate > 0:
            m = gen_dilate(m, r_dilate, r_dilate)
        if r_erode > 0:
            m = gen_erosion(m, r_erode, r_erode)
        mask = torch.from_numpy(m).float().to(dev)
        if (new_h, new_w) != (H, W):
            mask = F.interpolate(mask[None, None], size=(new_h, new_w), mode="nearest")[0, 0]
        out = []
        pbar = comfy.utils.ProgressBar(len(vframes))
        for ti in range(len(vframes)):
            mm.throw_exception_if_processing_interrupted()
            image = (vframes[ti] / 255.0).float().to(dev)
            if ti == 0:
                prob = proc.step(image, mask, objects=[1])
                prob = proc.step(image, first_frame_pred=True)
            elif ti <= n_warmup:
                prob = proc.step(image, first_frame_pred=True)
            else:
                prob = proc.step(image)
            pha = proc.output_prob_to_mask(prob).float()
            if ti > n_warmup - 1:
                out.append(pha.cpu())
            pbar.update(1)
        alpha = torch.stack(out, 0)
        if (new_h, new_w) != (H, W):
            alpha = F.interpolate(alpha[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        return alpha.clamp(0, 1)


NODE_CLASS_MAPPINGS = {"JanRTLoadMatAnyone2": JanRTLoadMatAnyone2, "JanRTMatAnyone2VideoMatte": JanRTMatAnyone2VideoMatte}
NODE_DISPLAY_NAME_MAPPINGS = {"JanRTLoadMatAnyone2": "Load MatAnyone 2", "JanRTMatAnyone2VideoMatte": "MatAnyone 2 Video Matte"}
