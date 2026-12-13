"""ComfyUI-JanRT-MatAnyone2: MatAnyone 2 video matting (pq-yang, CVPR 2026; NTU S-Lab License 1.0, non-commercial) in
ComfyUI. A small pinned node by JanRT Studio: give it the subject's mask on one frame (e.g. from core SAM 3.1), it carries
a soft matte through the clip. Weights: the official matanyone2.pth in models/matanyone2."""
import logging

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError as e:  # keep ComfyUI starting; say what to fix
    logging.error("[JanRT MatAnyone2] not loaded: %s. Run  python -m pip install -r custom_nodes/ComfyUI-JanRT-MatAnyone2/requirements.txt  "
                  "with ComfyUI's Python.", e)
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
