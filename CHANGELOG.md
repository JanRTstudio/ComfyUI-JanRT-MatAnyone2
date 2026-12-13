# Changelog

## v0.1.0 (2026-12-11)

First release, from the JanRT Studio video on video background removal in ComfyUI:

- **Load MatAnyone 2** and **MatAnyone 2 Video Matte** (frames and one mask in, a mask per frame out, like core Remove Background).
- **The official code, unchanged** (pq-yang/MatAnyone2 @ `0079197a`). On our test clips the masks are identical to the official script's on every frame.
- **Key frame, both ways:** `mask_frame` starts from the frame where the subject is most visible and runs forward and backward.
- **Offline and checked:** the ImageNet download is switched off; the loader hashes the weights on first load and refuses anything but the official `matanyone2.pth`.
- **Example workflow:** `example_workflows/video_background_removal.json`, the video's demo.
