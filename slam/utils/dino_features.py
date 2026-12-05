"""DINOv3 patch features of a frame, and Talk2DINO text features in the same space.

vision: DINOv3 ViT-L/16 patch tokens (1024-D), the backbone of ../model (needs DINOV3_REPO and DINOV3_WEIGHTS, see README.md).
        extract() resizes the RGB frame to 768 x 768 and returns a (1024, 48, 48) float16 CPU tensor.
text:   Talk2DINO (CLIP ViT-B/16 text encoder -> projection to the DINOv3 patch space), so that a text query can be compared with
        the features of the map. Needs TALK2DINO_REPO (clone of github.com/lorebianchi98/Talk2DINO with
        weights/dinov3_vitl_mlp_infonce.pth) and the clip package. Only the evaluation of the feature map and text queries use it.
"""
import os
import sys

import torch
import torch.nn.functional as F

import utils.physics_map   # noqa: F401, puts ../model on sys.path
from physmap_model import load_dinov3, MEAN, STD

INPUT_SIZE = 768   # 48 x 48 patches of 16 pixels

_VISION = None
_NORM = None
_TEXT = None   # (CLIP model, Talk2DINO projection)


def feature_shape():
    """Shape of the output of extract(), without loading the model (the main process only sizes shared buffers with it)."""
    g = INPUT_SIZE // 16
    return (1024, g, g)


@torch.no_grad()
def extract(image):
    """HxWx3 RGB (0..255) numpy array -> (1024, 48, 48) float16 CPU tensor."""
    global _VISION, _NORM
    if _VISION is None:
        _VISION = load_dinov3(device="cuda")
        _NORM = (torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1), torch.tensor(STD, device="cuda").view(1, 3, 1, 1))
    x = torch.from_numpy(image).cuda().permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False)
    x = (x - _NORM[0]) / _NORM[1]
    patches = _VISION.forward_features(x.to(torch.bfloat16))["x_norm_patchtokens"]   # (1, 2304, 1024)
    g = INPUT_SIZE // 16
    return patches.reshape(g, g, -1).permute(2, 0, 1).half().cpu()


def text_available():
    """True if the Talk2DINO text encoder can be loaded (TALK2DINO_REPO is set and its weight file exists)."""
    repo = os.environ.get("TALK2DINO_REPO", "")
    return bool(repo) and os.path.isfile(os.path.join(repo, "weights", "dinov3_vitl_mlp_infonce.pth"))


@torch.no_grad()
def get_text_features(prompts):
    """list of strings -> (N, 1024) unit-norm float32 CUDA tensor in the DINOv3 patch space."""
    global _TEXT
    import clip
    if _TEXT is None:
        repo = os.environ["TALK2DINO_REPO"]
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from src.model import ProjectionLayer
        proj = ProjectionLayer.from_config(os.path.join(repo, "configs", "dinov3_vitl_mlp_infonce.yaml"))
        proj.load_state_dict(torch.load(os.path.join(repo, "weights", "dinov3_vitl_mlp_infonce.pth"), "cpu"))
        clip_model, _ = clip.load("ViT-B/16", device="cuda")
        _TEXT = (clip_model.eval(), proj.cuda().eval())
    clip_model, proj = _TEXT
    txt = proj.project_clip_txt(clip_model.encode_text(clip.tokenize(prompts).cuda()).float())
    return txt / torch.clamp(txt.norm(dim=-1, keepdim=True), min=1e-8)
