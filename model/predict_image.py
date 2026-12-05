"""PhysMap on one image: maps of the material, density, Young's modulus and Poisson's ratio.

  python predict_image.py examples/room.jpg                      maps on the patch grid -> out/room_physmap.png, out/room_physmap.npz
  python predict_image.py examples/room.jpg --mask sofa.png      also one estimate for the object under the mask (white = object)
  python predict_image.py examples/room.jpg --no-prior           the head alone, without the category prior
  python predict_image.py examples/room.jpg --size 1536          a finer grid (96 x 96 patches instead of 48 x 48)

DINOv3 is needed: --dinov3-repo / --dinov3-weights, or the environment variables DINOV3_REPO / DINOV3_WEIGHTS (see README.md)."""
import argparse, json, os

import numpy as np
from PIL import Image

import prior as PR
from physmap_model import PhysMap, CLASSES

COLORS = np.array([[168, 178, 189], [84, 96, 112], [196, 148, 62], [66, 133, 244], [150, 99, 56], [214, 182, 128], [128, 222, 234], [229, 115, 160],
                   [121, 68, 44], [38, 38, 38], [244, 236, 220], [124, 124, 124], [176, 170, 160], [76, 175, 80], [255, 193, 7]], np.uint8)   # one colour per material


def figure(image, out, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    H, W = image.shape[:2]; up = lambda a, mode: np.asarray(Image.fromarray(a).resize((W, H), mode))
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.2 * H / W + 1.6), constrained_layout=True); fig.suptitle(title, fontsize=13)
    ax[0, 0].imshow(image); ax[0, 0].set_title("input")
    mat = out["material"]; ax[0, 1].imshow((0.75 * up(COLORS[mat], Image.NEAREST) + 0.25 * image).astype(np.uint8)); ax[0, 1].set_title("material")
    seen = np.unique(mat); ax[0, 1].legend(handles=[Patch(color=COLORS[i] / 255, label=CLASSES[i].replace("_", " ")) for i in seen], loc="lower left", fontsize=8, framealpha=0.85)
    cat = out["category"]; top = [i for i in np.argsort(-np.bincount(cat.ravel(), minlength=len(PR.VOCAB)))[:10] if (cat == i).any()]
    cmap = plt.get_cmap("tab10"); cimg = np.full((*cat.shape, 3), 235, np.uint8)
    for k, i in enumerate(top): cimg[cat == i] = (np.array(cmap(k)[:3]) * 255).astype(np.uint8)
    ax[0, 2].imshow((0.75 * up(cimg, Image.NEAREST) + 0.25 * image).astype(np.uint8)); ax[0, 2].set_title("category read from the feature (10 most frequent)")
    ax[0, 2].legend(handles=[Patch(color=cmap(k), label=PR.VOCAB[i]) for k, i in enumerate(top)], loc="lower left", fontsize=8, framealpha=0.85)
    for a, key, name, log in ((ax[1, 0], "density", "density [kg/m$^3$]", True), (ax[1, 1], "young_modulus", "Young's modulus [Pa]", True), (ax[1, 2], "poisson_ratio", "Poisson's ratio", False)):
        v = np.log10(out[key]) if log else out[key]; v = np.asarray(Image.fromarray(v.astype(np.float32)).resize((W, H), Image.BILINEAR))
        im = a.imshow(v, cmap="viridis"); a.set_title(name); cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02)
        if log: cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{10 ** x:.3g}"))
    for a in ax.ravel(): a.axis("off")
    fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("--mask", help="image of the object mask (white = object): prints one estimate for the object")
    ap.add_argument("--parent-mask", help="mask of the object it rests on")
    ap.add_argument("--no-prior", action="store_true", help="the head alone"); ap.add_argument("--size", type=int, default=768, help="side the image is resized to (multiple of 16)")
    ap.add_argument("--out", default="out"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--dinov3-repo"); ap.add_argument("--dinov3-weights"); ap.add_argument("--head", help="checkpoint of the head (default: weights/physmap_head.pt)")
    a = ap.parse_args()
    assert a.size % 16 == 0, "--size must be a multiple of 16"
    image = np.asarray(Image.open(a.image).convert("RGB")); os.makedirs(a.out, exist_ok=True); name = os.path.splitext(os.path.basename(a.image))[0]
    model = PhysMap(a.dinov3_repo, a.dinov3_weights, a.head, a.device)
    out = model.predict(image, prior=not a.no_prior, size=a.size)
    np.savez_compressed(f"{a.out}/{name}_physmap.npz", classes=np.array(CLASSES), categories=np.array(PR.VOCAB), **out)
    figure(image, out, f"{a.out}/{name}_physmap.png", f"PhysMap, {out['material'].shape[0]} x {out['material'].shape[1]} patches" + (", head alone" if a.no_prior else ", head + category prior"))
    share = np.bincount(out["material"].ravel(), minlength=len(CLASSES)) / out["material"].size
    print("materials: " + ", ".join(f"{CLASSES[i]} {100 * share[i]:.0f}%" for i in np.argsort(-share) if share[i] >= 0.01))
    print(f"-> {a.out}/{name}_physmap.png, {a.out}/{name}_physmap.npz")
    if a.mask:
        load = lambda p: np.asarray(Image.open(p).convert("L").resize(image.shape[1::-1], Image.NEAREST)) > 127
        obj = model.predict_object(image, load(a.mask), load(a.parent_mask) if a.parent_mask else None, prior=not a.no_prior, size=a.size)
        print(f"object: {obj['material']}, density {obj['density']:.0f} kg/m^3, E {obj['young_modulus']:.3g} Pa, nu {obj['poisson_ratio']:.2f}, category {obj['category'][0][0]} ({obj['patches']} patches)")
        json.dump(obj, open(f"{a.out}/{name}_object.json", "w"), indent=1); print(f"-> {a.out}/{name}_object.json")


if __name__ == "__main__":
    main()
