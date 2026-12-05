"""Category prior of PhysMap.

A surface feature alone cannot tell what is inside an object: a fabric cushion and a fabric sofa look alike, and their stiffness
differs by orders of magnitude. PhysMap therefore reads an object category from the same DINOv3 feature (cosine similarity to the text
embeddings of VOCAB, which lie in the DINOv3 patch space through Talk2DINO) and looks up what that category is usually made of:

  TABLE[category] = (material weights, range of log10 E [Pa], range of log10 density [kg/m^3])

The head's prediction and this prior are then fused (physmap_model.py):
  material   posterior  ~  p_head(material | feature) x p(material | category)
  values     precision-weighted mean of the head's Gaussian (mean, calibrated sigma) and the prior's Gaussian (range centre, half width)

The text embeddings are stored in weights/category_text.npz, so no text encoder is needed at inference. They are the mean over
TEMPLATES of the Talk2DINO (dinov3_vitl_mlp_infonce) projection of CLIP ViT-B/16 text features, L2-normalised."""
import numpy as np

CLASSES = ["aluminum", "steel_heavy", "bronze_brass", "plastic", "wood", "cardboard_paper", "glass", "fabric", "leather", "rubber",
           "ceramic", "stone", "concrete", "organic", "foam"]
TEMPLATES = ["a photo of a {}", "a {} in a room", "a close-up photo of a {}", "an indoor scene with a {}", "the {}"]
TOP_K = 5              # categories kept per feature
TEMPERATURE = 0.01     # softmax temperature of the cosine similarities
PARENT_CONTRAST = 0.7  # share of the supporting object's similarity that is subtracted (a book on a table reads less like a table)
EPS = 0.01             # weight of the materials a category does not list

# category: (material weights, log10 E range, log10 density range)
TABLE = {
    "sofa":          ({"fabric": .7, "leather": .3}, (5.5, 7.7), (2.1, 2.6)),
    "armchair":      ({"fabric": .6, "leather": .3, "wood": .1}, (5.5, 7.7), (2.1, 2.6)),
    "chair":         ({"wood": .4, "fabric": .25, "plastic": .2, "leather": .1, "aluminum": .05}, (6.0, 10.5), (2.3, 3.0)),
    "stool":         ({"wood": .5, "fabric": .25, "plastic": .15, "aluminum": .1}, (6.0, 10.5), (2.3, 3.0)),
    "ottoman":       ({"foam": .4, "fabric": .4, "leather": .2}, (5.0, 7.0), (2.0, 2.5)),
    "bench":         ({"wood": .7, "fabric": .2, "aluminum": .1}, (8.0, 10.5), (2.5, 3.0)),
    "table":         ({"wood": .7, "glass": .15, "aluminum": .1, "plastic": .05}, (9.0, 10.8), (2.6, 3.0)),
    "coffee table":  ({"wood": .7, "glass": .2, "aluminum": .1}, (9.0, 10.8), (2.6, 3.0)),
    "side table":    ({"wood": .7, "glass": .15, "aluminum": .15}, (9.0, 10.8), (2.6, 3.0)),
    "desk":          ({"wood": .8, "aluminum": .1, "plastic": .1}, (9.0, 10.5), (2.6, 3.0)),
    "nightstand":    ({"wood": .9, "plastic": .1}, (9.0, 10.5), (2.6, 3.0)),
    "cabinet":       ({"wood": .8, "aluminum": .1, "plastic": .1}, (9.0, 10.5), (2.6, 3.0)),
    "shelf":         ({"wood": .7, "aluminum": .2, "plastic": .1}, (9.0, 10.8), (2.6, 3.0)),
    "bookshelf":     ({"wood": .9, "aluminum": .1}, (9.0, 10.5), (2.6, 3.0)),
    "cushion":       ({"foam": .7, "fabric": .25, "leather": .05}, (4.0, 5.7), (1.6, 2.1)),
    "pillow":        ({"foam": .7, "fabric": .3}, (4.0, 5.7), (1.6, 2.1)),
    "blanket":       ({"fabric": .95}, (4.5, 6.0), (1.9, 2.5)),
    "mattress":      ({"foam": .8, "fabric": .2}, (4.0, 5.7), (1.6, 2.1)),
    "bed":           ({"fabric": .7, "wood": .3}, (4.5, 6.5), (1.9, 2.5)),
    "curtain":       ({"fabric": .95}, (5.0, 6.5), (2.0, 2.5)),
    "rug":           ({"fabric": .95}, (5.5, 7.0), (2.3, 2.6)),
    "towel":         ({"fabric": .95}, (4.5, 6.0), (2.0, 2.5)),
    "clothes":       ({"fabric": .9, "leather": .1}, (4.5, 6.0), (2.0, 2.5)),
    "bag":           ({"fabric": .5, "leather": .3, "plastic": .2}, (6.0, 8.0), (2.3, 2.8)),
    "backpack":      ({"fabric": .7, "leather": .1, "plastic": .2}, (6.0, 8.0), (2.3, 2.8)),
    "shoes":         ({"leather": .5, "fabric": .3, "rubber": .2}, (6.0, 8.0), (2.5, 3.0)),
    "lamp":          ({"fabric": .35, "aluminum": .25, "glass": .2, "plastic": .2}, (8.0, 10.5), (2.4, 3.0)),
    "ceiling light": ({"glass": .4, "aluminum": .3, "plastic": .3}, (9.0, 11.0), (2.8, 3.4)),
    "blinds":        ({"plastic": .5, "aluminum": .3, "fabric": .2}, (8.5, 10.5), (2.6, 3.0)),
    "window":        ({"glass": .8, "wood": .1, "aluminum": .1}, (10.0, 11.0), (3.3, 3.5)),
    "door":          ({"wood": .8, "aluminum": .1, "glass": .1}, (9.0, 10.5), (2.6, 3.0)),
    "mirror":        ({"glass": .9}, (10.0, 11.0), (3.3, 3.5)),
    "picture frame": ({"wood": .4, "cardboard_paper": .3, "glass": .2, "aluminum": .1}, (8.5, 10.5), (2.5, 3.0)),
    "whiteboard":    ({"plastic": .5, "aluminum": .3, "glass": .2}, (9.0, 10.5), (2.6, 3.0)),
    "television":    ({"plastic": .6, "glass": .3, "aluminum": .1}, (9.5, 11.0), (2.8, 3.2)),
    "monitor":       ({"plastic": .7, "glass": .3}, (9.5, 11.0), (2.8, 3.2)),
    "keyboard":      ({"plastic": .9}, (9.0, 9.7), (2.9, 3.1)),
    "book":          ({"cardboard_paper": .9, "leather": .1}, (8.0, 9.7), (2.7, 3.0)),
    "box":           ({"cardboard_paper": .7, "plastic": .2, "wood": .1}, (8.0, 9.7), (2.3, 2.9)),
    "cardboard box": ({"cardboard_paper": .95}, (8.0, 9.5), (2.3, 2.8)),
    "tissue box":    ({"cardboard_paper": .8, "plastic": .2}, (8.0, 9.5), (2.3, 2.8)),
    "basket":        ({"organic": .5, "plastic": .3, "aluminum": .2}, (8.0, 9.5), (2.5, 3.0)),
    "laundry basket": ({"plastic": .8, "organic": .2}, (8.5, 9.7), (2.8, 3.0)),
    "trash bin":     ({"plastic": .7, "aluminum": .3}, (8.5, 10.5), (2.9, 3.4)),
    "bottle":        ({"plastic": .5, "glass": .5}, (9.0, 11.0), (2.9, 3.4)),
    "vase":          ({"ceramic": .6, "glass": .3, "stone": .1}, (9.5, 11.0), (3.3, 3.5)),
    "potted plant":  ({"organic": .8, "ceramic": .2}, (6.5, 8.0), (2.5, 3.0)),
    "plant stand":   ({"wood": .5, "aluminum": .5}, (9.0, 11.0), (2.6, 3.4)),
    "pot":           ({"ceramic": .6, "plastic": .2, "aluminum": .2}, (9.0, 11.0), (3.0, 3.4)),
    "plate":         ({"ceramic": .8, "glass": .1, "plastic": .1}, (9.5, 11.0), (3.3, 3.5)),
    "bowl":          ({"ceramic": .7, "glass": .2, "plastic": .1}, (9.5, 11.0), (3.3, 3.5)),
    "cup":           ({"ceramic": .7, "glass": .2, "plastic": .1}, (9.5, 11.0), (3.3, 3.5)),
    "candle":        ({"organic": .9}, (6.0, 7.0), (2.9, 3.0)),
    "clock":         ({"plastic": .6, "aluminum": .2, "wood": .2}, (9.0, 11.0), (2.9, 3.4)),
    "scale":         ({"plastic": .6, "glass": .2, "aluminum": .2}, (9.0, 11.0), (2.9, 3.4)),
    "refrigerator":  ({"steel_heavy": .8, "plastic": .2}, (10.0, 11.5), (3.3, 3.9)),
    "microwave":     ({"steel_heavy": .7, "plastic": .3}, (10.0, 11.5), (3.3, 3.9)),
    "toaster":       ({"steel_heavy": .7, "plastic": .3}, (10.0, 11.5), (3.3, 3.9)),
    "toaster oven":  ({"steel_heavy": .8, "glass": .2}, (10.0, 11.5), (3.3, 3.9)),
    "sink":          ({"ceramic": .6, "steel_heavy": .4}, (10.0, 11.5), (3.3, 3.9)),
    "toilet":        ({"ceramic": .95}, (10.0, 11.0), (3.3, 3.5)),
    "bathtub":       ({"ceramic": .6, "plastic": .4}, (10.0, 11.0), (3.0, 3.5)),
    "dish rack":     ({"steel_heavy": .6, "plastic": .4}, (9.5, 11.5), (2.9, 3.9)),
    "guitar":        ({"wood": .9}, (9.0, 10.5), (2.6, 2.9)),
    "guitar case":   ({"plastic": .5, "fabric": .5}, (8.0, 9.5), (2.5, 3.0)),
    "bicycle":       ({"aluminum": .6, "steel_heavy": .4}, (10.5, 11.5), (3.4, 3.9)),
    "ball":          ({"rubber": .7, "leather": .3}, (6.0, 7.5), (2.0, 3.0)),
    "toy":           ({"plastic": .5, "rubber": .3, "fabric": .2}, (6.0, 9.5), (2.0, 3.0)),
    "crate":         ({"aluminum": .5, "plastic": .3, "wood": .2}, (9.0, 11.0), (2.6, 3.5)),
    "pallet":        ({"wood": .8, "plastic": .2}, (9.5, 10.5), (2.6, 3.0)),
    "container":     ({"steel_heavy": .5, "plastic": .5}, (9.0, 11.5), (2.9, 3.9)),
    "drum":          ({"steel_heavy": .6, "plastic": .4}, (9.0, 11.5), (2.9, 3.9)),
    "bucket":        ({"plastic": .8, "aluminum": .2}, (9.0, 10.8), (2.9, 3.4)),
    "traffic cone":  ({"rubber": .6, "plastic": .4}, (7.0, 9.5), (2.9, 3.1)),
    "ladder":        ({"aluminum": .7, "wood": .3}, (10.0, 11.0), (2.6, 3.4)),
    "railing":       ({"steel_heavy": .6, "aluminum": .3, "wood": .1}, (10.0, 11.5), (2.6, 3.9)),
    "statue":        ({"stone": .5, "bronze_brass": .3, "ceramic": .2}, (10.0, 11.3), (3.2, 3.9)),
    "fruit":         ({"organic": .95}, (6.0, 7.5), (2.9, 3.1)),
    "spatula":       ({"plastic": .5, "steel_heavy": .3, "wood": .2}, (9.0, 11.5), (2.9, 3.9)),
    "spoon":         ({"steel_heavy": .7, "plastic": .3}, (9.0, 11.5), (2.9, 3.9)),
    "fork":          ({"steel_heavy": .8, "plastic": .2}, (9.0, 11.5), (2.9, 3.9)),
    "cutting board": ({"wood": .7, "plastic": .3}, (9.0, 10.5), (2.6, 3.0)),
}
VOCAB = list(TABLE)

# range of Poisson's ratio per material. A category's range mixes these by its material weights.
NU_BY_MAT = {"aluminum": (0.30, 0.36), "steel_heavy": (0.27, 0.33), "bronze_brass": (0.31, 0.36), "plastic": (0.33, 0.45),
             "wood": (0.25, 0.45), "cardboard_paper": (0.20, 0.35), "glass": (0.18, 0.25), "fabric": (0.20, 0.45),
             "leather": (0.40, 0.49), "rubber": (0.45, 0.49), "ceramic": (0.18, 0.30), "stone": (0.15, 0.30),
             "concrete": (0.15, 0.25), "organic": (0.30, 0.45), "foam": (0.30, 0.40)}
HW_MIN = dict(log_e=0.3, log_density=0.15, nu=0.03)   # smallest half width of a fused prior


def _nu_range(w):
    """material weights -> (centre, half width) of Poisson's ratio: the weighted ranges, widened by the spread of their centres"""
    z = sum(w.values()); mid = {k: (NU_BY_MAT[k][0] + NU_BY_MAT[k][1]) / 2 for k in w}
    c = sum(v / z * mid[k] for k, v in w.items()); hw = sum(v / z * (NU_BY_MAT[k][1] - NU_BY_MAT[k][0]) / 2 for k, v in w.items())
    spread = np.sqrt(sum(v / z * (mid[k] - c) ** 2 for k, v in w.items()))
    return float(c), float(max(HW_MIN["nu"], hw + spread))


def table_arrays():
    """the table as arrays over VOCAB: material prior (V, 15) and centre / half width (V,) of log10 E, log10 density and nu"""
    pm = np.full((len(VOCAB), len(CLASSES)), EPS); out = {k: np.zeros(len(VOCAB)) for k in ("e_c", "e_hw", "r_c", "r_hw", "nu_c", "nu_hw")}
    for i, name in enumerate(VOCAB):
        w, er, rr = TABLE[name]
        for k, v in w.items(): pm[i, CLASSES.index(k)] += v
        out["e_c"][i], out["e_hw"][i] = (er[0] + er[1]) / 2, (er[1] - er[0]) / 2
        out["r_c"][i], out["r_hw"][i] = (rr[0] + rr[1]) / 2, (rr[1] - rr[0]) / 2
        out["nu_c"][i], out["nu_hw"][i] = _nu_range(w)
    out["material"] = pm / pm.sum(1, keepdims=True)
    return {k: v.astype(np.float32) for k, v in out.items()}
