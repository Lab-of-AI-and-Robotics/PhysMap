# PhysMap model

The model of PhysMap that estimates physical parameters from appearance. It takes an image and gives, for every patch, the material and its density, Young's modulus and Poisson's ratio.

![example](examples/desk_physmap.png)

A frozen DINOv3 ViT-L/16 gives the patch features (the head works with this DINOv3 model only), a small head (4.4 MB) maps each feature to one of 15 materials and to the three values with their uncertainty, and a category prior fuses what the recognised object category is usually made of. In `slam/` the same head runs on the features of the map.

## Setup

Install the environment of the [main README](../README.md), steps 1 and 2. The head and the category embeddings are in `weights/`.

## Run

```bash
python predict_image.py examples/desk.jpg      # a frame of the TUM RGB-D dataset (CC BY 4.0)
python predict_image.py examples/lab.jpg       # a frame of our own capture
```

This writes a figure like the one above and the maps on the 48 x 48 patch grid to `out/`.

| Option | Effect |
|---|---|
| `--size 1536` | A finer grid (one patch is 16 pixels of the resized image) |
| `--mask object.png` | Also one estimate for the object under the mask (white = object) |
| `--no-prior` | The head alone, without the category prior |

## Use in your code

To use the model from your own program, import it as below.

```python
from physmap_model import PhysMap, CLASSES

model = PhysMap()                              # reads DINOV3_REPO and DINOV3_WEIGHTS
out = model.predict(image)                     # image: HxWx3 uint8 RGB
out["material"]                                # (48, 48) index into CLASSES
out["density"], out["young_modulus"], out["poisson_ratio"]   # kg/m^3, Pa, no unit
obj = model.predict_object(image, mask)        # one estimate for the masked object
```

## Limits

- The head was trained on objects. On walls, floors and ceilings the outputs are not reliable.
- A single view sees only one side of an object. In `slam/` the estimate of an object comes from all its views.
