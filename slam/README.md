# PhysMap SLAM

The SLAM system of PhysMap. From an RGB-D sequence it builds, online, one Gaussian map that holds appearance, a DINOv3 feature and the physical parameters of the objects.

- **Tracking and mapping.** Generalized ICP tracks every frame, 3D Gaussians are optimised on keyframes, and the DINOv3 feature of each keyframe is distilled into the Gaussians.
- **Object map.** A separate process segments each keyframe, keeps one TSDF volume per object and estimates which object rests on which.
- **Physics map.** The PhysMap head runs on the DINOv3 feature of each keyframe, the Gaussians accumulate its outputs, and each object is fused from its Gaussians with a category prior.
- **Loop closure.** Loops are detected with the DINOv3 features and registered with the material probabilities of the map, then with generalized ICP.
- **Measurements.** A measured value of one object is propagated to the others with a Gaussian process, which also selects the next object to measure.

This folder needs the `model/` folder next to it (the head weights and the category prior).

## Setup

Install the environment of the [main README](../README.md), steps 1 to 3. Step 4 adds SAM 2, which gives the object masks where a dataset has no ground-truth instance masks (TUM, your own captures).

## Data

```bash
bash download_data.sh          # Replica (12 GB) and three TUM RGB-D sequences into data/
```

For ScanNet follow the [ScanNet](http://www.scan-net.org/) instructions and extract the frames of a scene to `data/Scannet/<scene>/` (`color/`, `depth/`, `pose/`). `REPLICA_ROOT`, `TUM_ROOT` and `SCANNET_ROOT` point the scripts to other folders.

Ground-truth instance masks (`MASK=gt`) are per-frame id maps in `<scene>/gt_instance`:

- Replica: built on the first run from the habitat meshes of the vMAP release (`VMAP_ROOT`, default `data/vMAP/vmap`).
- ScanNet: `bash utils/prepare_scannet_gt.sh` builds them from the official `<scene>_2d-instance-filt.zip` and `<scene>.aggregation.json`.

## Run

```bash
SCENES="room0" bash run_replica.sh
SCENES="rgbd_dataset_freiburg1_desk" bash run_tum.sh
SCENES="scene0059_00" bash run_scannet.sh
```

| Variable | Values | Meaning |
|---|---|---|
| `STAGE` | `geo`, `lang`, `physics` (default) | tracking and mapping only, + feature map, + object map and physics map |
| `MASK` | `gt`, `sam2` | instance masks of the object map |
| `EXP_ROOT` | folder | output root (default `experiments/`) |

The header of each script lists the other variables. A run writes to `<EXP_ROOT>/<scene>/<run>/`:

| File | Content |
|---|---|
| `metrics.txt` | trajectory error, FPS, PSNR / SSIM / LPIPS |
| `scene.ply`, `traj_est.txt` | the Gaussian map and the keyframe poses |
| `instances/` | objects, their meshes and the support graph |
| `instances/physics_online.json` | material, density, Young's modulus and Poisson's ratio of every object, with uncertainty |

With ground-truth masks every object is mapped as one. With SAM 2 masks one object is often mapped as several pieces. `python merge_objects.py <run>/instances` joins pieces that touch and have similar features and writes `physics_online_merged.json`. The object boundaries follow the SAM 2 masks, so the merged result can still split one object or join neighbouring ones.

## Measurement propagation

`utils/measurement.py` updates the estimates from measured values, on the files of a finished run or during mapping.

```python
from utils.measurement import MeasurementStore
store = MeasurementStore()
store.add_mass(object_id, mass_kg, volume_m3)
updated, _ = store.update(objects, object_features)       # objects of physics_online.json, features of physics_online_object_features.npz
next_ids, _ = store.select(objects, object_features, candidate_ids, k=1)
```

During mapping, `PHYS_MEASURE=reference.json` simulates the measurements with reference values (`{"<object id>": [log10 density, log10 E, nu]}`).

## Your own capture

Put the frames in `data/Custom/<scene>/` (`images/frame000000.png ...`, `depth/depth000000.png ...` in millimetres), set your camera in `configs/custom.txt` and run `SCENES="<scene>" bash run_custom.sh`. No camera poses are needed. With `--given_poses` the poses of `<dataset_path>/traj.txt` (one row-major 4 x 4 camera-to-world matrix per frame) replace the tracked ones.
