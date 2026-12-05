# PhysMap demo

An interactive viewer of three rooms: two Replica rooms and our own capture of a lab room. You can drag, press and pull the objects with the mouse, and they respond with the density, Young's modulus and Poisson's ratio that PhysMap estimated. The same scenes run in the browser on the [project page](https://lab-of-ai-and-robotics.github.io/PhysMap/).

The physical parameters are those estimated by PhysMap. To show the simulation clearly, the Gaussian maps of the two Replica rooms are trained on dense views rendered from the ground-truth meshes, and the floor and the surfaces hidden under the objects are filled in. In the real room the map comes from a PhysMap SLAM run, where the movable objects were selected by hand, the pieces of one object were joined and the map was cleaned for display.

## Setup

Install the environment of the [main README](../README.md), step 1. The viewer needs an NVIDIA GPU and a display.

Download the three scenes and unpack them into `demo/data/`:

```bash
mkdir -p data
for s in room_0 office_1 real; do
  wget https://github.com/Lab-of-AI-and-Robotics/PhysMap/releases/download/demo_data/physmap_demo_$s.tar.gz
  tar -xzf physmap_demo_$s.tar.gz -C data
done
```

The two Replica scenes are derived from the [Replica dataset](https://github.com/facebookresearch/Replica-Dataset) and fall under its license.

## Run

```bash
python viewer.py                      # room_0
SCENE=office_1 python viewer.py
SCENE=real python viewer.py           # our capture
```

## Controls

| Input | Action |
|---|---|
| Left-drag on an object | Slide it along the floor. Hold Shift to lift it. |
| Left-drag on a cushion or the plush toy | Press it. Hold Shift to move it. |
| Left-drag on a blanket | Pull it. Hold Shift to lift it. |
| Left-drag elsewhere | Orbit |
| Right- or middle-drag | Pan |
| Wheel | Zoom |

Hovering over an object shows its estimates.

Keys: `1` to `4` views, `w` `x` zoom, `[` `]` press force, Space pause, `r` reset, `t` stage times, `s` screenshot, `v` record an mp4, `h` help, `q` quit.
