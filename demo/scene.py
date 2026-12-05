"""Per-scene constants of the demo viewer. SCENE selects the scene (room_0, office_1 or real), PHYSMAP_DATA the data folder
(default: data/ next to this file). A scene's data:
  data/<scene>/map.pt        Gaussians (means, quats, scales, opacities, colors), their object label and the object names
  data/<scene>/groups.json   bounding box of every movable object
  data/<scene>/capture_path.json   (captures only) camera positions of the capture and how far the eye may leave them
  data/<scene>/physics/      objects.json (PhysMap's estimates per object), convex colliders, static colliders, tetrahedra of the
                             deformable objects, cloth meshes
Keys:
  floor_plane   height of the floor plane
  room          x0, x1, y0, y1 of the wall planes if the room is a rectangle along the axes, else None
  mesh_box      bounding box of the scan
  rest_on       hand-set supports: "world" = held in place until grabbed
  supports      False: no object rides on another one, every object rests on the static collider (the real capture)
  collider_scale  scale of an object's collider around its centre
  room_c, eye_z, eye_poly, presets   camera: orbit centre, height range, allowed region (convex polygon), views (eye, target)
  grade         display gain and gamma ("gain,gamma": colour = (colour x gain) ^ gamma)
  cloth_hide_fill  cloths whose fill Gaussians (the surface that was hidden under them) vanish when the cloth is taken up"""
import os

SCENE = os.environ.get("SCENE", "room_0")
_C = {
    "room_0": dict(
        floor_plane=-1.50, room=(-0.84, 6.71, -1.13, 3.31), mesh_box=((-0.879, -1.186, -1.527), (6.885, 3.512, 1.28)),
        rest_on={"blanket86": "sofa77", "lamp6": "world", "book85": "world", "book3": "book85", "book4": "book3", "plate65": "world", "candle79": "world", "vase45": "world"}, room_c=(3.0, 1.1), eye_z=(-1.35, 1.0),
        presets=[([0.1, 1.1, -0.25], [3.6, 1.0, -1.15]), ([5.0, 1.1, -0.1], [2.6, 1.1, -1.2]), ([3.0, 0.2, 2.6], [3.0, 1.15, -1.5]), ([3.3, 1.0, -0.6], [1.8, 1.1, -1.25])],
        grade="1,1"),
    "office_1": dict(
        floor_plane=-1.045, room=None, mesh_box=((-1.82, -1.58, -1.06), (2.99, 2.52, 1.75)),
        collider_scale={"pillow3": 0.88}, room_c=(1.0, 0.6), eye_z=(-0.9, 1.4),
        rest_on={"pillow45": "world", "blanket12": "world", "blanket44": "world", "cloth43": "chair40", "thing32": "chair40",
                 "tissue1": "world", "organizer7": "world", "monitor29": "world", "panel35": "world", "thing6": "world"},
        presets=[([2.46, 1.7, 0.5], [0.99, 0.66, -0.7]), ([0.02, -0.04, 0.5], [1.48, 1.01, -0.7]), ([1.82, 0.02, 0.5], [1.06, 1.08, -0.7]), ([0.65, 1.64, 0.5], [1.41, 0.59, -0.7])],
        eye_poly=[[0.94, 2.11], [-1.21, 0.32], [-0.94, -0.45], [-0.7, -0.81], [0.32, -0.63], [0.62, -0.43], [1.33, 0.05], [2.5, 0.87], [2.38, 1.2], [2.18, 1.5], [1.72, 2.15], [1.07, 2.2]],
        grade="2.0,0.75", cloth_hide_fill=("blanket12", "blanket44", "blanket31", "blanket17", "cloth43")),
    "real": dict(
        floor_plane=-0.25, room=None, mesh_box=((-1.1, -3.1, -0.3), (7.6, 5.9, 3.3)), rest_on={}, supports=False,
        room_c=(3.2, 1.4), eye_z=(0.3, 3.0),
        presets=[([3.4, 0.0, 1.75], [1.3, 1.4, 0.55]), ([3.4, 1.15, 1.55], [3.4, 3.6, 0.45]), ([2.6, -1.2, 2.9], [2.6, 2.6, 0.3]), ([0.45, 3.55, 1.25], [-0.13, 4.2, 0.72])],
        grade="1.35,0.85"),
}
if SCENE not in _C:
    raise SystemExit(f"unknown SCENE {SCENE}: one of {', '.join(_C)}")
C = _C[SCENE]
DATA = os.environ.get("PHYSMAP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
OUT = os.path.join(DATA, SCENE); MAP = MAP_FINAL = os.path.join(OUT, "map.pt")
if not os.path.exists(MAP):
    raise SystemExit(f"{MAP} not found: download the data of {SCENE} first (see README.md)")
