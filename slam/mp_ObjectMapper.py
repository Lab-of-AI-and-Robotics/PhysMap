"""Object mapping process: instance masks (SAM2 or GT), per-object TSDF, mask matching and the support graph.

Like mp_Tracker / mp_Mapper this is its own process. The mapper only talks to ObjectMapper
(enqueue / phys_ready / flush / save / rebuild / close), and the computation itself is
utils.instance_tsdf_utils.InstanceTSDFMapper running in the child process, so it never takes
the mapper's GIL away from Gaussian optimization. The physics map itself stays in the mapper
(utils/physics_map.py) because it accumulates onto the Gaussians.
"""
import os
import queue
import threading
import time

import cv2
import numpy as np
import torch

from utils.instance_tsdf_utils import InstanceTSDFMapper


class _CamLite:
    """The minimum of a camera that a rebuild needs (only numpy arrays cross the process boundary)."""
    def __init__(self, cam_idx, rgb_u8, depth, c2w):
        self.cam_idx = [cam_idx]
        self.original_image = torch.from_numpy((rgb_u8.astype(np.float32) + 0.5) / 255.0).permute(2, 0, 1)
        self.original_depth_image = torch.from_numpy(depth)[None]
        self.c2w = torch.from_numpy(np.asarray(c2w, dtype=np.float32))


def _pack_cam(cam):
    """Mapper side: cam -> (cam_idx, rgb uint8 HWC, depth float32 HW, c2w float64)."""
    rgb = (cam.original_image.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    depth = np.squeeze(cam.original_depth_image.detach().cpu().numpy()).astype(np.float32)
    c2w = np.asarray(cam.c2w.detach().cpu().numpy(), dtype=np.float64).copy()
    return int(cam.cam_idx[0]), rgb, depth, c2w


# The tracker's G-ICP runs on the CPU. Left alone, this process (SAM 2 post-processing, Open3D TSDF, numpy) starts one OpenMP
# thread per core and slows tracking down, so it gets few threads and a lower priority.
OBJ_THREADS = int(os.environ.get('PHYS_OBJ_THREADS', '4'))
OBJ_NICE = int(os.environ.get('PHYS_OBJ_NICE', '10'))
# The object mapping process must never stall SLAM. A keyframe takes it about 1.2 s (SAM 2 + TSDF), which can be slower than
# the keyframes arrive. With more than OBJ_BACKLOG keyframes in flight, new keyframes skip object mapping. They still feed the
# physics map (values only, no object votes), which needs only the DINOv3 feature, depth and pose of the keyframe.
# PHYS_OBJ_BACKLOG=0: never skip, the queue is unbounded and object mapping lags behind SLAM (it catches up at the end).
OBJ_BACKLOG = int(os.environ.get('PHYS_OBJ_BACKLOG', '8'))
_THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def _object_proc_main(in_q, out_q, kwargs):
    import sys, faulthandler, traceback
    sys.stdout.reconfigure(line_buffering=True)   # [INST] lines appear at once in a redirected log
    faulthandler.enable(all_threads=True)          # a crash leaves its stack in the log
    from utils.general_utils import register_stack_dump
    register_stack_dump('object')                  # kill -USR1 <pid> prints the current stack
    try:
        _object_loop(in_q, out_q, kwargs)
        print("[INST-obj] main loop ended (quit)", flush=True)
    except BaseException:
        print("[INST-obj] main loop died:\n" + traceback.format_exc(), flush=True)
        raise


def _object_loop(in_q, out_q, kwargs):
    try:
        os.nice(OBJ_NICE)
    except OSError:
        pass
    torch.set_num_threads(OBJ_THREADS)
    cv2.setNumThreads(OBJ_THREADS)
    m = InstanceTSDFMapper(**kwargs)
    while True:
        msg = in_q.get()
        kind = msg[0]
        if kind == 'kf':
            _, cam_idx, rgb, depth, c2w, feat, want_id = msg
            # (rgb + 0.5) / 255 gives back the exact uint8 image after * 255 in the mapper
            img_t = torch.from_numpy((rgb.astype(np.float32) + 0.5) / 255.0).permute(2, 0, 1)
            item = (cam_idx, img_t, torch.from_numpy(depth)[None], c2w, None if feat is None else torch.from_numpy(feat))
            ok = True
            try:
                m._process_item(item)
            except Exception as e:
                ok = False
                m.n_failed += 1
                print(f"[INST-obj] kf {cam_idx} failed: {e!r}", flush=True)
            idm = None
            if want_id and ok and cam_idx in m.id_maps:
                idm = cv2.imdecode(np.frombuffer(m.id_maps[cam_idx], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            out_q.put(('done', cam_idx, idm, ok))
        elif kind == 'meta':
            # current object set and parents for the online physics query (after all keyframes queued before it)
            out_q.put(('meta', msg[1], m.n_processed, m.object_meta()))
        elif kind == 'save':
            m.save(msg[1])
            out_q.put(('saved', msg[1]))
        elif kind == 'rebuild_begin':
            m._rebuild_reset()
        elif kind == 'rebuild_cam':
            m._rebuild_cam(_CamLite(*msg[1:]))
        elif kind == 'quit':
            out_q.put(('bye',))
            break


class ObjectMapper:
    """Proxy on the mapper side. The constructor arguments are those of InstanceTSDFMapper."""

    def __init__(self, **kwargs):
        import torch.multiprocessing as tmp
        if kwargs.get('mask_source') == 'sam2':   # checked here, a failure inside the process would only show at flush / save
            ck = kwargs.get('sam2_ckpt')
            assert ck and os.path.exists(ck), f"sam2 checkpoint not found: {ck}"
        ctx = tmp.get_context('spawn')
        self.in_q = ctx.Queue(maxsize=0 if OBJ_BACKLOG <= 0 else 32)
        self.out_q = ctx.Queue()
        self.proc = ctx.Process(target=_object_proc_main, args=(self.in_q, self.out_q, kwargs), daemon=True)
        saved = {k: os.environ.get(k) for k in _THREAD_ENV}   # the child reads these at import (OpenMP pools)
        os.environ.update({k: str(OBJ_THREADS) for k in _THREAD_ENV})
        try:
            self.proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.phys_ready = None          # a deque set by the mapper receives (cam_idx, c2w, depth, feat, id_map) per keyframe
        self._pending = {}              # cam_idx -> (c2w, depth, feat), moved to phys_ready when the id map arrives
        self.n_sent = 0
        self.n_done = 0
        self.n_failed = 0
        self.n_skipped = 0
        self.n_seen = 0                 # keyframes offered, processed or skipped
        self._dead_reported = False
        self._saved = threading.Event()
        self.meta = None                # latest (request id, keyframes processed, object list) from request_meta()
        self._meta_req = 0
        self._rx = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx.start()
        print(f"[INST] object mapping in a separate process (pid {self.proc.pid}, {OBJ_THREADS} threads, nice +{OBJ_NICE})", flush=True)

    @property
    def dead(self):
        """True once the object mapping process has exited. SLAM then continues without object mapping."""
        if self.proc.is_alive():
            return False
        if not self._dead_reported:
            self._dead_reported = True
            print(f"[INST] object mapping process exited (exit code {self.proc.exitcode}), "
                  f"continuing SLAM without object mapping (physics values still accumulate)", flush=True)
        return True

    def _rx_loop(self):
        while True:
            try:
                msg = self.out_q.get(timeout=1.0)
            except queue.Empty:
                if self.dead:
                    break
                continue
            if msg[0] == 'done':
                _, cam_idx, idm, ok = msg
                p = self._pending.pop(cam_idx, None)
                if p is not None and idm is not None and self.phys_ready is not None:
                    self.phys_ready.append((cam_idx, p[0], p[1], p[2], idm))
                if not ok:
                    self.n_failed += 1
                self.n_done += 1
            elif msg[0] == 'meta':
                self.meta = msg[1:]
            elif msg[0] == 'saved':
                self._saved.set()
            elif msg[0] == 'bye':
                break

    def enqueue(self, cam):
        self.n_seen += 1
        behind = OBJ_BACKLOG > 0 and self.n_sent - self.n_done >= OBJ_BACKLOG   # object mapping is behind: skip, never block
        if behind or self.dead:
            self.n_skipped += 1
            feat_t = cam.semantic_feature_image
            if self.phys_ready is not None and feat_t is not None:
                depth = np.squeeze(cam.original_depth_image.detach().cpu().numpy()).astype(np.float32)
                c2w = np.asarray(cam.c2w.detach().cpu().numpy(), dtype=np.float64).copy()
                self.phys_ready.append((int(cam.cam_idx[0]), c2w, depth, feat_t, None))   # physics values only
            return
        cam_idx, rgb, depth, c2w = _pack_cam(cam)
        feat_t = cam.semantic_feature_image
        feat = None if feat_t is None else feat_t.detach().cpu().numpy()
        want = self.phys_ready is not None
        if want:
            self._pending[cam_idx] = (c2w, depth, feat_t)
        try:
            self.in_q.put_nowait(('kf', cam_idx, rgb, depth, c2w, feat, want))
            self.n_sent += 1
        except queue.Full:
            self._pending.pop(cam_idx, None)
            self.n_failed += 1
            print(f"[INST] queue full, skipping kf {cam_idx}", flush=True)

    def request_meta(self):
        """Ask for the current object set without blocking. The reply lands in self.meta once the process reaches it."""
        if self.dead:
            return
        try:
            self._meta_req += 1
            self.in_q.put_nowait(('meta', self._meta_req))
        except queue.Full:
            pass

    def _put(self, msg):
        """Blocking put that gives up if the object mapping process dies (a plain put could wait forever)."""
        while not self.dead:
            try:
                self.in_q.put(msg, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def flush(self, timeout=600.0):
        deadline = time.time() + timeout
        while self.n_done < self.n_sent and time.time() < deadline and self.proc.is_alive():
            time.sleep(0.2)

    def save(self, outdir, timeout=900.0):
        if self.dead:
            print(f"[INST] save to {outdir} skipped (object mapping process is gone)", flush=True)
            return
        print(f"[INST] object mapping: {self.n_sent} keyframes processed, {self.n_skipped} skipped (backlog > {OBJ_BACKLOG})", flush=True)
        self._saved.clear()
        if not self._put(('save', outdir)):
            return
        deadline = time.time() + timeout
        while not self._saved.wait(1.0):
            if not self.proc.is_alive() or time.time() > deadline:
                why = 'timed out' if self.proc.is_alive() else 'object mapping process died'
                print(f"[INST] save to {outdir} failed ({why})", flush=True)
                return

    def rebuild(self, cams):
        if self.dead:
            return
        if not self._put(('rebuild_begin',)):
            return
        for cam in cams:
            if not self._put(('rebuild_cam',) + _pack_cam(cam)):
                return

    def close(self):
        try:
            self._put(('quit',))
            self.proc.join(timeout=30)
        except Exception:
            pass
