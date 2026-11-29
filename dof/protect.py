"""Product / transparent-subject protection for tabletop shots (`--focus-mode roi`).

Monocular depth models read clear glass as "whatever is behind it", so an empty glass gets the
background's disparity and would be blurred from the inside out (see-through holes). This module
builds, per frame, a protection matte for the hero product and everything that belongs to it, and
rewrites the refined disparity map before the CoC is computed:

  * static subject silhouette (the glass + label): segmented ONCE with SAM2 on a reference frame
    where the glass is filled/opaque, convex-hulled (a tumbler is convex -> closes every hole and
    the clear rim), minus near occluders that sit in front of it (the pastry dish). The camera is
    near-static but not locked off, so the reference silhouette is carried to every frame with an
    ECC affine fitted on the static tabletop -> zero mask flicker;
  * moving parts (pitcher spout / foam / stream / ice): SAM2 video tracking from point prompts on a
    keyframe, propagated over the whole shot (cached on disk);
  * pour corridor: dense optical-flow motion mask between the pitcher and the glass rim, closed and
    hole-filled, to catch the thin stream / falling ice even where the tracker loses it.

Inside the matte the disparity is clamped to z_focus (so the subject can never inherit background
depth). Just outside it, background pixels that VDA smeared toward the subject (soft silhouettes,
near-dilation) are pushed back to the local background disparity -> no sharp halo ring around the
rim and no blurred fringe on it.

When SAM2 is not installed the static silhouette falls back to GrabCut on the reference frame and the
moving parts to the flow corridor only.
"""
import hashlib
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM2_CKPT = "sam2.1_hiera_small.pt"


# ----------------------------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------------------------

def load_config(path, W, H, fps):
    """Prompts are stored in normalised [0,1] image coordinates (resolution independent)."""
    with open(path) as f:
        c = json.load(f)

    def px(p):
        return [float(p[0]) * W, float(p[1]) * H]

    def bx(b):
        return [b[0] * W, b[1] * H, b[2] * W, b[3] * H]

    out = dict(raw=c)
    out["ref_frame"] = int(round(c["ref_time"] * fps))
    g = c["subject"]
    out["subject"] = dict(box=bx(g["box"]), pos=[px(p) for p in g.get("pos", [])],
                          neg=[px(p) for p in g.get("neg", [])])
    out["occluders"] = [dict(box=bx(o["box"]), pos=[px(p) for p in o.get("pos", [])],
                             neg=[px(p) for p in o.get("neg", [])]) for o in c.get("occluders", [])]
    out["tracked"] = [dict(name=t["name"], frame=int(round(t["time"] * fps)),
                           pos=[px(p) for p in t.get("pos", [])], neg=[px(p) for p in t.get("neg", [])])
                      for t in c.get("tracked", [])]
    out["corridor"] = c.get("corridor", dict(height=0.12, below=0.02, widen=0.04, flow_px=1.5))
    out["static_band"] = c.get("static_region", [0.0, 0.74, 1.0, 1.0])   # x0,y0,x1,y1 normalised
    return out


# ----------------------------------------------------------------------------------------------
# camera motion (ref -> frame i), fitted on the static tabletop
# ----------------------------------------------------------------------------------------------

def camera_motion(frames, ref, region, scale=0.25):
    """Affine warps mapping reference-frame coordinates to every frame (full-res 2x3 matrices)."""
    n, H, W = frames.shape[:3]
    sm = lambda f: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale,
                                                            interpolation=cv2.INTER_AREA),
                                                 cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    g_ref = sm(frames[ref])
    h, w = g_ref.shape
    mask = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = region
    mask[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    A = [None] * n
    A[ref] = np.eye(2, 3, dtype=np.float32)
    for order in (range(ref + 1, n), range(ref - 1, -1, -1)):
        prev = np.eye(2, 3, dtype=np.float32)
        for i in order:
            warp = prev.copy()
            try:
                # ECC: input(W(x)) ~ template(x) with template = ref -> W maps ref coords to frame i
                _, warp = cv2.findTransformECC(g_ref, sm(frames[i]), warp, cv2.MOTION_AFFINE, crit, mask, 5)
            except cv2.error:
                warp = prev.copy()
            A[i] = warp
            prev = warp
    A = np.stack(A).astype(np.float64)
    # light zero-lag temporal smoothing of the parameters (sub-pixel jitter of the fit)
    k = np.array([1, 2, 3, 2, 1], np.float64); k /= k.sum()
    pad = np.concatenate([A[:1].repeat(2, 0), A, A[-1:].repeat(2, 0)])
    A = sum(k[j] * pad[j:j + n] for j in range(5))
    out = []
    for a in A:
        M = a.copy()
        M[:, 2] /= scale                      # translation to full resolution
        out.append(M.astype(np.float32))      # ref -> frame i (cv2.warpAffine forward map)
    return out


def warp_mask(m, A, shape):
    H, W = shape
    return cv2.warpAffine(m.astype(np.uint8) * 255, A, (W, H), flags=cv2.INTER_LINEAR,
                          borderValue=0) >= 128


# ----------------------------------------------------------------------------------------------
# segmentation backends
# ----------------------------------------------------------------------------------------------

def sam2_available(ckpt_dir):
    try:
        import sam2  # noqa: F401
    except Exception:
        return False
    return os.path.exists(os.path.join(ckpt_dir, SAM2_CKPT))


def _build_sam2(ckpt_dir, video=False):
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    ck = os.path.join(ckpt_dir, SAM2_CKPT)
    if video:
        return build_sam2_video_predictor(SAM2_CFG, ck, device="cpu")
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(SAM2_CFG, ck, device="cpu"))


def _sam_image(pred, rgb, box=None, pos=(), neg=()):
    pred.set_image(rgb)
    pts = np.array(list(pos) + list(neg), np.float32) if (pos or neg) else None
    lab = np.array([1] * len(pos) + [0] * len(neg), np.int32) if pts is not None else None
    m, sc, _ = pred.predict(point_coords=pts, point_labels=lab,
                            box=None if box is None else np.array(box, np.float32), multimask_output=False)
    return m[0] > 0, float(sc[0])


def _grabcut(rgb, box, iters=6):
    m = np.zeros(rgb.shape[:2], np.uint8)
    x0, y0, x1, y1 = map(int, box)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), m, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, iters,
                cv2.GC_INIT_WITH_RECT)
    return (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)


def _largest(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab == k


def _hull(m):
    cnts, _ = cv2.findContours(_largest(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(m.shape, np.uint8)
    if cnts:
        cv2.fillPoly(out, [cv2.convexHull(np.concatenate(cnts))], 1)
    return out.astype(bool)


def _fill_holes(m):
    m = m.astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return (m | (1 - ff)).astype(bool)


class _LazyFrames:
    """SAM2 frame source that normalises frames on demand (avoids a 5 GB float copy of the shot)."""

    def __init__(self, frames, size):
        self.frames, self.size = frames, size
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        self.video_height, self.video_width = frames.shape[1:3]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        im = cv2.resize(self.frames[i], (self.size, self.size), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std


def sam2_track(frames, ckpt_dir, objects, log=print):
    """Track each prompted object through the shot. Returns {name: uint8 (T,H,ceil(W/8))}, i.e.
    per-frame bool masks bit-packed along x (np.unpackbits(..., axis=-1, count=W))."""
    import sam2.sam2_video_predictor as svp
    pred = _build_sam2(ckpt_dir, video=True)
    lazy = _LazyFrames(frames, pred.image_size)
    orig = svp.load_video_frames
    svp.load_video_frames = lambda **kw: (lazy, lazy.video_height, lazy.video_width)
    try:
        st = pred.init_state(video_path="<memory>", offload_video_to_cpu=True, offload_state_to_cpu=True)
    finally:
        svp.load_video_frames = orig
    T, H, W = frames.shape[:3]
    names = [o["name"] for o in objects]
    out = {nm: np.zeros((T, H, (W + 7) // 8), np.uint8) for nm in names}      # bit-packed rows
    starts = sorted({o["frame"] for o in objects})
    for oid, o in enumerate(objects, 1):
        pts = np.array(o["pos"] + o["neg"], np.float32)
        lab = np.array([1] * len(o["pos"]) + [0] * len(o["neg"]), np.int32)
        pred.add_new_points_or_box(st, frame_idx=o["frame"], obj_id=oid, points=pts, labels=lab)
    s0 = starts[0]
    done = 0
    for reverse in (False, True):
        if reverse and s0 == 0:
            continue
        for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=s0, reverse=reverse):
            for k, oid in enumerate(ids):
                out[names[oid - 1]][fi] = np.packbits((logits[k, 0] > 0).cpu().numpy(), axis=-1)
            done += 1
            if done % 25 == 0:
                log(f"  [sam2] tracked {done} frames")
    return out


# ----------------------------------------------------------------------------------------------
# the protector
# ----------------------------------------------------------------------------------------------

class SubjectProtector:
    """Builds per-frame protection mattes for one shot and rewrites disparity with them."""

    def __init__(self, frames, cfg, ckpt_dir, cache_dir, cache_key, use_sam2=True, log=print):
        self.cfg, self.log = cfg, log
        self.T, self.H, self.W = frames.shape[:3]
        self.frames = frames
        ref = int(np.clip(cfg["ref_frame"], 0, self.T - 1))
        self.backend = "sam2" if (use_sam2 and sam2_available(ckpt_dir)) else "grabcut+flow"
        tag = json.dumps(cfg["raw"], sort_keys=True) + f"{cache_key}_{self.backend}_{self.T}"
        cpath = os.path.join(cache_dir, "protect_" + hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npz")
        if os.path.exists(cpath):
            z = np.load(cpath, allow_pickle=False)
            self.A = list(z["A"])
            self.subject_ref = z["subject"]
            self.occ_ref = z["occ"]
            self.tracked = {k[4:]: z[k] for k in z.files if k.startswith("trk_")}
            log(f"[protect] loaded cached mattes ({self.backend})")
        else:
            self.A = camera_motion(frames, ref, cfg["static_band"])
            self._segment_reference(frames[ref], ckpt_dir)
            self.tracked = {}
            if self.backend == "sam2" and cfg["tracked"]:
                log(f"[protect] SAM2 tracking {[o['name'] for o in cfg['tracked']]} over {self.T} frames ...")
                self.tracked = sam2_track(frames, ckpt_dir, cfg["tracked"], log)
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(cpath, A=np.stack(self.A), subject=self.subject_ref, occ=self.occ_ref,
                                **{f"trk_{k}": v for k, v in self.tracked.items()})
        shifts = np.array([a[:, 2] for a in self.A])
        log(f"[protect] backend={self.backend}, ref frame {ref}, camera drift "
            f"dx {shifts[:, 0].min():+.1f}..{shifts[:, 0].max():+.1f}px, "
            f"dy {shifts[:, 1].min():+.1f}..{shifts[:, 1].max():+.1f}px")
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._mcache = {}

    # -- reference silhouette ------------------------------------------------------------------
    def _segment_reference(self, rgb, ckpt_dir):
        c = self.cfg
        if self.backend == "sam2":
            pred = _build_sam2(ckpt_dir)
            g, sc = _sam_image(pred, rgb, c["subject"]["box"], c["subject"]["pos"], c["subject"]["neg"])
            occ = np.zeros_like(g)
            for o in c["occluders"]:
                m, _ = _sam_image(pred, rgb, o["box"], o["pos"], o["neg"])
                occ |= m
            self.log(f"[protect] SAM2 subject score {sc:.3f}")
        else:
            g = _grabcut(rgb, c["subject"]["box"])
            occ = np.zeros_like(g)
            for o in c["occluders"]:
                occ |= _grabcut(rgb, o["box"])
        hull = _hull(g)
        # anything poking above the rim in the reference frame (an ice cube, the pitcher lip) would
        # make the hull's roof a triangle of background -> cut the hull at the rim line: the first
        # row (from the top) where the silhouette reaches 75% of the body width
        g1 = _largest(g)
        w = g1.sum(1)
        body = np.percentile(w[w > 0], 90) if (w > 0).any() else 0
        rows = np.nonzero(w >= 0.75 * body)[0]
        if rows.size:
            self.rim_y = int(rows[0])
            hull[:max(0, self.rim_y - int(0.004 * self.H))] = False
        # occluders are in FRONT of the subject: they keep their own (near) depth
        self.subject_ref = hull & ~occ
        self.occ_ref = occ

    # -- per-frame matte -----------------------------------------------------------------------
    def subject(self, i):
        return warp_mask(self.subject_ref, self.A[i], (self.H, self.W))

    def occluder(self, i):
        return warp_mask(self.occ_ref, self.A[i], (self.H, self.W))

    def _corridor(self, i, subj, trk=None):
        """Flow-based motion mask for the stream / falling ice in the gap between the pitcher and
        the glass rim. Only DOWNWARD motion counts (a pour falls; the hand, sleeve and pitcher move
        every which way), only in a narrow column around the stream, and wide blobs are rejected,
        so moving background behind the spout can never be protected."""
        c = self.cfg["corridor"]
        ys, xs = np.nonzero(subj)
        if ys.size == 0 or c.get("height", 0) <= 0:
            return np.zeros_like(subj)
        top = ys.min()
        rim = xs[ys < top + max(4, int(0.01 * self.H))]
        x0 = int(max(0, rim.min() - c["widen"] * self.W)); x1 = int(min(self.W, rim.max() + c["widen"] * self.W))
        y0 = int(max(0, top - c["height"] * self.H)); y1 = int(min(self.H, top + c["below"] * self.H))
        s = 0.5
        a = cv2.cvtColor(self.frames[i][y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        vy = np.zeros((y1 - y0, x1 - x0), np.float32)
        for j, sign in ((i - 1, -1.0), (i + 1, 1.0)):
            if 0 <= j < self.T:
                b = cv2.cvtColor(self.frames[j][y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
                fl = self.dis.calc(cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                   cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), None)
                fl = cv2.resize(fl, (x1 - x0, y1 - y0)) / s * sign      # forward-time motion
                down = np.where(fl[..., 1] > 1.5 * np.abs(fl[..., 0]), fl[..., 1], 0)
                vy = np.maximum(vy, down)
        thr = c["flow_px"] * self.W / 1080.0
        m = np.zeros((self.H, self.W), np.uint8)
        m[y0:y1, x0:x1] = vy > thr
        # column around the stream: where the tracked pour mask crosses the rim band, else the
        # column with the most downward motion
        band = int(c.get("column", 0.035) * self.W)
        cx = None
        if trk is not None:
            tx = np.nonzero(trk[max(0, top - int(0.03 * self.H)):top + int(0.01 * self.H), x0:x1].any(0))[0]
            if tx.size:
                cx = (x0 + tx.min(), x0 + tx.max())
        if cx is None:
            col = m[y0:y1].sum(0)
            if col.max() == 0:
                return np.zeros_like(subj)
            k = int(np.argmax(np.convolve(col, np.ones(band), "same")))
            cx = (k, k)
        m[:, :max(0, cx[0] - band)] = 0
        m[:, min(self.W, cx[1] + band):] = 0
        k = max(3, int(0.008 * self.W) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        m = _fill_holes(m)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        keep = np.zeros(m.shape, bool)
        for k2 in range(1, n):
            touches_rim = st[k2, cv2.CC_STAT_TOP] + st[k2, cv2.CC_STAT_HEIGHT] >= top - 2
            narrow = st[k2, cv2.CC_STAT_WIDTH] <= c.get("max_width", 0.10) * self.W
            if touches_rim and narrow and st[k2, cv2.CC_STAT_AREA] > 30:
                keep |= lab == k2
        return keep

    def matte(self, i):
        """Bool protection matte and its parts for frame i (cached for the last few frames)."""
        if i in self._mcache:
            return self._mcache[i]
        subj = self.subject(i)
        occ = self.occluder(i)
        trk = np.zeros_like(subj)
        for v in self.tracked.values():
            trk |= np.unpackbits(v[i], axis=-1, count=self.W).astype(bool)
        if trk.any():
            k = max(3, int(0.008 * self.W) | 1)
            trk = cv2.morphologyEx(trk.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
            trk = _fill_holes(trk)
        cor = self._corridor(i, subj, trk)
        soft = self._snap_tracked(i, trk)
        trk_hard = soft > 0.5
        m = (subj | trk_hard | cor) & ~occ
        # depth blend weight: hard on the glass + corridor, edge-snapped soft alpha on tracked parts
        alpha = np.maximum((subj | cor).astype(np.float32), soft) * (~occ)
        res = dict(matte=m, alpha=alpha, subject=subj, tracked=trk_hard, corridor=cor, occluder=occ)
        if len(self._mcache) > 4:
            self._mcache.pop(next(iter(self._mcache)))
        self._mcache[i] = res
        return res

    def _snap_tracked(self, i, trk, grow=0.012, radius=4, eps=2e-3):
        """SAM2 masks run at 256x256 and miss thin parts (the pitcher's metal lip, its dark outer
        wall against a dark background). Grow the mask a little, then let a colour guided filter
        pull its boundary back onto the real RGB edge -> soft alpha that follows the true outline."""
        if not trk.any():
            return np.zeros(trk.shape, np.float32)
        from dof.depth import fast_guided_filter
        k = 2 * max(1, int(grow * self.W)) + 1
        m = cv2.dilate(trk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        g = torch.from_numpy(self.frames[i]).permute(2, 0, 1)[None].float() / 255.0
        src = torch.from_numpy(m.astype(np.float32))[None, None]
        a = fast_guided_filter(g, src, radius=radius, eps=eps, subsample=2)[0, 0].clamp(0, 1).numpy()
        # never extend beyond the grown mask, never drop the SAM2 core
        a = np.where(m > 0, a, 0.0)
        a = np.maximum(a, cv2.erode(trk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32))
        # sharpen the transition to a ~3 px ramp
        return np.clip((a - 0.5) * 3.0 + 0.5, 0, 1).astype(np.float32)

    # -- focus ---------------------------------------------------------------------------------
    def subject_focus(self, disp_norm_lowres, i, pct=70):
        """Disparity of the subject (upper percentile inside the silhouette: see-through pixels
        of the empty glass read far, so they are excluded)."""
        h, w = disp_norm_lowres.shape
        m = cv2.resize((self.subject(i) & ~self.occluder(i)).astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if m.sum() < 50:
            return None
        return float(np.percentile(disp_norm_lowres[m], pct))

    # -- depth rewrite -------------------------------------------------------------------------
    def protect(self, disp, i, z_focus, near_limit=0.0, band_frac=0.014, step=0.04):
        """disp: (H,W) torch refined normalised disparity. Returns protected disparity + matte."""
        mt = self.matte(i)
        M = torch.from_numpy(mt["matte"]).to(disp.device)
        d = disp.clone()
        # 1) background pixels just outside the matte: VDA smeared the subject's disparity onto
        #    them (and the refiner's near-dilation grew it) -> give them the local background
        #    disparity (farthest non-subject value nearby). Only pixels behind the near edge of the
        #    in-focus zone with a real depth step to their surroundings are touched, so near objects next to the glass (dish, scale lip) keep their depth.
        b = max(3, int(band_frac * self.W))
        k = 2 * b + 1
        Mf = M.float()[None, None]
        near_m = F.max_pool2d(Mf, k, stride=1, padding=b)[0, 0] > 0.5
        band = near_m & ~M
        dm = torch.where(M, torch.full_like(d, 2.0), d)[None, None]
        d_bg = -F.max_pool2d(-dm, k, stride=1, padding=b)[0, 0]
        fix = band & (d < z_focus + near_limit) & (d - d_bg > step)
        d = torch.where(fix, d_bg, d)
        # 2) inside: the subject never inherits background depth (hard on the glass, edge-snapped
        #    soft blend on tracked parts so their outline follows the real RGB edge)
        A = torch.from_numpy(mt["alpha"]).to(d.device)
        d = d + A * (float(z_focus) - d)
        return d, mt
