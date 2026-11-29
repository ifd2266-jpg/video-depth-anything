#!/usr/bin/env python3
"""Cinema-grade shallow depth of field for video (Sony FE 70-200mm F2.8 GM OSS II look, 11 rounded
blades) on top of Video Depth Anything.

Focus modes:
  --focus-mode face  (default) YuNet face lock + One-Euro tracking (portraits / people)
  --focus-mode roi   product / tabletop lock: no face detection; z_focus is measured on a segmented
                     product silhouette (SAM2 or GrabCut), median-locked per shot, and transparent
                     subjects (glass, liquid stream, ice) are protected before the CoC is computed
                     (see dof/protect.py and configs/iced_coffee_pour.json)

Two-step workflow:
  1) python dof_bokeh.py --input in.mov --output out.mov --preview-only
       -> diagnostic PNGs  [Original | Refined depth + focus box | Final bokeh]
  2) python dof_bokeh.py --input in.mov --output out.mov
       -> full-resolution render, original FPS, BT.709, audio copied (-c:a copy)

Per shot (shots split at hard cuts and black frames) the pipeline resets depth normalisation,
temporal smoothing and focus tracking, so nothing bleeds across a cut.
"""
import argparse
import hashlib
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dof import bokeh as B                                     # noqa: E402
from dof.depth import DepthEstimator, DepthRefiner, shot_normalizer  # noqa: E402
from dof.focus import (FaceDetector, OneEuro, head_back_extent, sample_focus, smooth_boxes,
                       track_subject)  # noqa: E402
from dof.protect import SubjectProtector, load_config  # noqa: E402
from dof.scenes import detect_shots                            # noqa: E402
from dof.video_io import VideoWriter, probe, read_frames       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, help="output video path (preview images go next to it)")
    # --- calibrated thin-lens model (default; tuned for vivo X300 Pro 3.5x ~85mm-eq, vertical) ---
    p.add_argument("--coc-model", choices=["physical", "artistic"], default="physical",
                   help="physical: calibrated thin lens + differential blur; artistic: normalised ramp")
    p.add_argument("--focal-length", type=float, default=85.0, help="target FF-equivalent focal length (mm)")
    p.add_argument("--aperture", type=float, default=2.8, help="target FF-equivalent f-number")
    p.add_argument("--focus-distance-m", type=float, default=3.2, help="camera-to-subject distance (m)")
    p.add_argument("--source-aperture", type=float, default=9.5,
                   help="FF-equivalent f-number of the source camera's native DoF (blur already present)")
    p.add_argument("--background-distance-m", type=float, default=8.0,
                   help="distance (m) of the far end of each shot's depth range (2nd metric anchor)")
    p.add_argument("--max-blur", type=float, default=None,
                   help="CoC radius cap in px at 1080 px short side (physical default 60 = safety cap; "
                        "artistic default 26 = target max)")
    p.add_argument("--dof-zone", type=float, default=0.10,
                   help="in-focus deadzone width in normalised disparity units (0-1)")
    p.add_argument("--zone-ref", choices=["focus", "edge"], default=None,
                   help="physical model: measure defocus from the focal plane (focus; default for face "
                        "mode) or from the in-focus zone edge -> wide zone + progressive falloff "
                        "(edge; default for roi mode)")
    p.add_argument("--blur-cap", choices=["clip", "soft"], default=None,
                   help="how --max-blur limits the added CoC: hard clip, or soft tanh roll-off that "
                        "keeps apertures distinct (default: soft in roi mode, clip in face mode)")
    p.add_argument("--blades", type=int, default=11,
                   help="aperture blades (Sony 70-200 GM II = 11 rounded); 0 = perfect circle")
    p.add_argument("--blade-roundness", type=float, default=0.75, help="0 = straight blades, 1 = circle")
    # --- focus mode ---
    p.add_argument("--focus-mode", choices=["face", "roi"], default="face",
                   help="face: YuNet face lock; roi: product/cup lock with transparent-subject protection")
    p.add_argument("--protect-config", default=None,
                   help="roi mode: JSON with subject box / occluders / tracked-object prompts "
                        "(e.g. configs/iced_coffee_pour.json)")
    p.add_argument("--roi", type=str, default="0.2,0.35,0.8,0.75",
                   help="roi mode without --protect-config: normalised subject box x0,y0,x1,y1")
    p.add_argument("--protect-ref-time", type=float, default=None,
                   help="roi mode without config: time (s) of the reference frame for segmentation "
                        "(default: last frame)")
    p.add_argument("--no-sam2", action="store_true", help="roi mode: GrabCut + optical-flow fallback")
    p.add_argument("--focus-lock", choices=["median", "euro"], default=None,
                   help="median: one fixed z_focus per shot (default in roi mode); euro: One-Euro tracked")
    p.add_argument("--fg-blur-scale", type=float, default=0.30, help="near-field blur attenuation")
    p.add_argument("--highlight-boost", type=float, default=0.6, help="bokeh highlight boost + bloom (0=off)")
    p.add_argument("--falloff", type=float, default=0.85, help="artistic model only: CoC curve exponent")
    p.add_argument("--grain", type=float, default=1.0, help="grain re-injection strength (0=off)")
    p.add_argument("--temporal", type=float, default=0.5, help="flow-aware temporal depth smoothing 0-0.9")
    p.add_argument("--focus-min-cutoff", type=float, default=0.4, help="One-Euro min cutoff (Hz)")
    p.add_argument("--focus-beta", type=float, default=0.8, help="One-Euro speed coefficient")
    p.add_argument("--no-head-lock", action="store_true",
                   help="disable the subject-adaptive far half of the focus zone (head/iqal lock)")
    p.add_argument("--head-margin", type=float, default=0.02, help="extra focus margin behind the head")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--preview-times", type=str, default="1.0,8.0",
                   help="comma-separated seconds for preview frames")
    p.add_argument("--preview-apertures", type=str, default="2.8,1.8",
                   help="physical model: f-numbers compared in --preview-only (e.g. 2.8,1.8)")
    p.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    p.add_argument("--input-size", type=int, default=518)
    p.add_argument("--fp32", action="store_true", help="disable mixed precision for the depth model")
    p.add_argument("--checkpoints", default=os.path.join(HERE, "checkpoints"))
    p.add_argument("--face-model", default=None, help="YuNet onnx (default checkpoints/face_detection_yunet_2023mar.onnx)")
    p.add_argument("--cache-dir", default=os.path.join(HERE, "outputs", "depth_cache"))
    p.add_argument("--crf", type=int, default=12)
    p.add_argument("--preset", default="slow")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.max_blur is None:
        a.max_blur = 60.0 if a.coc_model == "physical" else 26.0
    if a.zone_ref is None:
        a.zone_ref = "edge" if a.focus_mode == "roi" else "focus"
    if a.blur_cap is None:
        a.blur_cap = "soft" if a.focus_mode == "roi" else "clip"
    if a.focus_lock is None:
        a.focus_lock = "median" if a.focus_mode == "roi" else "euro"
    return a


def roi_config(a, W, H, fps, n):
    """Protection config: the JSON prompts file, or a minimal one from --roi (no tracked parts)."""
    import json
    import tempfile
    if a.protect_config:
        return load_config(a.protect_config, W, H, fps)
    box = [float(x) for x in a.roi.split(",")]
    t = a.protect_ref_time if a.protect_ref_time is not None else (n - 1) / fps
    c = dict(ref_time=t, subject=dict(box=box), occluders=[], tracked=[])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(c, f)
    return load_config(f.name, W, H, fps)


def median_focus_lock(protector, norm, raw, offset, step=2):
    """Fixed per-shot focal plane: median over the shot of the subject's disparity."""
    zs = [protector.subject_focus(norm(raw[j]), offset + j) for j in range(0, len(raw), step)]
    zs = np.array([z for z in zs if z is not None])
    return float(np.median(zs)) if zs.size else 0.6, zs


def file_key(path):
    st = os.stat(path)
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    h.update(f"{st.st_size}".encode())
    return h.hexdigest()[:16]


class ShotProcessor:
    """Holds all per-shot state. A new instance is created at every cut."""

    def __init__(self, args, device, frames, raw_disp, face_det, fps, scale, protector=None, offset=0,
                 norm=None, z_lock=None):
        self.args, self.device, self.frames, self.fps = args, device, frames, fps
        self.norm = norm or shot_normalizer(raw_disp)
        self.raw = raw_disp
        self.refiner = DepthRefiner(device, temporal=args.temporal)
        self.euro = OneEuro(fps, args.focus_min_cutoff, args.focus_beta)
        self.euro_back = OneEuro(fps, args.focus_min_cutoff, args.focus_beta)
        self.back = None
        self.protector, self.offset, self.z_lock = protector, offset, z_lock
        if protector is not None:                      # roi mode: no face detection at all
            self.boxes = [None] * len(frames)
            self.n_faces = 0
        else:
            dets = [face_det(f) for f in frames]
            self.boxes = smooth_boxes(track_subject(dets, frames[0].shape))
            self.n_faces = sum(1 for d in dets if d)
        self.max_blur = args.max_blur * scale
        H, W = frames[0].shape[:2]
        self.lens = B.Lens(args.focal_length, args.aperture, args.focus_distance_m, args.source_aperture,
                           args.background_distance_m, (H, W))
        self.grain_sigma = B.estimate_grain(frames[:: max(1, len(frames) // 4)][:4])
        self.gen = torch.Generator().manual_seed(args.seed)

    def analyze(self, i):
        """Depth refinement + focus tracking. Must be called with consecutive i (temporal state)."""
        disp = self.refiner.refine(self.frames[i], self.norm(self.raw[i]))
        if self.protector is not None:
            return self._analyze_roi(i, disp)
        z_raw = sample_focus(disp.cpu().numpy(), self.boxes[i])
        z = self.euro(z_raw)
        back = self._back(disp, i, z)
        return dict(i=i, disp=disp, z=z, z_raw=z_raw, back=back, box=self.boxes[i])

    def _analyze_roi(self, i, disp):
        g = self.offset + i
        z_raw = self.protector.subject_focus(self.norm(self.raw[i]), g)
        if z_raw is None:
            z_raw = self.z_lock if self.z_lock is not None else 0.6
        z = self.z_lock if (self.args.focus_lock == "median" and self.z_lock is not None) else self.euro(z_raw)
        prot, mt = self.protector.protect(disp, g, z, near_limit=self.args.dof_zone * 0.5)
        ys, xs = np.nonzero(mt["subject"])
        box = (xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()) if xs.size else None
        return dict(i=i, disp=prot, disp_raw=disp, matte=mt, z=z, z_raw=z_raw, back=None, box=box)

    def coc(self, st, aperture=None, key="disp"):
        a = self.args
        if a.coc_model == "artistic":
            return B.compute_coc(st[key], st["z"], self.max_blur, a.dof_zone, a.fg_blur_scale,
                                 a.falloff, st["back"])
        if aperture is not None:
            self.lens.N = float(aperture)
        return B.compute_coc_physical(st[key], st["z"], self.lens, a.dof_zone, a.fg_blur_scale,
                                      st["back"], self.max_blur, zone_ref=a.zone_ref,
                                      soft_cap=a.blur_cap == "soft")

    def process(self, i, aperture=None):
        return self.render(self.analyze(i), aperture)

    def render(self, st, aperture=None, key="disp"):
        a = self.args
        rgb = self.frames[st["i"]]
        coc = self.coc(st, aperture, key)
        img = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0
        lin = B.srgb_to_linear(img)
        out = B.render_bokeh(lin, coc, a.highlight_boost)
        out = B.bloom(out, coc, a.highlight_boost)
        out = B.linear_to_srgb(B.soft_clip(out))
        out = B.add_grain(out, coc, self.grain_sigma, a.grain, self.gen)
        out_u8 = (out.clamp(0, 1) * 255.0 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
        return dict(st, out=out_u8, coc=coc, aperture=self.lens.N)

    def _back(self, disp, i, z):
        """Smoothed far half-width of the focus zone that keeps the head (iqal, headdress) sharp."""
        if self.args.no_head_lock:
            return None
        e = head_back_extent(disp.cpu().numpy(), self.boxes[i], z)
        if e is not None:
            self.back = float(np.clip(z - e + self.args.head_margin, self.args.dof_zone / 2, 0.3))
        if self.back is None:
            return None
        return self.euro_back(self.back)


def diag_panel(rgb, res, shot_id, t, lens_txt=None):
    H, W = rgb.shape[:2]
    d = (res["disp"].cpu().numpy() * 255).astype(np.uint8)
    dv = cv2.cvtColor(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    # outline the in-focus zone (|CoC| < 1 px) in cyan
    infocus = (res["coc"].abs() < 1.0).cpu().numpy().astype(np.uint8)
    cnts, _ = cv2.findContours(infocus, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(dv, cnts, -1, (0, 255, 255), 3)
    if res["box"] is not None:
        x, y, w, h = map(int, res["box"])
        cv2.rectangle(dv, (x, y), (x + w, y + h), (0, 255, 0), 5)
    zone = f"zone -{res['back']:.2f}" if res.get("back") is not None else "zone sym"
    lab = [f"shot {shot_id}  t={t:.2f}s", f"z_focus={res['z']:.3f} (raw {res['z_raw']:.3f}) {zone}",
           "green: face box  cyan: in-focus zone"]
    for k, s in enumerate(lab):
        cv2.putText(dv, s, (24, 60 + 52 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(dv, s, (24, 60 + 52 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    out = res["out"].copy()
    if lens_txt:
        box = out[0:40 + 52 * len(lens_txt), 0:min(W, 900)]
        box[:] = (box.astype(np.float32) * 0.45).astype(np.uint8)       # dark backing for legibility
        for k, s in enumerate(lens_txt):
            cv2.putText(out, s, (24, 60 + 52 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    sep = np.full((H, 12, 3), 255, np.uint8)
    return np.concatenate([rgb, sep, dv, sep, out], 1)


def zoom_panel(rgb, res, others=()):
    """1:1 crops around the face/foreground boundary to judge edges (original | bokeh [| ...])."""
    H, W = rgb.shape[:2]
    if res["box"] is not None:
        x, y, w, h = map(int, res["box"])
        cx, cy = x + w // 2, y + h // 2
    else:
        cx, cy = W // 2, H // 3
    cw, ch = 540, 720
    x0 = int(np.clip(cx - cw * 0.6, 0, W - cw)); y0 = int(np.clip(cy - ch * 0.45, 0, H - ch))
    tiles = [rgb] + [r["out"] for r in (res,) + tuple(others)]
    sep = np.full((ch, 8, 3), 255, np.uint8)
    row = []
    for k, t in enumerate(tiles):
        c = t[y0:y0 + ch, x0:x0 + cw].copy()
        lab = "original" if k == 0 else f"f/{(res, *others)[k - 1]['aperture']:g}"
        cv2.putText(c, lab, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(c, lab, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        row += [c, sep]
    return np.concatenate(row[:-1], 1)


def _label(img, lines, x=24, y=60, size=1.25, dy=50):
    for k, t in enumerate(lines):
        cv2.putText(img, t, (x, y + dy * k), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(img, t, (x, y + dy * k), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 3, cv2.LINE_AA)


def depth_vis(disp, matte=None, coc=None):
    d = (disp.cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    dv = cv2.cvtColor(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    if coc is not None:      # in-focus zone (|added CoC| < 0.5 px) in cyan
        infocus = (coc.abs() < 0.5).cpu().numpy().astype(np.uint8)
        cnts, _ = cv2.findContours(infocus, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(dv, cnts, -1, (0, 255, 255), 2)
    if matte is not None:    # protection matte in green
        cnts, _ = cv2.findContours(matte.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(dv, cnts, -1, (0, 255, 0), 4)
    return dv


def roi_stats(proc, st, ap):
    """See-through check: share of subject pixels that would receive blur with/without protection."""
    subj = torch.from_numpy(st["matte"]["subject"] & ~st["matte"]["occluder"]).to(st["disp"].device)
    allm = torch.from_numpy(st["matte"]["matte"]).to(st["disp"].device)
    c_p = proc.coc(st, ap, "disp").abs()
    c_u = proc.coc(st, ap, "disp_raw").abs()
    n = max(int(subj.sum()), 1)
    return dict(p_hole=float(((c_p > 0.5) & subj).sum()) / n * 100,
                u_hole=float(((c_u > 0.5) & subj).sum()) / n * 100,
                u_max=float((c_u * subj).max()), p_max_matte=float((c_p * allm).max()))


def roi_panel(rgb, st, results, a, sid, t):
    """[Original | Protected depth map | f/A subtle | f/B stronger]"""
    H, W = rgb.shape[:2]
    sep = np.full((H, 12, 3), 255, np.uint8)
    o = rgb.copy()
    _label(o, [f"ORIGINAL  shot {sid}  t={t:.2f}s", f"src {a.focal_length:g}mm-eq f/{a.source_aperture:g} "
               f"@ {a.focus_distance_m:g}m"])
    dv = depth_vis(st["disp"], st["matte"]["matte"], results[-1]["coc"])
    s0 = results[0]["stats"]
    _label(dv, ["PROTECTED DEPTH", f"z_focus={st['z']:.3f} ({a.focus_lock} lock)",
                f"zone {a.dof_zone:g} ({a.zone_ref})",
                f"glass px blurred: {s0['p_hole']:.2f}%", f"(unprotected: {s0['u_hole']:.1f}%)",
                "green=protect  cyan=in focus"])
    tiles = [o, sep, dv]
    for r in results:
        out = r["out"].copy()
        bgc, fgc = float(-r["coc"].min()), float(r["coc"].max())
        tag = "SUBTLE" if r is results[0] else "STRONGER"
        _label(out, [f"f/{r['aperture']:g} {tag}  {a.focal_length:g}mm GM II {a.blades}-blade",
                     f"max added CoC bg {bgc:.0f}px fg {fgc:.0f}px"])
        tiles += [sep, out]
    return np.concatenate(tiles, 1)


def roi_proof(rgb, st, res_p, res_u, box):
    """1:1 crops of the glass: original | unprotected depth | protected depth | unprotected render |
    protected render -> shows the see-through holes that the protection removes."""
    H, W = rgb.shape[:2]
    x, y, w, h = map(int, box)
    pad = int(0.04 * W)
    x0, x1 = max(0, x - pad), min(W, x + w + pad)
    y0, y1 = max(0, y - int(0.14 * H)), min(H, y + h + pad)
    du = depth_vis(st["disp_raw"], None, res_u["coc"])
    dp = depth_vis(st["disp"], st["matte"]["matte"], res_p["coc"])
    tiles = [(rgb, "original"), (du, "raw depth"), (dp, "protected depth"),
             (res_u["out"], f"UNPROTECTED f/{res_u['aperture']:g}"), (res_p["out"], f"PROTECTED f/{res_p['aperture']:g}")]
    row = []
    for im, lab in tiles:
        c = np.ascontiguousarray(im[y0:y1, x0:x1])
        _label(c, [lab], size=1.0, y=44)
        row += [c, np.full((y1 - y0, 8, 3), 255, np.uint8)]
    return np.concatenate(row[:-1], 1)


def edge_zoom(rgb, st, results, box, t):
    """1:1 crop on the rim / stream / ice gap (where edge artifacts would show)."""
    H, W = rgb.shape[:2]
    x, y, w, h = map(int, box)
    cw, ch = min(W, 600), min(H, 640)
    cx, cy = x + w // 2, y
    x0 = int(np.clip(cx - cw // 2, 0, W - cw)); y0 = int(np.clip(cy - ch * 0.55, 0, H - ch))
    tiles = [(rgb, "original")] + [(r["out"], f"f/{r['aperture']:g}") for r in results]
    row = []
    for im, lab in tiles:
        c = np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])
        _label(c, [lab, f"t={t:.2f}s 1:1"], size=1.0, y=44, dy=40)
        row += [c, np.full((ch, 8, 3), 255, np.uint8)]
    return np.concatenate(row[:-1], 1)


def shot_depth(est, frames, s, e, fps, vkey, a, allow_window=None):
    """Full-shot depth from cache if present; otherwise either infer the shot or (preview) a window."""
    key_full = f"{vkey}_{s}_{e}"
    tag = f"{key_full}_{a.encoder}_{a.input_size}_{'fp32' if a.fp32 else 'amp'}"
    cpath = os.path.join(a.cache_dir, hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npy")
    if os.path.exists(cpath) or allow_window is None:
        return s, e, est.infer(frames[s:e], fps, cache_key=key_full)
    fi = allow_window
    ws = max(s, fi - 16); we = min(e, ws + 22); ws = max(s, we - 22)
    print(f"[depth] no full-shot cache: local window {ws}-{we - 1} ({a.encoder})")
    return ws, we, est.infer(frames[ws:we], fps, cache_key=f"{vkey}_{ws}_{we}")


def preview_roi(a, frames, shots, fps, n, est, vkey, device, scale, out_dir):
    H, W = frames.shape[1:3]
    stem = os.path.splitext(os.path.basename(a.output))[0]
    apertures = [float(x) for x in a.preview_apertures.split(",")]
    cfg = roi_config(a, W, H, fps, n)
    prot_cache = {}
    for t in [float(x) for x in a.preview_times.split(",")]:
        fi = min(int(round(t * fps)), n - 1)
        sid = next((k for k, (s, e) in enumerate(shots) if s <= fi < e), None)
        if sid is None:
            print(f"[preview] t={t}s is a black frame, skipped"); continue
        s, e = shots[sid]
        if sid not in prot_cache:
            c = dict(cfg); c["ref_frame"] = int(np.clip(cfg["ref_frame"], s, e - 1)) - s
            c["tracked"] = [dict(o, frame=int(np.clip(o["frame"], s, e - 1)) - s) for o in cfg["tracked"]]
            prot_cache[sid] = SubjectProtector(frames[s:e], c, a.checkpoints, a.cache_dir, f"{vkey}_{s}_{e}",
                                               use_sam2=not a.no_sam2)
        prot = prot_cache[sid]
        ws, we, raw = shot_depth(est, frames, s, e, fps, vkey, a, allow_window=fi)
        norm = shot_normalizer(raw)
        z_lock, zs = median_focus_lock(prot, norm, raw, ws - s)
        print(f"[focus] shot {sid}: median z_focus lock {z_lock:.3f} (per-frame subject z "
              f"{zs.min():.3f}..{zs.max():.3f}, spread {np.percentile(zs, 90) - np.percentile(zs, 10):.3f})")
        proc = ShotProcessor(a, device, frames[ws:we], raw, None, fps, scale, protector=prot, offset=ws - s,
                             norm=norm, z_lock=z_lock)
        # warm the temporal depth state on up to 24 frames before the target
        for j in range(max(0, fi - ws - 24), fi - ws):
            proc.analyze(j)
        st = proc.analyze(fi - ws)
        results = []
        for ap in apertures:
            tr = time.time()
            r = proc.render(st, ap)
            r["stats"] = roi_stats(proc, st, ap)
            results.append(r)
            print(f"[preview] t={fi / fps:.2f}s f/{ap:g}: z={st['z']:.3f}, bg CoC max {float(-r['coc'].min()):.1f}px, "
                  f"fg CoC max {float(r['coc'].max()):.1f}px, glass px blurred {r['stats']['p_hole']:.2f}% "
                  f"(unprotected {r['stats']['u_hole']:.1f}%, max {r['stats']['u_max']:.1f}px), "
                  f"max CoC inside matte {r['stats']['p_max_matte']:.2f}px  [{time.time() - tr:.0f}s]")
        panel = roi_panel(frames[fi], st, results, a, sid, fi / fps)
        p1 = os.path.join(out_dir, f"{stem}_preview_{fi:04d}_t{fi / fps:05.2f}.jpg")
        cv2.imwrite(p1, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        ru = proc.render(st, apertures[-1], key="disp_raw")
        p2 = os.path.join(out_dir, f"{stem}_preview_{fi:04d}_protection_proof.jpg")
        cv2.imwrite(p2, cv2.cvtColor(roi_proof(frames[fi], st, results[-1], ru, st["box"]), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        p3 = os.path.join(out_dir, f"{stem}_preview_{fi:04d}_edges_1to1.png")
        cv2.imwrite(p3, cv2.cvtColor(edge_zoom(frames[fi], st, results, st["box"], fi / fps), cv2.COLOR_RGB2BGR))
        mt = st["matte"]
        print(f"[preview] matte px: subject {int(mt['subject'].sum())}, tracked {int(mt['tracked'].sum())}, "
              f"corridor {int(mt['corridor'].sum())}, occluder {int(mt['occluder'].sum())}")
        print(f"[preview] -> {p1}\n           {p2}\n           {p3}")
        np.save(os.path.join(out_dir, f"{stem}_preview_{fi:04d}_matte.npy"), mt["matte"])


def render_roi(a, frames, shots, fps, n, est, vkey, device, scale, info, W, H, t0):
    cfg = roi_config(a, W, H, fps, n)
    writer = VideoWriter(a.output, W, H, info["fps_str"], a.input if info["has_audio"] else None,
                         a.crf, a.preset, info["color_range"])
    shot_at = {s: (k, e) for k, (s, e) in enumerate(shots)}
    log, i = [], 0
    while i < n:
        if i not in shot_at:
            writer.write(frames[i]); i += 1; continue
        sid, e = shot_at[i]
        ts = time.time()
        c = dict(cfg); c["ref_frame"] = int(np.clip(cfg["ref_frame"], i, e - 1)) - i
        c["tracked"] = [dict(o, frame=int(np.clip(o["frame"], i, e - 1)) - i) for o in cfg["tracked"]]
        prot = SubjectProtector(frames[i:e], c, a.checkpoints, a.cache_dir, f"{vkey}_{i}_{e}",
                                use_sam2=not a.no_sam2)
        raw = est.infer(frames[i:e], fps, cache_key=f"{vkey}_{i}_{e}")
        norm = shot_normalizer(raw)
        z_lock, _ = median_focus_lock(prot, norm, raw, 0)
        print(f"[shot {sid}] z_focus median lock {z_lock:.3f}", flush=True)
        proc = ShotProcessor(a, device, frames[i:e], raw, None, fps, scale, protector=prot, norm=norm,
                             z_lock=z_lock)
        for j in range(e - i):
            r = proc.process(j)
            writer.write(r["out"])
            log.append((i + j, sid, r["z_raw"], r["z"], float(-r["coc"].min()), float(r["coc"].max())))
            if j % 20 == 0:
                print(f"  frame {i + j}/{n}  z_focus={r['z']:.3f}  ({time.time() - ts:.0f}s)", flush=True)
        del proc, raw, prot
        i = e
    writer.close()
    np.savetxt(os.path.splitext(a.output)[0] + "_focus_log.csv", np.array(log), delimiter=",",
               header="frame,shot,z_raw,z_focus,bg_coc_max,fg_coc_max",
               fmt=["%d", "%d", "%.4f", "%.4f", "%.2f", "%.2f"])
    print(f"[done] {a.output}  ({time.time() - t0:.0f}s)")


def main():
    a = parse_args()
    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    info = probe(a.input)
    fps = info["fps"]
    print(f"[info] {info['width']}x{info['height']} @ {info['fps_str']} fps, audio={info['has_audio']}, device={device}")

    t0 = time.time()
    frames, n = read_frames(a.input, info)
    H, W = frames.shape[1:3]
    scale = min(H, W) / 1080.0
    shots, black = detect_shots(frames)
    B.set_aperture(a.blades, a.blade_roundness)
    if a.coc_model == "physical":
        print(f"[lens] {B.Lens(a.focal_length, a.aperture, a.focus_distance_m, a.source_aperture, a.background_distance_m, (H, W)).describe()}")
    print(f"[scenes] {n} frames, {int(black.sum())} black, shots: " +
          ", ".join(f"#{k}:{s}-{e - 1} ({s / fps:.2f}-{(e - 1) / fps:.2f}s)" for k, (s, e) in enumerate(shots)))

    est = DepthEstimator(a.encoder, a.checkpoints, device, a.input_size, a.fp32, a.cache_dir)
    vkey = file_key(a.input)
    out_dir = os.path.dirname(os.path.abspath(a.output)) or "."
    os.makedirs(out_dir, exist_ok=True)
    if a.focus_mode == "roi":
        print(f"[focus] roi mode: face detection bypassed, focus lock = {a.focus_lock}, zone ref = {a.zone_ref}")
        if a.preview_only:
            preview_roi(a, frames, shots, fps, n, est, vkey, device, scale, out_dir)
            print(f"[done] {time.time() - t0:.1f}s")
        else:
            render_roi(a, frames, shots, fps, n, est, vkey, device, scale, info, W, H, t0)
        return
    face_model = a.face_model or os.path.join(a.checkpoints, "face_detection_yunet_2023mar.onnx")
    face_det = FaceDetector(face_model)

    if a.preview_only:
        stem = os.path.splitext(os.path.basename(a.output))[0]
        for t in [float(x) for x in a.preview_times.split(",")]:
            fi = min(int(round(t * fps)), n - 1)
            sid = next((k for k, (s, e) in enumerate(shots) if s <= fi < e), None)
            if sid is None:
                print(f"[preview] t={t}s is a black frame, skipped"); continue
            s, e = shots[sid]
            fi = min(max(fi, s), e - 1)
            # use cached full-shot depth if available, else a local 22-frame window (1 VDA pass)
            key_full = f"{vkey}_{s}_{e}"
            tag = f"{key_full}_{a.encoder}_{a.input_size}_{'fp32' if a.fp32 else 'amp'}"
            cpath = os.path.join(a.cache_dir, hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npy")
            if os.path.exists(cpath):
                ws, we = s, e
                raw = np.load(cpath).astype(np.float32)
                print(f"[preview] shot {sid}: using cached full-shot depth")
            else:
                ws = max(s, fi - 16); we = min(e, ws + 22); ws = max(s, we - 22)
                print(f"[preview] shot {sid}: depth on local window {ws}-{we - 1} ({a.encoder})")
                raw = est.infer(frames[ws:we], fps, cache_key=f"{vkey}_{ws}_{we}")
            proc = ShotProcessor(a, device, frames[ws:we], raw, face_det, fps, scale)
            # warm temporal + focus state on the frames leading to the target, then render the
            # target frame once per aperture on identical depth/focus
            for j in range(0, fi - ws):
                proc.analyze(j)
            st = proc.analyze(fi - ws)
            apertures = ([float(x) for x in a.preview_apertures.split(",")]
                         if a.coc_model == "physical" else [None])
            results = []
            for ap in apertures:
                tr = time.time()
                res = proc.render(st, ap)
                results.append(res)
                tag = f"_f{ap:g}" if ap is not None else ""
                lens_txt = None
                if ap is not None:
                    bgc = float(-res["coc"].min())
                    lens_txt = [f"{a.focal_length:g}mm f/{ap:g}  (src f/{a.source_aperture:g})",
                                f"focus {a.focus_distance_m:g}m  bg {a.background_distance_m:g}m",
                                f"max added CoC {bgc:.1f}px  {proc.lens.px_per_mm:.1f}px/mm"]
                panel = diag_panel(frames[fi], res, sid, fi / fps, lens_txt)
                p1 = os.path.join(out_dir, f"{stem}_preview_shot{sid}_{fi:04d}{tag}.jpg")
                cv2.imwrite(p1, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
                print(f"[preview] frame {fi}{tag}: z_focus={res['z']:.3f}, far CoC max {float(-res['coc'].min()):.1f}px, "
                      f"near CoC max {float(res['coc'].max()):.1f}px, render {time.time() - tr:.1f}s -> {p1}")
            p2 = os.path.join(out_dir, f"{stem}_preview_shot{sid}_{fi:04d}_zoom.png")
            cv2.imwrite(p2, cv2.cvtColor(zoom_panel(frames[fi], results[0], results[1:]), cv2.COLOR_RGB2BGR))
            print(f"[preview] faces found in {proc.n_faces}/{we - ws} frames -> {p2}")
        print(f"[done] {time.time() - t0:.1f}s")
        return

    writer = VideoWriter(a.output, W, H, info["fps_str"], a.input if info["has_audio"] else None,
                         a.crf, a.preset, info["color_range"])
    if not info["has_audio"]:
        print("[audio] input has no audio stream -> video-only output")
    shot_at = {s: (k, e) for k, (s, e) in enumerate(shots)}
    log = []
    i = 0
    while i < n:
        if i not in shot_at:              # black / transition frames pass through untouched
            writer.write(frames[i]); i += 1; continue
        sid, e = shot_at[i]
        ts = time.time()
        print(f"[shot {sid}] depth {i}-{e - 1} ...", flush=True)
        raw = est.infer(frames[i:e], fps, cache_key=f"{vkey}_{i}_{e}")
        proc = ShotProcessor(a, device, frames[i:e], raw, face_det, fps, scale)
        print(f"[shot {sid}] depth {time.time() - ts:.0f}s, faces in {proc.n_faces}/{e - i} frames; rendering",
              flush=True)
        for j in range(e - i):
            r = proc.process(j)
            writer.write(r["out"])
            log.append((i + j, sid, r["z_raw"], r["z"]))
            if j % 20 == 0:
                print(f"  frame {i + j}/{n}  z_focus={r['z']:.3f}  ({time.time() - ts:.0f}s)", flush=True)
        del proc, raw
        i = e
    writer.close()
    np.savetxt(os.path.splitext(a.output)[0] + "_focus_log.csv", np.array(log), delimiter=",",
               header="frame,shot,z_raw,z_focus", fmt=["%d", "%d", "%.4f", "%.4f"])
    print(f"[done] {a.output}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
