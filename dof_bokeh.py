#!/usr/bin/env python3
"""Cinema-grade shallow depth of field for video (85mm f/1.4 look) on top of Video Depth Anything.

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
    return a


def file_key(path):
    st = os.stat(path)
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    h.update(f"{st.st_size}".encode())
    return h.hexdigest()[:16]


class ShotProcessor:
    """Holds all per-shot state. A new instance is created at every cut."""

    def __init__(self, args, device, frames, raw_disp, face_det, fps, scale):
        self.args, self.device, self.frames, self.fps = args, device, frames, fps
        self.norm = shot_normalizer(raw_disp)
        self.raw = raw_disp
        self.refiner = DepthRefiner(device, temporal=args.temporal)
        self.euro = OneEuro(fps, args.focus_min_cutoff, args.focus_beta)
        self.euro_back = OneEuro(fps, args.focus_min_cutoff, args.focus_beta)
        self.back = None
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
        z_raw = sample_focus(disp.cpu().numpy(), self.boxes[i])
        z = self.euro(z_raw)
        back = self._back(disp, i, z)
        return dict(i=i, disp=disp, z=z, z_raw=z_raw, back=back, box=self.boxes[i])

    def coc(self, st, aperture=None):
        a = self.args
        if a.coc_model == "artistic":
            return B.compute_coc(st["disp"], st["z"], self.max_blur, a.dof_zone, a.fg_blur_scale,
                                 a.falloff, st["back"])
        if aperture is not None:
            self.lens.N = float(aperture)
        return B.compute_coc_physical(st["disp"], st["z"], self.lens, a.dof_zone, a.fg_blur_scale,
                                      st["back"], self.max_blur)

    def process(self, i, aperture=None):
        return self.render(self.analyze(i), aperture)

    def render(self, st, aperture=None):
        a = self.args
        rgb = self.frames[st["i"]]
        coc = self.coc(st, aperture)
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
    if a.coc_model == "physical":
        print(f"[lens] {B.Lens(a.focal_length, a.aperture, a.focus_distance_m, a.source_aperture, a.background_distance_m, (H, W)).describe()}")
    print(f"[scenes] {n} frames, {int(black.sum())} black, shots: " +
          ", ".join(f"#{k}:{s}-{e - 1} ({s / fps:.2f}-{(e - 1) / fps:.2f}s)" for k, (s, e) in enumerate(shots)))

    face_model = a.face_model or os.path.join(a.checkpoints, "face_detection_yunet_2023mar.onnx")
    face_det = FaceDetector(face_model)
    est = DepthEstimator(a.encoder, a.checkpoints, device, a.input_size, a.fp32, a.cache_dir)
    vkey = file_key(a.input)
    out_dir = os.path.dirname(os.path.abspath(a.output)) or "."
    os.makedirs(out_dir, exist_ok=True)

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
