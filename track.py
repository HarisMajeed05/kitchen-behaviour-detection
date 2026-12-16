# YOLO person detection plus a tracker, scored without labels. run.py reuses the Detector and Lane from here.
#
# score = 100 * coverage * (1 - short_frac) * (1 - switch_frac)
#   coverage    = min(1, tracked people per frame / raw detector people per frame)
#   short_frac  = tracks shorter than 1 s / unique ids
#   switch_frac = id switch proxy / unique ids (max 1)
# the raw numbers are always logged next to the score, see NOTES.md
import argparse
import dataclasses
import inspect
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PERSON_CLASS = 0  # COCO id for person
CONF_FLOOR = 0.10  # detections are cached down to this score and filtered later with --conf
DEVICE = 0 if torch.cuda.is_available() else "cpu"
HALF = torch.cuda.is_available()

# BoxMOT tracker name -> (class name, config class name)
BOXMOT = {
    "bytetrack": ("ByteTrack", "ByteTrackConfig"),
    "botsort": ("BotSort", "BotSortConfig"),
    "ocsort": ("OcSort", "OcSortConfig"),
    "deepocsort": ("DeepOcSort", "DeepOcSortConfig"),
    "strongsort": ("StrongSort", "StrongSortConfig"),
    "hybridsort": ("HybridSort", "HybridSortConfig"),
    "boosttrack": ("BoostTrack", "BoostTrackConfig"),
    "occluboost": ("OccluBoost", "OccluBoostConfig"),
    "sfsort": ("SFSORT", "SFSORTConfig"),
}
# Ultralytics built in trackers are named ul-<yaml name>, for example ul-bytetrack
ULTRA = {"ul-bytetrack", "ul-botsort", "ul-ocsort", "ul-deepocsort", "ul-tracktrack", "ul-fasttrack"}

# settings from my search on 003 and 001. hybridsort won, the other two came next.
# reid stays off, people in the same black shirt and apron look alike at this resolution
TUNED = {
    "hybridsort": {"params": {"use_byte": True}, "no_reid": True, "conf": 0.15},
    "ocsort": {"params": {"use_byte": True, "max_age": 90}},
    "botsort": {"params": {"max_lost_frames": 90, "track_high_thresh": 0.4}, "no_reid": True},
}

# friendly flags -> the real parameter name of each tracker
BUFFER_KEY = {"bytetrack": "max_lost_frames", "botsort": "max_lost_frames"}
HIGH_KEY = {"bytetrack": "track_thresh", "botsort": "track_high_thresh", "sfsort": "high_th",
            "hybridsort": "track_thresh"}
LOW_KEY = {"bytetrack": "min_conf", "botsort": "track_low_thresh", "ocsort": "min_conf",
           "hybridsort": "low_thresh", "occluboost": "track_low_thresh", "sfsort": "low_th"}

LOG_COLUMNS = ["time", "video", "start", "duration", "tracker", "params", "reid_model", "weights", "imgsz",
               "conf", "slices", "tiles", "cut_thresh", "frames", "cuts", "unique_ids", "mean_len",
               "median_len", "short_tracks", "id_switch", "dup_rate", "tracked_per_frame", "raw_per_frame", "coverage",
               "fps_track", "fps_pipeline", "score"]


def parse_value(text):
    # I parse values as JSON so nothing is ever evaluated as code
    try:
        return json.loads(text)
    except ValueError:
        return text


class Detector:
    # YOLO person detector, can also run on overlapping slices (i dropped that, see NOTES.md)
    def __init__(self, weights, imgsz, slices):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.slices = slices

    def _predict(self, images):
        res = self.model.predict(images, classes=[PERSON_CLASS], imgsz=self.imgsz, conf=CONF_FLOOR,
                                 device=DEVICE, half=HALF, verbose=False)
        return [np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]
                for r in res]

    def __call__(self, img):
        if self.slices <= 1:
            return self._predict([img])[0].astype(np.float32)
        h, w = img.shape[:2]
        n = self.slices
        sw, sh = int(w / n * 1.25), int(h / n * 1.25)  # 25 percent bigger so slices overlap
        crops, origins = [img], [(0, 0)]
        for r in range(n):
            for c in range(n):
                x0 = min(max(int(c * w / n - 0.125 * w / n), 0), w - sw)
                y0 = min(max(int(r * h / n - 0.125 * h / n), 0), h - sh)
                crops.append(img[y0:y0 + sh, x0:x0 + sw])
                origins.append((x0, y0))
        out = []
        for d, (x0, y0) in zip(self._predict(crops), origins):
            d = d.copy()
            d[:, [0, 2]] += x0
            d[:, [1, 3]] += y0
            out.append(d)
        d = np.concatenate(out).astype(np.float32)
        if len(d) == 0:
            return d
        from torchvision.ops import nms
        keep = nms(torch.from_numpy(d[:, :4]), torch.from_numpy(d[:, 4]), 0.55).numpy()
        return d[keep]


class BoxmotTracker:
    def __init__(self, name, params, reid_model, use_reid):
        import boxmot
        cls_name, cfg_name = BOXMOT[name]
        cfg_cls = getattr(boxmot, cfg_name)
        valid = {f.name for f in dataclasses.fields(cfg_cls)}
        bad = set(params) - valid
        if bad:
            raise SystemExit(f"{name} has no parameter {sorted(bad)}. Valid ones: {sorted(valid)}")
        params = dict(params)
        if "use_embeddings" in valid and not use_reid and name != "strongsort":
            params.setdefault("use_embeddings", False)
        cfg = cfg_cls(**params)
        cls = getattr(boxmot, cls_name)
        kwargs = {}
        wants_reid = getattr(cfg, "use_embeddings", False) or name == "strongsort"
        if "reid" in inspect.signature(cls.__init__).parameters and wants_reid:
            kwargs["reid"] = boxmot.ReIDConfig(reid_model, device="cuda:0", precision="fp16")
        self.t = cls(cfg, **kwargs)

    def update(self, dets, frame):
        return self.t.update(dets, frame)

    def reset(self):
        self.t.reset()


class UltraTracker:
    def __init__(self, name, params):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        cfg = YAML.load(check_yaml(name[3:] + ".yaml"))
        bad = set(params) - set(cfg)
        if bad:
            raise SystemExit(f"{name} has no parameter {sorted(bad)}. Valid ones: {sorted(cfg)}")
        cfg.update(params)
        if cfg.get("with_reid") and cfg.get("model", "auto") == "auto":
            cfg["model"] = "yolo11n-cls.pt"  # no detector features with cached detections, so I use a small cls model
        cfg = IterableSimpleNamespace(**cfg)
        cfg.device = torch.device("cuda:0")
        self.Boxes = Boxes
        self.t = TRACKER_MAP[cfg.tracker_type](args=cfg)

    def update(self, dets, frame):
        return self.t.update(self.Boxes(dets, frame.shape[:2]), frame)

    def reset(self):
        self.t.reset()


def make_tracker(args):
    params = dict(args.params)
    if args.buffer is not None:
        params["track_buffer" if args.tracker in ULTRA else BUFFER_KEY.get(args.tracker, "max_age")] = args.buffer
    if args.high is not None:
        params["track_high_thresh" if args.tracker in ULTRA else HIGH_KEY.get(args.tracker, "det_thresh")] = args.high
    if args.low is not None:
        params["track_low_thresh" if args.tracker in ULTRA else LOW_KEY.get(args.tracker, "min_conf")] = args.low
    args.effective_params = params
    if args.tracker in ULTRA:
        return UltraTracker(args.tracker, params)
    return BoxmotTracker(args.tracker, params, args.reid_model, not args.no_reid)


class Lane:
    # one tracker per tile. after a scene cut reset the ids start above the old ones so they stay unique
    def __init__(self, args, tile):
        self.tracker = make_tracker(args)
        self.tile = tile
        self.offset = 0
        self.seen = -1

    def reset(self):
        self.tracker.reset()
        self.offset = self.seen + 1

    def update(self, dets, frame):
        out = self.tracker.update(dets, frame)
        if out is None or len(out) == 0:
            return np.zeros((0, 6))
        rows = np.c_[out[:, 4] + self.offset, out[:, 0:4], out[:, 5]]
        self.seen = max(self.seen, int(rows[:, 0].max()))
        return rows


def frame_signature(frame):
    # a tiny grey thumbnail, the mean difference of two of them tells me about a scene cut
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def tile_rects(spec, w, h):
    if not spec:
        return [(0, 0, w, h)]
    cols, rows = (int(v) for v in spec.lower().split("x"))
    if w % cols or h % rows:
        print(f"warning: {w}x{h} does not split evenly into {spec}, the last column and row take the rest")
    xs = [i * (w // cols) for i in range(cols)] + [w]
    ys = [i * (h // rows) for i in range(rows)] + [h]
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(rows) for c in range(cols)]


def color_for(uid):
    rng = np.random.RandomState(int(uid) % (2 ** 31))
    return tuple(int(v) for v in rng.randint(60, 255, 3))


def draw(frame, tracks, rects, multi_tile):
    for x0, y0, x1, y1 in rects if multi_tile else []:
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90), 1)
    for tile, uid, bx1, by1, bx2, by2 in tracks:
        col = color_for(uid + tile * 7919)
        cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), col, 2)
        label = f"{tile}-{uid}" if multi_tile else str(uid)
        cv2.putText(frame, label, (int(bx1) + 2, int(by1) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return frame


def cache_file(out_dir, stem, start, duration, weights, imgsz, tiles, slices):
    key = f"{stem}_s{start:g}_d{duration:g}_{Path(weights).stem}_{imgsz}_t{tiles or '1x1'}_sl{slices}"
    return out_dir / f"dets_{key}.npz"


def load_cache(path, n):
    if not path.exists():
        return None
    z = np.load(path)
    if int(z["n"]) != n:
        return None
    return z["dets"], z["offsets"], float(z["det_time"])


def compute_metrics(rows, n_frames, raw_total, fps, cut_frames):
    # proxy metrics from the per frame rows (frame, id, x1, y1, x2, y2, conf, tile)
    df = pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2", "conf", "tile"])
    m = {"frames": n_frames, "cuts": len(cut_frames), "raw_per_frame": raw_total / max(n_frames, 1)}
    if df.empty:
        m.update(unique_ids=0, mean_len=0, median_len=0, short_tracks=0, id_switch=0, dup_rate=0, tracked_per_frame=0,
                 coverage=0, score=0)
        return m
    df["tile"] = df["tile"].astype(int)
    g = df.groupby("id")
    length = g["frame"].count()
    m["unique_ids"] = int(length.size)
    m["mean_len"] = round(float(length.mean()), 1)
    m["median_len"] = float(length.median())
    m["short_tracks"] = int((length < fps).sum())
    m["tracked_per_frame"] = round(len(df) / max(n_frames, 1), 3)
    m["coverage"] = round(min(1.0, m["tracked_per_frame"] / max(m["raw_per_frame"], 1e-6)), 3)
    m["id_switch"] = switch_proxy(df, int(df["frame"].max()), cut_frames)
    m["dup_rate"] = dup_rate(df)
    short_frac = m["short_tracks"] / m["unique_ids"]
    switch_frac = min(1.0, m["id_switch"] / m["unique_ids"])
    m["score"] = round(100 * m["coverage"] * (1 - short_frac) * (1 - switch_frac), 2)
    return m


def dup_rate(df):
    # share of boxes that sit at least 90 percent inside another box of the same frame
    dup = 0
    for _, f in df.groupby("frame"):
        if len(f) < 2:
            continue
        b = f[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        inter = ix * iy
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        inside = inter / (np.minimum(area[:, None], area[None, :]) + 1e-9)
        np.fill_diagonal(inside, 0)
        dup += int((inside.max(axis=1) > 0.9).sum())
    return round(dup / len(df), 4)


def switch_proxy(df, last_frame, cut_frames, gap=10):
    # counts a track that ends and another one that starts within `gap` frames and half a body height away
    g = df.sort_values("frame").groupby("id")
    first, last = g.first(), g.last()
    cuts = np.array(sorted(cut_frames))
    pairs = []
    for eid, e in last.iterrows():
        if e["frame"] >= last_frame:
            continue  # the track is still alive at the end of the clip, so it did not end
        cand = first[(first["frame"] > e["frame"]) & (first["frame"] <= e["frame"] + gap) & (first["tile"] == e["tile"])]
        for sid, s in cand.iterrows():
            if sid == eid or (len(cuts) and ((cuts > e["frame"]) & (cuts <= s["frame"])).any()):
                continue
            ecx, ecy = (e["x1"] + e["x2"]) / 2, (e["y1"] + e["y2"]) / 2
            scx, scy = (s["x1"] + s["x2"]) / 2, (s["y1"] + s["y2"]) / 2
            height = ((e["y2"] - e["y1"]) + (s["y2"] - s["y1"])) / 2
            dist = np.hypot(ecx - scx, ecy - scy)
            if dist < 0.5 * height:
                pairs.append((dist, eid, sid))
    used_e, used_s, count = set(), set(), 0
    for _, eid, sid in sorted(pairs):
        if eid not in used_e and sid not in used_s:
            used_e.add(eid)
            used_s.add(sid)
            count += 1
    return count


def save_sheet(path, shots, fps, start):
    tiles = []
    for idx, img in shots:
        img = cv2.resize(img, (480, int(img.shape[0] * 480 / img.shape[1])))
        cv2.putText(img, f"t={start + idx / fps:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(img)
    if not tiles:
        return
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


def log_run(out_dir, row):
    path = out_dir / "experiments.csv"
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--tracker", default="hybridsort", choices=sorted(BOXMOT) + sorted(ULTRA))
    ap.add_argument("--library-defaults", action="store_true", help="use the library defaults, not my tuned settings")
    ap.add_argument("--output", default="outputs", help="folder for videos, csv files and the cache")
    ap.add_argument("--model", default="yolo11s.pt", help="path to the YOLO model")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, help="detector score cut, 0.25 unless my tuned settings say otherwise")
    ap.add_argument("--start", type=float, default=0, help="clip start in seconds")
    ap.add_argument("--duration", type=float, default=0, help="clip length in seconds, 0 means to the end")
    ap.add_argument("--tiles", default="", help="split each frame into CxR tiles tracked separately, e.g. 3x4")
    ap.add_argument("--slices", type=int, default=1, help="sliced detection grid N for small people, 1 is off")
    ap.add_argument("--buffer", type=int, help="frames to keep lost tracks")
    ap.add_argument("--high", type=float, help="high score threshold of the tracker")
    ap.add_argument("--low", type=float, help="low score threshold of the tracker")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any other tracker parameter")
    ap.add_argument("--reid-model", default="osnet-x0-25-msmt17", help="BoxMOT ReID weights name")
    ap.add_argument("--no-reid", action="store_true", help="turn appearance matching off where it is optional")
    ap.add_argument("--cut-thresh", type=float, default=30.0, help="frame difference that counts as a scene cut")
    ap.add_argument("--no-cut-reset", action="store_true", help="do not reset trackers at scene cuts")
    ap.add_argument("--suffix", default="", help="added to the output name for tuned runs, e.g. _buf90")
    ap.add_argument("--no-video", action="store_true", help="skip the annotated video (search runs)")
    args = ap.parse_args()

    try:
        args.params = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    except ValueError:
        raise SystemExit("--set needs KEY=VALUE")
    tuned = {} if args.library_defaults else TUNED.get(args.tracker, {})
    args.params = {**tuned.get("params", {}), **args.params}  # flags I pass on the command line win
    args.no_reid = args.no_reid or tuned.get("no_reid", False)
    if args.conf is None:
        args.conf = tuned.get("conf", 0.25)
    if not torch.cuda.is_available():
        raise SystemExit("no GPU found, this script needs CUDA")
    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"could not find {video}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)  # BoxMOT is chatty

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_f = int(round(args.start * fps))
    n = total - start_f
    if args.duration > 0:
        n = min(n, int(round(args.duration * fps)))
    if not cap.isOpened() or n <= 0:
        raise SystemExit(f"{video} is empty or the clip is outside the video")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    rects = tile_rects(args.tiles, w, h)
    multi = len(rects) > 1
    lanes = [Lane(args, t) for t in range(len(rects))]
    name = f"{args.tracker}{args.suffix}_{video.stem}"

    cpath = cache_file(out_dir, video.stem, args.start, args.duration, args.model, args.imgsz, args.tiles, args.slices)
    cached = load_cache(cpath, n)
    detector = None if cached else Detector(args.model, args.imgsz, args.slices)
    new_dets, new_counts = [], []
    det_time = cached[2] if cached else 0.0

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out_dir / f"track_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    picks = {int((k + 0.5) * n / 6) for k in range(6)}  # the same 6 positions for every tracker
    shots, rows, cut_frames = [], [], set()
    raw_total, prev_sig, t_loop = 0, None, time.time()

    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            n = i
            break
        sig = frame_signature(frame)
        if prev_sig is not None and float(np.abs(sig - prev_sig).mean()) > args.cut_thresh:
            cut_frames.add(start_f + i)
            if not args.no_cut_reset:
                for lane in lanes:
                    lane.reset()
        prev_sig = sig

        if cached:
            dets = cached[0][cached[1][i]:cached[1][i + 1]]
        else:
            t0 = time.time()
            parts = []
            for tile, (x0, y0, x1, y1) in enumerate(rects):
                d = detector(frame[y0:y1, x0:x1])
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                parts.append(np.c_[d, np.full(len(d), tile)])
            dets = np.concatenate(parts).astype(np.float32)
            det_time += time.time() - t0
            new_dets.append(dets)
            new_counts.append(len(dets))
        dets = dets[dets[:, 4] >= args.conf]
        raw_total += len(dets)

        shown = []
        for lane, (x0, y0, x1, y1) in zip(lanes, rects):
            d = dets[dets[:, 6] == lane.tile][:, :6].copy()
            d[:, [0, 2]] -= x0
            d[:, [1, 3]] -= y0
            for uid, bx1, by1, bx2, by2, conf in lane.update(d, frame[y0:y1, x0:x1]):
                bx1, bx2, by1, by2 = bx1 + x0, bx2 + x0, by1 + y0, by2 + y0
                label = f"{lane.tile}-{int(uid)}" if multi else int(uid)
                rows.append((start_f + i, label, round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1),
                             round(float(conf), 3), lane.tile))
                shown.append((lane.tile, int(uid), bx1, by1, bx2, by2))
        if writer is not None or i in picks:
            frame = draw(frame, shown, rects, multi)
            if writer is not None:
                writer.write(frame)
            if i in picks:
                shots.append((i, frame.copy()))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{n} frames done")

    cap.release()
    if writer is not None:
        writer.release()
    if n == 0:
        raise SystemExit("could not read any frame")
    loop_time = time.time() - t_loop - (0 if cached else det_time)  # tracker side time only
    if not cached:
        counts = np.array(new_counts, dtype=np.int64)
        np.savez_compressed(cpath, dets=np.concatenate(new_dets), offsets=np.r_[0, np.cumsum(counts)],
                            n=n, det_time=det_time)

    m = compute_metrics(rows, n, raw_total, fps, cut_frames)
    m["fps_track"] = round(n / max(loop_time, 1e-6), 1)
    m["fps_pipeline"] = round(n / max(loop_time + det_time, 1e-6), 1)

    pd.DataFrame([r[:7] for r in rows], columns=["frame", "id", "x1", "y1", "x2", "y2", "conf"]).to_csv(
        out_dir / f"tracks_{name}.csv", index=False)
    save_sheet(out_dir / f"sheet_{name}.png", sorted(shots, key=lambda s: s[0]), fps, args.start)
    log_run(out_dir, {
        "time": datetime.now().strftime("%H:%M:%S"), "video": video.name, "start": args.start,
        "duration": args.duration, "tracker": args.tracker + args.suffix, "params": json.dumps(args.effective_params),
        "reid_model": "off" if args.no_reid else args.reid_model, "weights": Path(args.model).name,
        "imgsz": args.imgsz, "conf": args.conf, "slices": args.slices, "tiles": args.tiles or "1x1",
        "cut_thresh": args.cut_thresh, **{k: m[k] for k in LOG_COLUMNS if k in m}})

    print(f"\n{name}: {n} frames, {m['cuts']} scene cuts")
    for k in ["unique_ids", "mean_len", "median_len", "short_tracks", "id_switch", "dup_rate", "tracked_per_frame",
              "raw_per_frame", "coverage", "fps_track", "fps_pipeline", "score"]:
        print(f"  {k:18} {m[k]}")


if __name__ == "__main__":
    main()
