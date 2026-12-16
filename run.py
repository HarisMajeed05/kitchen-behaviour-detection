"""Full pipeline for one video: tracking, per person features, the four behaviours, result CSV and overlay.

    python run.py --video data/002.mp4 --output outputs
"""
import argparse
import re
import time
from argparse import Namespace
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

import behaviours as B
import track

SAMPLE_STEP = 4  # I look at every 4th frame, that is about 7 samples per second
ACTION_CLIP = 16
ACTION_STRIDE = 2  # run the action model every 2nd sample
EMBEDDER_TAGS = ["openclip:ViT-B-16:laion2b_s34b_b88k", "siglip:google/siglip-base-patch16-224"]


def iou_matrix(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_pose(boxes, pose_boxes, thresh=0.25):
    """Greedy match of tracked boxes to pose boxes by IoU, returns the pose index for each box or -1."""
    out = [-1] * len(boxes)
    if len(boxes) == 0 or len(pose_boxes) == 0:
        return out
    iou = iou_matrix(np.array(boxes), np.array(pose_boxes))
    while iou.size and iou.max() > thresh:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        out[i] = int(j)
        iou[i, :] = 0
        iou[:, j] = 0
    return out


def open_video(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"could not find the video {path}")
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or n <= 0:
        raise SystemExit(f"could not read the video {path}, it is empty or in a format OpenCV cannot open")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    return cap, n, fps, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def extract(video, out_dir, args):
    """Track every frame and compute person features on every SAMPLE_STEP frame. Cached per video."""
    from ultralytics import YOLO
    cache = out_dir / f"feat_{video.stem}.npz"
    if cache.exists() and not args.refresh:
        return dict(np.load(cache, allow_pickle=False))
    cap, n, fps, w, h = open_video(video)
    start, stop = int(args.start * fps), n if args.duration <= 0 else min(n, int((args.start + args.duration) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    tuned = track.TUNED["hybridsort"]
    ns = Namespace(tracker="hybridsort", params=dict(tuned["params"]), buffer=None, high=None, low=None,
                   reid_model="", no_reid=True)
    rects = track.tile_rects(args.tiles, w, h)
    lanes = [track.Lane(ns, t) for t in range(len(rects))]
    detector = track.Detector(args.det_model, 960, 1)
    pose = YOLO(args.pose_model)
    embedders = [B.get_embedder(t) for t in EMBEDDER_TAGS]
    action = B.ActionModel()
    wash_ids = [i for i, l in enumerate(action.labels) if "washing hands" in l]
    print(f"extracting {video.name}: {stop - start} frames, {len(rects)} tile(s), washing class ids {wash_ids}")

    rec = {k: [] for k in ("frame", "gid", "box", "kp", "vis", "skin", "ref", "motion")}
    pending = {r: [] for r in B.REGIONS}  # crops waiting for the embedders
    emb = [{r: [] for r in B.REGIONS} for _ in embedders]
    act_rows, act_index = [], []
    trk, cuts = [], []
    buffers, last_seen = {}, {}
    prev_sig, prev_gray, sample_no, t0 = None, None, 0, time.time()

    def flush():
        if not pending["upper"]:
            return
        for e, store in zip(embedders, emb):
            for r in B.REGIONS:
                store[r].append(e.images(pending[r]))
        for r in B.REGIONS:
            pending[r] = []

    for i in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        sig = track.frame_signature(frame)
        if prev_sig is not None and float(np.abs(sig - prev_sig).mean()) > 30.0:
            cuts.append(i)
            for lane in lanes:
                lane.reset()
            buffers.clear()
            last_seen.clear()
            prev_gray = None
        prev_sig = sig

        persons = []  # (gid, global box, conf, tile)
        for lane, (x0, y0, x1, y1) in zip(lanes, rects):
            crop = frame[y0:y1, x0:x1]
            d = detector(crop)
            d = d[d[:, 4] >= tuned["conf"]][:, :6]
            for uid, bx1, by1, bx2, by2, conf in lane.update(d, crop):
                gid = lane.tile * 1_000_000 + int(uid)
                persons.append((gid, np.array([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0]), float(conf), lane.tile))
                trk.append((i, gid, bx1 + x0, by1 + y0, bx2 + x0, by2 + y0, conf))

        if (i - start) % SAMPLE_STEP:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if persons:
            pboxes, pkps = [], []
            for (x0, y0, x1, y1) in rects:
                r = pose.predict(frame[y0:y1, x0:x1], imgsz=960, conf=0.2, device=0, half=True, verbose=False)[0]
                if r.keypoints is not None and len(r.boxes):
                    k = r.keypoints.data.cpu().numpy().copy()
                    k[:, :, 0] += x0
                    k[:, :, 1] += y0
                    b = r.boxes.xyxy.cpu().numpy().copy()
                    b[:, [0, 2]] += x0
                    b[:, [1, 3]] += y0
                    pboxes += list(b)
                    pkps += list(k)
            match = match_pose([p[1] for p in persons], pboxes)
            todo = []
            for (gid, box, conf, tile), m in zip(persons, match):
                kp = pkps[m] if m >= 0 else np.zeros((17, 3), np.float32)
                crops, vis = B.person_regions(frame, box, kp)
                sw = float(np.linalg.norm(kp[B.L_SH, :2] - kp[B.R_SH, :2])) if kp[B.L_SH, 2] > B.KC and kp[B.R_SH, 2] > B.KC else 0.0
                skin, has_ref = B.arm_cues(frame, kp, sw) if m >= 0 else (np.full(4, np.nan, np.float32), False)
                mot = B.hand_motion(prev_gray, gray, kp, box)
                for r in B.REGIONS:
                    pending[r].append(crops[r])
                rec["frame"].append(i)
                rec["gid"].append(gid)
                rec["box"].append(box)
                rec["kp"].append(kp)
                rec["vis"].append([vis["head"], vis["hand_l"], vis["hand_r"], vis["arm_l"], vis["arm_r"], vis["torso"]])
                rec["skin"].append(skin)
                rec["ref"].append(has_ref)
                rec["motion"].append(mot)
                # rolling clip of this person for the action model
                side = 1.15 * max(box[2] - box[0], box[3] - box[1])
                buffers.setdefault(gid, deque(maxlen=ACTION_CLIP)).append(
                    B.square_crop(frame, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side))
                last_seen[gid] = sample_no
                if sample_no % ACTION_STRIDE == 0 and len(buffers[gid]) >= 8:
                    todo.append((len(rec["frame"]) - 1, gid))
            for gid in [g for g, s in last_seen.items() if sample_no - s > 3]:
                buffers.pop(gid, None)
                last_seen.pop(gid, None)
            for j in range(0, len(todo), 8):
                part = todo[j:j + 8]
                clips = []
                for _, gid in part:
                    frames = list(buffers[gid])
                    clips.append(np.stack([frames[k] for k in np.linspace(0, len(frames) - 1, ACTION_CLIP).round().astype(int)]))
                act_rows.append(action.logits(clips))
                act_index += [r for r, _ in part]
        prev_gray = gray.astype(np.float32)
        sample_no += 1
        if len(pending["upper"]) >= 480:
            flush()
        if sample_no % 200 == 0:
            print(f"  {i - start + 1}/{stop - start} frames, {len(rec['frame'])} person samples, {time.time() - t0:.0f}s")
    cap.release()
    flush()

    R = len(rec["frame"])
    out = {"fps": np.float64(fps), "n_frames": np.int64(stop - start), "start": np.int64(start), "w": np.int64(w), "h": np.int64(h),
           "step": np.int64(SAMPLE_STEP), "cuts": np.array(cuts, np.int64), "trk": np.array(trk, np.float32).reshape(-1, 7),
           "rec_frame": np.array(rec["frame"], np.int64), "rec_gid": np.array(rec["gid"], np.int64),
           "rec_box": np.array(rec["box"], np.float32).reshape(R, 4), "rec_kp": np.array(rec["kp"], np.float32).reshape(R, 17, 3),
           "rec_vis": np.array(rec["vis"], np.float32).reshape(R, 6), "rec_skin": np.array(rec["skin"], np.float32).reshape(R, 4),
           "rec_ref": np.array(rec["ref"], bool), "rec_motion": np.array(rec["motion"], np.float32).reshape(R, 2),
           "models": np.array([e.tag for e in embedders]), "wash_ids": np.array(wash_ids, np.int64)}
    act = np.full((R, len(action.labels)), np.nan, np.float16)
    if act_rows:
        act[np.array(act_index)] = np.concatenate(act_rows)
    out["rec_act"] = act
    for k, store in enumerate(emb):
        for r in B.REGIONS:
            out[f"emb{k}_{r}"] = np.concatenate(store[r]) if store[r] else np.zeros((0, 1), np.float16)
    np.savez_compressed(cache, **out)
    print(f"saved {cache.name}: {R} person samples in {time.time() - t0:.0f}s")
    return out


HAND_VERSION = 5  # bump this when the head or hand crops change, the cache is then extended again
HAND_REGIONS = ["head", "hand_tl", "hand_tr"]


def extend(F, video, out_dir):
    """Add the head and hand crop embeddings and the forearm skin cue to a cached video, using the stored keypoints."""
    cache = out_dir / f"feat_{video.stem}.npz"
    if "hand_ver" in F and int(F["hand_ver"]) == HAND_VERSION:
        return F
    cap, n, fps, w, h = open_video(video)
    embedders = [B.get_embedder(t) for t in EMBEDDER_TAGS]
    R = len(F["rec_frame"])
    crops = [[] for _ in HAND_REGIONS]
    fskin = np.full((R, 2), np.nan, np.float32)
    order = np.argsort(F["rec_frame"], kind="stable")
    wanted = F["rec_frame"][order]
    pos, i = -1, 0
    while i < R:  # I read forward and never seek, seeking drops frames near the end of some files
        ok = cap.grab()
        if not ok:
            raise SystemExit(f"video ended early at frame {pos + 1} while adding hand features to {video}")
        pos += 1
        if pos < wanted[i]:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            raise SystemExit(f"could not decode frame {pos} of {video}")
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        while i < R and wanted[i] == pos:
            r = order[i]
            head = B.head_crop(frame, F["rec_box"][r], F["rec_kp"][r])
            for lst, c in zip(crops, [head] + B.hand_crops(frame, F["rec_kp"][r], F["rec_box"][r])):
                lst.append(c)
            fskin[r] = B.forearm_skin(ycc, F["rec_kp"][r])
            i += 1
    cap.release()
    for k, e in enumerate(embedders):
        for name, lst in zip(HAND_REGIONS, crops):
            emb = np.concatenate([e.images(lst[j:j + 2000]) for j in range(0, R, 2000)])
            back = np.zeros_like(emb)
            back[order] = emb  # the crops were made in frame order, I put them back in record order
            F[f"emb{k}_{name}"] = back
    F.pop("rec_hskin", None)
    F["rec_fskin"] = fskin
    F["hand_ver"] = np.int64(HAND_VERSION)
    np.savez_compressed(cache, **F)
    print(f"extended {cache.name} with hand crops and the forearm skin cue")
    return F


BEHAVIOURS = ["T1", "T2", "T3", "T4"]
ALLOWED = {"T1": {"gloves", "bare_hands", "not_visible"}, "T2": {"half_sleeve", "full_sleeve", "not_visible"},
           "T3": {"cap", "bare_head", "not_visible"}, "T4": {"washing", "not_washing", "not_visible"}}
COLUMNS = ["video_id", "behaviour", "state", "start_sec", "end_sec", "confidence"]


def validate_rows(rows, duration, fps):
    """Check one video's rows. Returns a list of problems, an empty list means the file is fine."""
    problems = []
    tol = 1.0 / fps + 1e-3
    for beh in BEHAVIOURS:
        r = sorted((x for x in rows if x["behaviour"] == beh), key=lambda x: x["start_sec"])
        if not r:
            problems.append(f"{beh}: no intervals")
            continue
        if abs(r[0]["start_sec"]) > 1e-6:
            problems.append(f"{beh}: first interval starts at {r[0]['start_sec']}, not 0")
        if abs(r[-1]["end_sec"] - duration) > tol:
            problems.append(f"{beh}: last interval ends at {r[-1]['end_sec']}, video is {duration:.3f} s")
        for i, x in enumerate(r):
            if x["state"] not in ALLOWED[beh]:
                problems.append(f"{beh}: state '{x['state']}' is not allowed")
            if not x["start_sec"] < x["end_sec"]:
                problems.append(f"{beh}: interval {i} has start >= end")
            if i and abs(x["start_sec"] - r[i - 1]["end_sec"]) > 1e-6:
                problems.append(f"{beh}: gap or overlap between {r[i - 1]['end_sec']} and {x['start_sec']}")
            c = x.get("confidence")
            if c is not None and c != "" and not 0 <= float(c) <= 1:
                problems.append(f"{beh}: confidence {c} outside 0..1")
    return problems


def write_csv(path, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["start_sec"], r["end_sec"] = float(r["start_sec"]), float(r["end_sec"])
    return rows


def validate_file(csv_path, video_path):
    """Validate a results CSV against the real length of the video. Returns the list of problems."""
    cap, n, fps, w, h = open_video(Path(video_path))
    cap.release()
    return validate_rows(read_csv(csv_path), n / fps, fps)


def score_video(F, tc, aggregate_rule):
    """Run the scoring and smoothing for all four behaviours. Returns rows, the timelines and the raw scores."""
    rows, timelines, scores = [], {}, {}
    stem = str(F["stem"]) if "stem" in F else "video"
    for beh in BEHAVIOURS:
        cfg = B.CONFIG[beh]
        p0, vis = B.person_scores(F, tc, beh)
        post = B.person_posteriors(F, p0, vis, cfg["temp"], cfg["eps"], cfg["vis_thr"])
        frames, pa, w, seen = B.aggregate(F, post, vis, aggregate_rule, vis_thr=cfg["vis_thr"])
        # not_visible only when nobody is detected at all for a long stretch, otherwise I keep the last known state
        present = np.isin(frames, F["rec_frame"])
        hidden = B.hidden_stretches(present, frames, F)
        iv = B.to_intervals(beh, frames, pa, w, hidden, F, cfg["min_seg"])
        scores[beh] = (p0, vis)
        timelines[beh] = dict(frames=frames, p=B.fill_gaps(pa), hidden=hidden, intervals=iv)
        for state, a, b, c in iv:
            rows.append(dict(video_id=stem, behaviour=beh, state=state, start_sec=a, end_sec=b, confidence=c))
    return rows, timelines, scores


COLORS = {"T1": {"gloves": (60, 160, 60), "bare_hands": (60, 120, 230)},
          "T2": {"half_sleeve": (200, 140, 40), "full_sleeve": (120, 60, 160)},
          "T3": {"cap": (60, 160, 160), "bare_head": (170, 170, 60)},
          "T4": {"washing": (230, 160, 40), "not_washing": (110, 110, 110)}}
NOT_VISIBLE = (60, 60, 60)
LABELS = {"T1": "hands", "T2": "sleeves", "T3": "head", "T4": "washing"}


def state_at(rows, beh, t):
    for r in rows:
        if r["behaviour"] == beh and r["start_sec"] <= t < r["end_sec"]:
            return r["state"]
    return rows[-1]["state"] if rows else ""


def draw_timeline(rows, duration, width, row_h=14, t0=0.0, cursor=None):
    """Four coloured strips, one per behaviour, with an optional cursor."""
    img = np.full((row_h * 4 + 4, width, 3), 30, np.uint8)
    for i, beh in enumerate(BEHAVIOURS):
        y = 2 + i * row_h
        for r in rows:
            if r["behaviour"] != beh:
                continue
            x1 = int((r["start_sec"] - t0) / duration * width)
            x2 = int((r["end_sec"] - t0) / duration * width)
            col = COLORS[beh].get(r["state"], NOT_VISIBLE)
            cv2.rectangle(img, (max(x1, 0), y), (min(max(x2, x1 + 1), width), y + row_h - 2), col, -1)
    if cursor is not None:
        x = int(np.clip((cursor - t0) / duration * width, 0, width - 1))
        cv2.line(img, (x, 0), (x, img.shape[0] - 1), (255, 255, 255), 2)
    return img


def write_overlay(video, F, rows, path, start, duration):
    """overlay.mp4: boxes with IDs, the current state of T1 to T4 as text and a timeline strip with a moving cursor."""
    cap, n, fps, w, h = open_video(video)
    first = int(F["start"])
    last = first + int(F["n_frames"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    scale = min(1.0, 1280 / w)
    ow, oh = int(w * scale), int(h * scale)
    strip_h = 4 * 14 + 4
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh + strip_h))
    if not vw.isOpened():
        raise SystemExit(f"could not open {path} for writing")
    trk = F["trk"]
    by_frame = {}
    for r in trk:
        by_frame.setdefault(int(r[0]), []).append(r)
    total = (last - first) / fps
    base = draw_timeline(rows, total, ow)
    for i in range(first, last):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (ow, oh)) if scale < 1 else frame
        t = (i - first) / fps
        for r in by_frame.get(i, []):
            x1, y1, x2, y2 = [int(v * scale) for v in r[2:6]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"ID {int(r[1]) % 1000000}", (x1 + 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for j, beh in enumerate(BEHAVIOURS):
            st = state_at(rows, beh, t)
            col = COLORS[beh].get(st, NOT_VISIBLE)
            cv2.rectangle(frame, (8, 8 + j * 30), (300, 34 + j * 30), (0, 0, 0), -1)
            cv2.rectangle(frame, (8, 8 + j * 30), (16, 34 + j * 30), col, -1)
            cv2.putText(frame, f"{beh} {LABELS[beh]}: {st}", (22, 28 + j * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        strip = base.copy()
        x = int(np.clip(t / total * ow, 0, ow - 1))
        cv2.line(strip, (x, 0), (x, strip_h - 1), (255, 255, 255), 2)
        vw.write(np.vstack([frame, strip]))
    vw.release()
    cap.release()


def review_crop(frame, F, r, beh):
    """The crop a person would look at to judge this behaviour."""
    if beh == "T1":
        hl, hr = B.hand_crops(frame, F["rec_kp"][r], F["rec_box"][r])[:2]
        half = hl.shape[1] // 2  # both hands side by side, half of each crop is enough to judge
        return np.hstack([cv2.resize(c, (half, hl.shape[0])) for c in (hl, hr)])
    crops, _ = B.person_regions(frame, F["rec_box"][r], F["rec_kp"][r])
    return crops[{"T2": "upper", "T3": "head", "T4": "hands"}[beh]]


def write_review(video, F, rows, scores, path, per_state=8):
    """One image per video: the four timelines and example crops for every state, so I can check them by eye."""
    cap, n, fps, w, h = open_video(video)
    duration = int(F["n_frames"]) / fps
    width, cell = 1600, 200
    strip = draw_timeline(rows, duration, width, row_h=22)
    cv2.putText(strip, f"{video.stem} {duration:.0f} s, rows from the top: T1 hands, T2 sleeves, T3 head, T4 washing", (6, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    out = [cv2.copyMakeBorder(strip, 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))]
    rec_t = (F["rec_frame"] - int(F["start"])) / fps
    for beh in BEHAVIOURS:
        p0, vis = scores[beh]
        thr = B.CONFIG[beh]["vis_thr"]
        for state in B.STATES[beh]:
            ok = np.array([state_at(rows, beh, t) == state for t in rec_t]) & (vis >= thr)
            idx = np.where(ok)[0]
            row = np.full((cell, width, 3), 20, np.uint8)
            cv2.putText(row, f"{beh} {state}: {len(idx)} samples", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if len(idx):
                pick = idx[np.linspace(0, len(idx) - 1, min(per_state, len(idx))).astype(int)]
                for j, r in enumerate(pick):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(F["rec_frame"][r]))
                    good, frame = cap.read()
                    if not good:
                        continue
                    im = cv2.resize(review_crop(frame, F, r, beh), (cell - 4, cell - 24))
                    x = j * cell
                    row[22:22 + im.shape[0], x:x + im.shape[1]] = im
                    cv2.putText(row, f"{rec_t[r]:.0f}s id{int(F['rec_gid'][r]) % 1000000}", (x + 2, cell - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            out.append(row)
    cap.release()
    cv2.imwrite(str(path), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 85])


def slice_features(F, start_s, duration_s):
    """Keep only the part of a cached video between start_s and start_s + duration_s."""
    fps, n = float(F["fps"]), int(F["n_frames"])
    a = int(start_s * fps)
    b = n if duration_s <= 0 else min(n, int((start_s + duration_s) * fps))
    if a >= b:
        raise SystemExit(f"the segment starts at {start_s} s but the video is only {n / fps:.1f} s long")
    keep = (F["rec_frame"] >= a) & (F["rec_frame"] < b)
    G = dict(F)
    for k in F:
        if k.startswith(("rec_", "emb")) and F[k].shape[:1] == keep.shape:
            G[k] = F[k][keep]
    t = F["trk"]
    G["trk"] = t[(t[:, 0] >= a) & (t[:, 0] < b)]
    G["start"], G["n_frames"] = np.int64(a), np.int64(b - a)
    return G


def main():
    ap = argparse.ArgumentParser(description="Hand covering, sleeves, head covering and hand washing from a kitchen video.")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--output", default="outputs", help="output folder")
    ap.add_argument("--aggregate", default="prominent", choices=["primary", "prominent", "vote", "sink"],
                    help="how several people become one result (default prominent)")
    ap.add_argument("--tiles", default="", help="split each frame into CxR tiles, for example 3x4")
    ap.add_argument("--overlay", action="store_true", help="also write overlay.mp4")
    ap.add_argument("--start", type=float, default=0, help="start in seconds, for tests and the demo")
    ap.add_argument("--duration", type=float, default=0, help="length in seconds, 0 means to the end")
    ap.add_argument("--det-model", default="yolo11s.pt")
    ap.add_argument("--pose-model", default="yolo11s-pose.pt")
    ap.add_argument("--refresh", action="store_true", help="ignore the cached features")
    ap.add_argument("--validate", action="store_true", help="only validate the CSV files already in the output folder")
    args = ap.parse_args()
    video = Path(args.video)
    out_dir = Path(args.output)
    if args.start < 0 or args.duration < 0:
        raise SystemExit("--start and --duration must not be negative")
    if args.tiles and not re.fullmatch(r"[1-9][0-9]?x[1-9][0-9]?", args.tiles):
        raise SystemExit("--tiles must look like 3x4")
    open_video(video)[0].release()  # fails early with a clear message
    if not torch.cuda.is_available():
        print("warning: no GPU found, running on the CPU. This works but is much slower.")
    results = out_dir / "results"
    review = out_dir / "review"
    if args.validate:
        csv_path = results / f"{video.stem}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"there is no {csv_path} to validate, run the pipeline first")
        problems = validate_file(csv_path, video)
        print("\n".join(problems) if problems else f"{csv_path} is valid")
        raise SystemExit(1 if problems else 0)
    for d in (out_dir, results, review):
        d.mkdir(parents=True, exist_ok=True)

    seg = args.start > 0 or args.duration > 0
    stem = video.stem + (f"_{int(args.start)}s_{int(args.duration)}s" if seg else "")
    full = Namespace(**{**vars(args), "start": 0.0, "duration": 0.0})  # the cache always holds the whole video
    F = extract(video, out_dir, full)
    F = extend(F, video, out_dir)
    if seg:
        F = slice_features(F, args.start, args.duration)
    F["stem"] = np.array(video.stem)
    tc = B.TextCache([str(t) for t in F["models"]])
    rows, timelines, scores = score_video(F, tc, args.aggregate)
    cap, n, fps, w, h = open_video(video)
    cap.release()
    duration = int(F["n_frames"]) / float(F["fps"])
    problems = validate_rows(rows, duration, float(F["fps"]))
    if problems:
        raise SystemExit("the result file would be invalid:\n  " + "\n  ".join(problems))
    for r in rows:
        r["video_id"] = video.stem
    if seg:  # a segment must not end up in the results of the whole video
        csv_path = out_dir / f"segment_{stem}.csv"
        write_csv(csv_path, rows)
        write_review(video, F, rows, scores, review / f"segment_{stem}_review.jpg")
    else:
        csv_path = results / f"{stem}.csv"
        write_csv(csv_path, rows)
        write_review(video, F, rows, scores, review / f"{stem}_review.jpg")
        # the combined file holds every per video file that sits in the results folder
        combined = []
        for f in sorted(results.glob("*.csv")):
            if f.name != "all_videos.csv":
                combined += read_csv(f)
        write_csv(results / "all_videos.csv", combined)
    print(f"wrote {csv_path} ({len(rows)} intervals, validated)")
    if args.overlay:
        write_overlay(video, F, rows, out_dir / "overlay.mp4", args.start, args.duration)
        print(f"wrote {out_dir / 'overlay.mp4'}")


if __name__ == "__main__":
    main()
