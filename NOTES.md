# Tracker comparison notes

## What I did
I needed stable person IDs so I can smooth the per person predictions (gloves, sleeves, cap, hand washing) over time. I had no labels, so I compared trackers with proxy metrics and by looking at the videos.

`track.py` is the runner I used for all the runs: YOLO11 person detection (class 0, half precision, GPU), then a tracker, then a video with boxes and IDs, a per frame CSV, the metrics and a contact sheet with 6 frames.

Things that mattered in the setup:
- Detections are cached per clip (down to score 0.10) so every tracker sees the same boxes and tracker only runs take seconds.
- I reset the tracker at scene cuts (mean frame difference above 30 on a small grey thumbnail). Without it IDs jump between unrelated shots.
- Video 001 is not a fixed 12 tile montage. The layout changes between 1 to 4 panels, with hard cuts (576 of them in 11 minutes), first person shots and a restaurant scene. Tiles are never a fixed equal size, so I track the whole frame. The `--tiles CxR` flag exists but I did not use it on real data.
- Search clips: 60 s of 003 (crowded kitchen, equipment in the way, same black shirts) from 30 s, and 60 s of 001 from 60 s (several people, a few cuts). Winners then ran on the full videos.

## Metrics (no ground truth)
Unique IDs, mean and median track length, tracks shorter than 1 s, an ID switch proxy (a track ends and another starts within 10 frames and half a body height, not across a cut), tracked people per frame against the detector's raw people per frame, and FPS. I also log `dup_rate`, the share of boxes at least 90 percent inside another box.

Score = 100 x coverage x (1 - short tracks / ids) x (1 - id switches / ids), where coverage = min(1, tracked per frame / raw detections per frame). I always keep the raw numbers. The score cannot see false positives or look alike swaps, which is why `dup_rate` and my own look at the videos matter.

## Results
Best configuration per tracker, mean over the two search clips (40 configurations in `outputs/experiments.csv`). FPS includes detection.

| tracker | my best settings | score | ids | short | switches | fps |
|---|---|---|---|---|---|---|
| HybridSORT (BoxMOT) | ReID off, `use_byte=true`, conf 0.15 | 88.6 | 71 | 7 | 0 | 49 |
| OC-SORT (BoxMOT) | `use_byte=true`, `max_age=90` | 70.5 | 73 | 12 | 1 | 56 |
| BoT-SORT (BoxMOT) | ReID off, high thresh 0.4, buffer 90 | 67.7 | 77 | 13 | 2 | 55 |
| ByteTrack (BoxMOT) | buffer 90 | 67.3 | 70 | 12 | 0 | 57 |
| ByteTrack (Ultralytics) | high 0.5, new track 0.6 | 59.5 | 91 | 24 | 4 | 58 |
| Deep OC-SORT | defaults | 46.7 | 95 | 31 | 8 | 24 |
| BoostTrack | defaults | 42.8 | 93 | 34 | 5 | 25 |
| BoT-SORT (Ultralytics) | defaults | 42.7 | 164 | 80 | 19 | 47 |
| OccluBoost | defaults | 41.6 | 106 | 31 | 24 | 25 |
| StrongSORT | defaults | 34.3 | 107 | 46 | 18 | 24 |
| SFSORT | defaults | 28.7 | 149 | 66 | 52 | 58 |

The deep OC-SORT, BoostTrack, OccluBoost, StrongSORT, SFSORT and Ultralytics BoT-SORT rows are defaults only. I did not tune them because they were far behind after round 1, so they may be unfairly low. A lot of the early gap was threshold defaults (for example Ultralytics ByteTrack went from 38.9 to 59.5 just by raising two thresholds).

Full videos with the three finalists (score, unique ids):

| video | HybridSORT | OC-SORT | BoT-SORT |
|---|---|---|---|
| 003 crowded kitchen, 2:38 | 96.1, 14 | 63.1, 43 | 73.2, 53 |
| 002 one person, gloves | 99.0, 9 | 89.6, 11 | 90.8, 12 |
| 004 one person, first person view | 99.7, 1 | 99.9, 1 | 99.9, 1 |
| 001 montage | 21.7, 2446 | 18.2, 1939 | 17.9, 1833 |

001 is not a ranking signal. It has about 2000 short shots, so thousands of short tracks are normal there.

## Recommendation
HybridSORT from BoxMOT with ReID off and `use_byte=true`, on YOLO11s at imgsz 960 with conf 0.15. These are the defaults in `track.py` (`python track.py --video data/003.mp4`). The runner up is BoT-SORT with ReID off, high threshold 0.4 and buffer 90. It was close to OC-SORT, but it was better on the full crowded video.

Why: it keeps the most people per frame with the fewest fragments. It uses low score boxes well, and its default buffer is long (`max_age=230`), so people hidden behind equipment keep their ID. Turning ReID on made it worse (78.9 against 88.6 with two different OSNet weights) and about 6 times slower. People in the same black shirt and apron look alike at this resolution.

The top score was actually HybridSORT at imgsz 1280 with conf 0.25 (92.3). I chose 960 with conf 0.15 because it tracks more people per frame (3.7 against 3.4 on average) with the same fragmentation, and missing a person costs me more than a small score gap. That gap is within what I would call noise for this metric.

## Where it still fails
- It outputs more boxes that sit inside other boxes (`dup_rate` 0.18 on 003 against 0.05 to 0.07 for the others). Some are occluded people, some may be duplicates. I did not check this frame by frame.
- I cannot measure ID swaps between look alike people without labels. The switch proxy only catches nearby re-starts. Zero switches does not mean none.
- Cuts inside a multi panel layout (one panel changes, the others keep going) do not trigger my whole frame reset.
- Sliced detection (2x2) looked attractive (more detections) but it put 2 or 3 boxes on one person (`dup_rate` 0.65), so I dropped it.
- Tuning was done on two 60 s clips. The settings may not transfer to other kitchens.

## Things I skipped
- BoxMOT `tune` needs a labelled MOT dataset, I have none.
- EagerMOT needs 3D detections and a camera model, MAF-HDA needs masks. Neither fits my data.
- Deep-EIoU and SAM 2 were optional. I stopped at the 40 run limit and did not try them.
- Ultralytics also ships its own OC-SORT and Deep OC-SORT. `track.py` can run them (`ul-ocsort`, `ul-deepocsort`) but I did not benchmark them.

## Third party components
- Ultralytics 8.4.239 (AGPL-3.0): YOLO11 detection and the built in ByteTrack and BoT-SORT used as a cross check.
- YOLO11 weights from the Ultralytics release assets: `yolo11s.pt` (used), `yolo11n.pt` and `yolo11m.pt` (compared, both deleted again).
- BoxMOT 26.0.0 (AGPL-3.0): ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, StrongSORT, HybridSORT, BoostTrack, OccluBoost, SFSORT.
- ReID weights used by BoxMOT, downloaded by it: `osnet_x0_25_msmt17.pt` and `osnet_x0_5_msmt17.pt`. They were only used in the comparison runs, not in the recommended setup.
- PyTorch 2.11 (CUDA 12.8 build), OpenCV, NumPy, pandas, SciPy, scikit-learn, filterpy, lapcpp, timm, gdown, huggingface_hub. Exact versions are in `requirements.txt`. BoxMOT is installed with `pip install --no-deps boxmot==26.0.0` so pip does not downgrade my opencv and pandas. pip prints a warning about that. Everything ran fine with my versions.

Everything runs locally. Nothing from the videos was uploaded anywhere, and `data/` and `outputs/` are in `.gitignore`. The only downloads were the model weights listed above.

## AI assistance
I used an AI assistant (Claude Code) to write `track.py`, run the experiments and draft these notes. The assistant looked at a few contact sheets to sanity check the numbers. I have not labelled anything, so every number here is a proxy, and I still need to go through the output videos myself.
