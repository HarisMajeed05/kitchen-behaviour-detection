# Tracker comparison notes

I need stable person IDs so I can smooth the per person predictions (gloves, sleeves, cap, washing) over time. There are no labels, so I compared trackers with proxy metrics and by looking at the videos.

`track.py` runs all of this: YOLO11 person detection, a tracker, then a video with boxes and IDs, a per frame CSV, the metrics and a contact sheet. Every run is one row in `outputs/experiments.csv`.

Setup:

- Detections are cached per clip, so every tracker sees the same boxes.
- The tracker resets at scene cuts, otherwise IDs jump between unrelated shots.
- Video 001 changes layout between 1 and 4 panels with hard cuts (576 in 11 minutes), so I track the whole frame.
- Search clips: 60 s of 003 from 30 s (crowded kitchen, same black shirts) and 60 s of 001 from 60 s. The winners then ran on the full videos.

## Metrics

Unique IDs, track lengths, tracks shorter than 1 s, an ID switch proxy (a track ends and another starts nearby within 10 frames, not across a cut), tracked people per frame against raw detections, FPS, and `dup_rate` (share of boxes at least 90% inside another box).

score = 100 x coverage x (1 - short tracks / ids) x (1 - id switches / ids). It can't see false positives or look alike swaps, so I also watched the videos.

## Results

Best setting per tracker, mean over the two search clips (40 runs total):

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

The last six rows are defaults only. I didn't tune them since they were far behind early on, so they may be unfairly low. Ultralytics ByteTrack went from 38.9 to 59.5 just by raising two thresholds.

Full videos with the three finalists (score, unique ids):

| video | HybridSORT | OC-SORT | BoT-SORT |
|---|---|---|---|
| 003 crowded kitchen | 96.1, 14 | 63.1, 43 | 73.2, 53 |
| 002 one person, gloves | 99.0, 9 | 89.6, 11 | 90.8, 12 |
| 004 one person, first person view | 99.7, 1 | 99.9, 1 | 99.9, 1 |
| 001 montage | 21.7, 2446 | 18.2, 1939 | 17.9, 1833 |

001 says nothing about the ranking. It has about 2000 short shots, so thousands of short tracks are normal.

## Recommendation

HybridSORT from BoxMOT, ReID off, `use_byte=true`, on YOLO11s at imgsz 960 and conf 0.15. These are the defaults in `track.py`. Runner up is BoT-SORT with ReID off.

It keeps the most people per frame with the fewest fragments, and its long default buffer means people hidden behind equipment keep their ID. Turning ReID on made it worse (78.9 against 88.6) and about 6 times slower, because people in the same black shirt and apron look alike at this resolution.

The top score was imgsz 1280 with conf 0.25 (92.3). I took 960 with conf 0.15 because it tracks more people per frame (3.7 against 3.4) and missing a person costs me more than a small score gap, which is within noise for this metric.

## Where it still fails

- 003 has more boxes inside other boxes (`dup_rate` 0.18 against 0.05 to 0.07 elsewhere). Some are occluded people, some may be duplicates. I didn't check frame by frame.
- Without labels I can't measure swaps between look alike people, so zero switches doesn't mean none.
- A cut inside a multi panel layout doesn't trigger the reset.
- Sliced detection (2x2) put 2 or 3 boxes on one person (`dup_rate` 0.65), so I dropped it.
- I tuned on two 60 s clips, so it may not carry over to other kitchens.

## Skipped

- BoxMOT `tune` needs a labelled dataset I don't have.
- EagerMOT and MAF-HDA need 3D detections or masks, which don't fit.
- Deep-EIoU, SAM 2 and the Ultralytics OC-SORT variants were not benchmarked.

## Third party

- Ultralytics 8.4.239 (AGPL-3.0): YOLO11 weights (`yolo11s.pt` used, `yolo11n.pt` and `yolo11m.pt` compared then deleted) and its built in trackers as a cross check.
- BoxMOT 26.0.0 (AGPL-3.0) for the other trackers, installed with `--no-deps` so it doesn't downgrade OpenCV and pandas. OSNet ReID weights were downloaded only for comparison runs.
- PyTorch, OpenCV, NumPy, pandas, SciPy, scikit-learn, filterpy, lapcpp, timm. Versions are in `requirements.txt`.

Everything runs locally and nothing from the videos was uploaded.

## AI disclosure

I wrote the spec (which trackers to compare, the rules and the steps), chose the metrics and the final setting, and made the calls on thresholds. Claude wrote `track.py` and drafted these notes. 