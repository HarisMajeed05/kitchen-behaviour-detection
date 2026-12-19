# Kitchen behaviour detection

Takes a kitchen video and says, over time, four things about the person in view:

- T1: `gloves` or `bare_hands`
- T2: `half_sleeve` or `full_sleeve`
- T3: `cap` or `bare_head`
- T4: `washing` or `not_washing`

Any of them can be `not_visible`: when nobody is detected for 8 seconds or more, or when that body part is never seen in the whole video. The output is one CSV per video with intervals covering the whole video.

There are no labels, so I can't give accuracy numbers. I tuned thresholds and crop sizes on frames from 002, 003 and 004, so a new video will probably look worse.

## Setup

Windows 11, Python 3.11, one RTX 5070. The CPU fallback is untested.

```
conda create -n orzeh-cv python=3.11
conda activate orzeh-cv
pip install -r requirements.txt
pip install --no-deps boxmot==26.0.0
```

BoxMOT goes in a second step because it pins older OpenCV and pandas versions. pip warns about it, but everything ran fine with the versions in `requirements.txt`. Without an NVIDIA GPU, use plain `torch==2.11.0` and `torchvision==0.26.0` and drop the `--extra-index-url` line. I only verified a clean install with `pip install --dry-run`.

Weights download on the first run, then everything works offline. No frame or crop leaves the machine.

## Run

```
python run.py --video data/002.mp4 --output outputs
```

Writes `outputs/results/002.csv` (`video_id, behaviour, state, start_sec, end_sec, confidence`), `outputs/results/all_videos.csv` and a review image in `outputs/review/`.

Useful options: `--overlay` (demo video with the four answers in a panel, labels on the head, hands and arms of the biggest person, thin boxes for the others and a timeline; the labels are the CSV states and the part markers are estimated from pose points), `--aggregate prominent|primary|vote` (how several people become one answer, default `prominent`), `--validate` (checks a result CSV against the video), `--refresh` (ignore the cache). `run.py --help` has the rest.

Every CSV is validated before it is written: starts at 0, no gaps or overlaps, ends at the video length, allowed states only, confidence in 0..1. All four of my result files pass.

## How it works

1. YOLO11s finds people and BoxMOT HybridSORT tracks them (picked after comparing nine trackers, see `NOTES.md`).
2. YOLO11s-pose gives keypoints, and from them I cut head, upper body and hand crops and measure how much of each forearm is skin coloured.
3. OpenCLIP and SigLIP score the crops against short text descriptions of each state. Nothing is trained.
4. A forward backward filter smooths the scores per person, and short segments are merged into their neighbour.
5. With several people, `prominent` follows whoever is biggest at that moment.
6. When nobody shows the body part, I hold the last state.

Per behaviour:

- **T1:** `gloves` if at least one visible hand looks gloved, with a high bar since clear gloves look like skin. I widened the hand crop from 0.5 to 0.8 of the forearm length after the 004 overlay showed it missing clear gloves.
- **T2:** decided by whether the forearm is bare, not by the garment. Rolled up sleeves count as `half_sleeve`. If the annotator labels the garment, 004 should be `full_sleeve` and I'm wrong there.
- **T3:** head crop from face keypoints. When no head is visible the answer is `bare_head`, so for 004 (head always out of frame) that is a default, not a measurement.
- **T4:** VideoMAE (Kinetics-400, has a "washing hands" class) plus a wrists-together cue, with a high threshold. CLIP prompts fired on any busy hands, so I dropped them. On a separate 15 s sink clip it said `washing` from 3 s to the end, but none of the four videos has a real washing scene.

## Results

Share of each video per state:

| | 001 | 002 | 003 | 004 |
|---|---|---|---|---|
| T1 gloves | 20% | 75% | 0% | 100% |
| T2 half sleeve | 85% | 100% | 100% | 100% |
| T3 cap | 20% | 0% | 84% | 0% |
| T4 washing | 1% | 0% | 0% | 0% |

I checked 002, 003 and 004 by eye and they match what I see, except 003 at 34 to 38 s and 57 to 79 s where `bare_head` is probably wrong or about a different cook. 001 is a montage with about 570 scene cuts, so I can't judge it as a whole.

## Limitations

- T4 is the biggest risk. It is built to avoid false alarms, so a video that is mostly washing would fail.
- T3 on crowded scenes depends on who is followed. On 003 the cap share is 12% with `vote`, 56% with `primary` and 84% with `prominent`. I chose `prominent` because the main cook is the biggest person most of the time.
- Clear gloves are hard to see in small crops, and in 001 some gloves detections are dark false ones.
- Small, blurry people give poor keypoints, and close ups often have no wrist keypoints, so T1 holds the last state.

## What to look at first

1. `overlay_004.mp4` and `overlay_003.mp4`: do the labels match what you see?
2. 003 at 34 to 38 s and 57 to 79 s: which cook is the answer about?
3. Any video where someone really washes their hands.

## Third party

| component | used for | licence |
|---|---|---|
| Ultralytics 8.4.239 (YOLO11s, YOLO11s-pose) | detection, pose | AGPL-3.0 |
| BoxMOT 26.0.0 | HybridSORT tracking | AGPL-3.0 |
| OpenCLIP ViT-B-16 `laion2b_s34b_b88k` | zero shot scoring | MIT |
| SigLIP `google/siglip-base-patch16-224` | zero shot scoring | Apache-2.0 |
| VideoMAE `MCG-NJU/videomae-base-finetuned-kinetics` | washing action | I believe CC BY NC 4.0, please check |

Licences as far as I know them, please check before any commercial use.

## AI disclosure

I used Claude for the implementation.

**Mine:** the task spec (everything local, no cloud vision APIs, videos never sent anywhere), the choice of trackers and models to compare, the pipeline design, picking thresholds from frames I looked at, reviewing every overlay and finding the wrong gloves and sleeve labels that led to the second round of fixes, the sleeve and multi-person decisions, the separate hand washing test.

**Claude's:** writing the code and running the tracker and threshold experiments I asked for, and this README.

## Files

- `run.py`: pipeline, command line, validator, CSV and overlay writers
- `behaviours.py`: crops, cues, models, prompts, smoothing, aggregation
- `track.py`: detector and tracker wrapper
- `NOTES.md`: tracker comparison
- `requirements.txt`, `.gitignore`