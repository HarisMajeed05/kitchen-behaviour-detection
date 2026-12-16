# Kitchen behaviour detection

This project watches a kitchen video and reports, over time, four things about the visible person:

| id | behaviour | states |
|----|-----------|--------|
| T1 | hand covering | `gloves`, `bare_hands` |
| T2 | sleeve length | `half_sleeve`, `full_sleeve` |
| T3 | head covering | `cap`, `bare_head` |
| T4 | hand washing | `washing`, `not_washing` |

Any of them can also be `not_visible`. The output is one CSV per video with contiguous intervals that cover the whole video.

I have no ground truth for these videos and there is no label file, so **I cannot give a coverage number**. I watched the overlays, and frames of videos 002, 003 and 004 were looked at (by me and by the assistant) to pick thresholds and crop sizes, so the settings are tuned on these same videos. Everything below says what I checked and how (see "Results and how I checked").

## Setup

Tested on Windows 11, Python 3.11, one RTX 5070 (12 GB). A GPU is not required, a CPU runs the same code with a warning but is much slower.

```
conda create -n orzeh-cv python=3.11
conda activate orzeh-cv
pip install -r requirements.txt
pip install --no-deps boxmot==26.0.0
```

BoxMOT is installed in a second step because its metadata pins older OpenCV and pandas versions than the rest of the project uses. pip prints a warning about that, it is expected. I ran everything with the versions in `requirements.txt`.

On a machine without an NVIDIA GPU, replace the two `+cu128` torch lines with plain `torch==2.11.0` and `torchvision==0.26.0` and delete the `--extra-index-url` line.

I checked that `pip install --dry-run -r requirements.txt` resolves in a fresh virtual environment. I did **not** do a full fresh install and run, because of the size of the PyTorch download. The environment I ran in was built step by step, so a clean install could still hit something I did not see.

Model weights download by themselves on the first run (YOLO weights into the working folder, the other models into the Hugging Face cache). That needs an internet connection once. After that everything runs offline. No video frame, crop or feature ever leaves the machine.

## Run

One command per video:

```
python run.py --video data/002.mp4 --output outputs
```

This writes:

- `outputs/results/002.csv`: columns `video_id, behaviour, state, start_sec, end_sec, confidence`
- `outputs/results/all_videos.csv`: every per video file in that folder in one table
- `outputs/review/002_review.jpg`: the four timelines plus example crops for every state, for checking by eye
- `outputs/feat_002.npz`: cache of the tracking and features, so a second run takes seconds (it is created by the run and I removed it from the submission, it is about 300 MB for all four videos)

Options:

- `--aggregate prominent|primary|vote|sink` how several people become one result (default `prominent`)
- `--tiles 3x4` split every frame into tiles before detection, for montage videos with tiny people (default: no tiling). It only matters when the cache is built, add `--refresh` if a cache exists.
- `--overlay` also writes `overlay.mp4` (boxes with IDs, current T1 to T4 state as text, timeline strip with a moving cursor)
- `--start S --duration D` restrict the CSV, review sheet and overlay to a segment (the cache always holds the whole video; a segment is written to `outputs/segment_*.csv` so it never mixes with the real results)
- `--validate` only check `outputs/results/<video_id>.csv` against the video, exit code 1 if something is wrong
- `--refresh` ignore the cache

The validator is the function `validate_rows` in `run.py`. It checks that intervals start at 0, are contiguous with no gaps or overlaps, end at the real duration within one frame, use only allowed states, have start before end and confidence in 0 to 1. It runs automatically before every CSV is written, and `--validate` runs it on a file that is already on disk. I ran it on all four result files, all valid.

Bad paths, empty files and videos OpenCV cannot open stop with a one line message. Bad `--tiles`, `--start` or `--duration` values do too.

## Demo

```
python run.py --video data/002.mp4 --output outputs --overlay --start 0 --duration 67
```

`outputs/overlay_002.mp4` is the whole of video 002 (67 s). `overlay_003.mp4` (158 s) and `overlay_004.mp4` (230 s) are the same for the other two clips. `run.py` always writes `overlay.mp4`, I renamed the three by hand. The visible changes in 002:

- 0 to about 16 s: bare hands, then the person puts on black gloves and T1 switches to `gloves` (she is already putting a glove on from about 12 s).
- T2 stays `half_sleeve` and T3 stays `bare_head` the whole time, T4 stays `not_washing`.

Only T1 changes in this video, and I could not find a clean segment where all four change. The segment with changes in all four by my numbers is 620 to 695 s of video 001 (a montage of restaurant scenes). I rendered it and decided not to use it: the washing blip at 657 to 661 s there is not a real hand washing scene and the video ends on a title card. To see it anyway use `--start 620 --duration 75` on `001.mp4`.

Short script for a demo: show the overlay, point at the timeline strip, pause at 16 s and show the T1 label change, then open `outputs/review/002_review.jpg` and show the crops behind each state.

## How it works

1. **Tracking.** YOLO11s detects people (imgsz 960, conf 0.15) and BoxMOT HybridSORT with ReID off tracks them. The choice came from a comparison of nine BoxMOT trackers and the Ultralytics trackers on identical cached detections, see `NOTES.md` and `outputs/experiments.csv`. Scene cuts reset the tracker, because the montage videos cut every few seconds.
2. **Pose and crops.** On every 4th frame (about 7 samples per second) YOLO11s-pose is matched to the tracked boxes. From the keypoints I cut per person crops: head, upper body and a crop on each hand (0.8 of the forearm length wide). I also measure the share of skin coloured pixels on each forearm. I compared MediaPipe pose against YOLO pose on frames of videos 003 and 004. MediaPipe found one of five people in 003 and nothing in the first person view of 004, YOLO pose found all of them, so I use YOLO pose. Each body part gets a visibility score from keypoint confidences and image borders. Evidence from a body part that is not visible is ignored.
3. **Zero shot scoring.** Crops are embedded with OpenCLIP ViT-B/16 and SigLIP base. Each behaviour has two or three prompt sets (state descriptions as text) and I average the logits of both models and all sets of that behaviour, so one wording does not decide.
4. **Temporal smoothing.** Per tracked person, a two state forward backward filter turns the noisy scores into a smooth posterior (a switch between states costs a fixed probability, low visibility samples count less). A minimum segment length (8 s for T1, 4 s for T2, 3 s for T3, 1.5 s for T4) removes blips. A person needs at least 5 visible samples before their score counts at all, otherwise two odd crops can set a state that is then held for half a minute.
5. **Several people.** `prominent` (default) follows whoever is largest and most visible at each moment, even when the track ID changes. That is what a person watching the clip would follow. `primary` follows the one person who is largest over the whole video, `vote` is a weighted vote, `sink` is reserved for choosing the person nearest a sink (not wired to a sink detector, falls back to vote). I compared them on video 003 (the crowded one) and the answers differ a lot, see the limitations.
6. **Output.** Moments where nobody shows the body part keep the last known state. If nobody is detected at all for 8 s or more the state is `not_visible`, otherwise I always commit to one state, because a wrong `not_visible` loses the whole time.

### Per behaviour decisions

**T1 hands.** A crop on each hand, 0.8 of the forearm length wide. My first version used 0.5 and the overlay of 004 showed the problem: the cook wears thin clear plastic gloves the whole time and the small crop called many stretches `bare_hands`. On a quick comparison (my own reading of the frames as truth, 002 to 004) the 0.8 crop separates gloves from bare hands much better than 0.5 (AUC 0.95 against 0.80). Wider crops (1.1) were not better and a very wide one gets fooled by a box of gloves. Prompt set C (it has wording for clear plastic gloves). `gloves` if at least one visible hand looks gloved (max over the two hands, the mean missed the single gloved hand). Clear gloves look a lot like skin, so the bar is set high (logit bias 2.2) and the smoothing plus an 8 s minimum segment keep the long runs together. Things I tried and dropped: a skin colour cue (hurts clear gloves), a hand against forearm colour contrast (bare hands in 003 and clear gloves in 004 overlap), separate black glove and clear glove prompt sets (no gain).

**T2 sleeves.** The sleeve length is decided by whether the forearm is bare, not by the type of garment. I first used a garment model on an upper body crop and it called the white chef jacket in 004 `full_sleeve`, but the cook has the sleeves rolled up and the forearms are bare. Now the main cue is the share of skin coloured pixels along the forearm (elbow towards the wrist, the hand itself left out, very dark pixels do not count because a black sleeve in warm light looks like skin). The garment model has a small weight (0.3) and takes over when no elbow and wrist are found. I checked the cue on samples of 001: low shares were long sleeves, high shares were bare forearms. A CLIP model on a forearm crop did not work (a rolled cuff looks like fabric). A rolled up sleeve counts as `half_sleeve`. If the annotator labels the garment type, 004 would be `full_sleeve` and I would be wrong, I could not decide that from the video.

**T3 head.** Head crop from the face keypoints. Fixes after looking at the overlays: the crop is at least a fifth of the box height and sits above the face points (a sideways cook has narrow shoulders and the old crop cut the cap off), heads cut by the top of the frame or filling the frame do not count as visible, and heads seen from behind are ignored (in 002 a raised glove at the top of the box looked like a cap). A person without enough visible samples stays undecided. When nobody shows a head the answer falls to `bare_head`, so 004 (head always cut off) is a default, not a measurement. An earlier bug: with no visible head the score stayed at 0.5 and a tie fell on `cap`, which made 002 38 percent cap.

**T4 washing.** This is the weakest part. I tried VideoMAE fine tuned on Kinetics-400 (class "washing hands") on a 16 sample rolling person clip, and CLIP and SigLIP prompts on a hand region. The CLIP prompts fire on any busy hands (kneading dough scored 0.99) so I dropped them. VideoMAE gives near zero everywhere in 002 and 003, and in 001 only 16 windows above 0.5, mostly wiping and walking. I use VideoMAE with a high threshold plus a "hands close together" cue, so the output is almost always `not_washing` (about 1 percent washing in 001, none in the others). This favours precision. I have not seen a clear hand washing scene in the four videos, so I do not know the recall. I did not try X-CLIP, TimeSformer or SlowFast, only VideoMAE.

### Linear probe

I did not train a linear probe on pseudo labels. The zero shot ensembles were good enough on the two videos where I could judge them by eye (002 and 004), and a probe trained on my own pseudo labels would mostly learn the same errors.

## Results and how I checked

All numbers are for the final settings in `behaviours.py` (`CONFIG`). Share of video time per state, from `outputs/results/all_videos.csv`:

| | 001 | 002 | 003 | 004 |
|---|---|---|---|---|
| T1 gloves | 20% | 75% | 0% | 100% |
| T2 half sleeve | 85% | 100% | 100% | 100% |
| T3 cap | 20% | 0% | 84% | 0% |
| T4 washing | 1% | 0% | 0% | 0% |

What I checked:

- State balance and segment counts per video and behaviour (above and in the CSVs).
- Flicker rate per minute before and after merging short segments, and agreement between the two models and between prompt sets (in `outputs/experiments_behaviours.csv`, 32 rows, the last 8 are from the second round described below).
- Review sheets in `outputs/review/` and overlay frames. Claude Code looked at these images, and a human look at all of them is still needed.

Second round. After the first overlays I looked at them frame by frame and found real mistakes, mostly in 004 and 003. Fixes: bigger hand crops and a higher gloves bar (004 was gloves 76 percent, now 100), a forearm skin cue for sleeves (004 was `full_sleeve`, now `half_sleeve`), a better head crop and no evidence from cut off heads (003 main cook, 002 and 004 false caps), the `prominent` default, minimum samples per person. The comparisons that picked the crop size and the gloves bias used my own reading of the frames as truth (002 bare 0 to 11 s and black gloves 15 to 64 s, 003 bare hands for the large cook, 004 gloves the whole time). That is not a held out test: the settings were tuned on the same three videos and the numbers will look better than they would on a new video.

Where I could judge by eye (final output):

- 002: bare hands at the start, black gloves from about 16 s (she puts them on from about 12 s). Short sleeve tee, no cap. Output matches.
- 004: first person view, thin clear gloves on all the time, white chef jacket with the sleeves rolled to the elbow so the forearms are bare. Output: gloves 100 percent, `half_sleeve` 100 percent. The head is cut off by the top of the frame, T3 is the `bare_head` default.
- 003: black short sleeve shirts, the main cook wears a black cap all the time, bare hands (a cloth in the hand sometimes). Output: bare hands, half sleeve, cap 84 percent. The `bare_head` stretches are 34 to 38 s (probably wrong, the cook is at the oven with their back turned) and 57 to 79 s (other cooks without a cap, the main cook is out of the picture).
- 001: a montage with many scenes and about 570 scene cuts. I cannot judge it as a whole. I looked at samples of the sleeve cue and the gloves crops, the gloves crops are mostly real gloves with some dark false ones.

## Known limitations and the biggest risks of missing the 50 percent bar

- **T4 hand washing is the biggest risk.** The output is almost always `not_washing`. If a test video is mostly washing, I fail it. If washing is short, not_washing covers most of the time and passes, but I have no evidence for that.
- **T3 head covering in crowded scenes.** In 003 the answer depends on who is followed. `--aggregate` changes the cap share from 12 percent (vote) to 56 percent (primary) to 84 percent (prominent). I picked prominent because the main cook is the biggest person most of the time, but if the annotator follows a background cook it is wrong. In 004 the head is always cut off, so the output is the `bare_head` default. If that cook wears a cap I fail T3 there.
- **T2 rolled up sleeves.** 004 is `half_sleeve` because the forearms are bare. An annotator who labels the garment (a long sleeved jacket) would say `full_sleeve`.
- **T1 clear gloves.** Clear gloves are hard to see in small crops. The bar is high on purpose, so a short stretch of really bare hands can be missed as well.
- **T1 false gloves.** In montage video 001 the gloves share is 20 percent, and some of the crops behind it are dark and probably not gloves.
- **Small and blurry people.** Montage tiles in 001 are tiny, pose keypoints are poor there, and crops are upscaled from a few pixels.
- Pose gives no wrist keypoints for hands in close up shots, so T1 can fall back to holding the previous state for a long time.
- No ground truth, no numbers on accuracy. Thresholds and prompts were chosen on these same four videos, so they are tuned to them.
- `--aggregate sink` is not complete, as said above.

## What to check by eye first

1. `outputs/overlay_004.mp4` and `outputs/overlay_003.mp4`: do the gloves, sleeves and cap labels match what you see?
2. 003 at 34 to 38 s and 57 to 79 s: which cook is the answer about?
3. Any scene where a person really washes their hands (none found in the four videos): does T4 say `washing`?
4. `outputs/review/001_review.jpg` T1 gloves crops (false gloves).

## Third party components and licences

I wrote down the licences as I know them, please check them before using this commercially. I did not have time to read every model card again.

| component | use | licence (as I know it) |
|---|---|---|
| Ultralytics 8.4.239 | YOLO11s person detector `yolo11s.pt`, YOLO11s-pose `yolo11s-pose.pt` | AGPL-3.0 |
| BoxMOT 26.0.0 | HybridSORT tracker (ReID off, so no ReID weights are used) | AGPL-3.0 |
| OpenCLIP 4.3.0 with ViT-B-16 `laion2b_s34b_b88k` | zero shot image and text embeddings | code MIT, weights from LAION-2B, listed as MIT on the model card |
| SigLIP `google/siglip-base-patch16-224` through transformers 5.27.1 | zero shot embeddings | Apache-2.0 |
| VideoMAE `MCG-NJU/videomae-base-finetuned-kinetics` through transformers | Kinetics-400 action model, class "washing hands" | I believe CC BY NC 4.0 (non commercial), please check |
| PyTorch 2.11, torchvision, OpenCV, NumPy, pandas, SciPy, scikit-learn, timm, filterpy | general | BSD or Apache style |

Weights I downloaded: `yolo11s.pt`, `yolo11s-pose.pt`, the OpenCLIP and SigLIP checkpoints and the VideoMAE checkpoint. MediaPipe was installed for the pose comparison only and is not needed to run the project.

## Use of AI assistance

I used Claude Code (Anthropic) for much of this project. After I reviewed the overlays and told it about the mistakes in the gloves and sleeves, it also did the second round of fixes described above. The tracker comparison scripts, the feature extraction, the scoring, the output code and the first version of this README were written by it, working from my task description and my rules (everything local, no cloud vision APIs, no copying of videos, pinned requirements). The assistant also ran the experiments and the command line tests described here, and looked at crop images and contact sheets. There is no label file. Where I wrote "my own reading of the frames" above, the assistant looked at frames and judged them, and I have not yet checked all of those judgements myself. The task says disclosure does not hurt the score and hiding it would lead to disqualification, so I am stating it here.

## Files

- `run.py` the pipeline and command line, validator, CSV, review sheet and overlay writers
- `behaviours.py` head and hand crops, forearm skin cue, embedding models, prompts, smoothing, aggregation, final settings
- `track.py` detector and tracker wrapper (also the tool I used for the tracker comparison, see `NOTES.md`)
- `NOTES.md` the tracker comparison
- `requirements.txt`, `.gitignore` (keeps `data/` and `outputs/` out of git)
