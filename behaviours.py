# crops, cues and scoring for the four behaviours (gloves, sleeves, cap, hand washing)
# everything is zero shot or hand made, there are no labels so nothing is trained
import cv2
import numpy as np
import torch

KC = 0.4  # keypoint confidence i trust
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
REGIONS = ["upper"]  # embedded while extracting, extend() adds head and hand crops later
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32  # half only works on the gpu


# ---- crops

def _slice(frame, x1, y1, x2, y2):
    # crop that may reach outside the frame, the outside gets the border pixels repeated
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
    pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
    crop = frame[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    if crop.size == 0:
        return np.full((y2 - y1, x2 - x1, 3), 114, np.uint8)
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return crop


def _fit(img, out=224):
    # lanczos for small crops, the footage is low res
    interp = cv2.INTER_AREA if max(img.shape[:2]) > out else cv2.INTER_LANCZOS4
    return cv2.resize(img, (out, out), interpolation=interp)


def square_crop(frame, cx, cy, side, out=224):
    side = max(float(side), 12.0)
    return _fit(_slice(frame, cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), out)


def letterbox_crop(frame, x1, y1, x2, y2, out=224):
    crop = _slice(frame, x1, y1, x2, y2)
    h, w = crop.shape[:2]
    scale = out / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
    crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=interp)
    canvas = np.full((out, out, 3), 114, np.uint8)
    y0, x0 = (out - crop.shape[0]) // 2, (out - crop.shape[1]) // 2
    canvas[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return canvas


def _inside(p, w, h, margin=2):
    return margin <= p[0] < w - margin and margin <= p[1] < h - margin


def head_geometry(box, kp, w, h):
    # returns centre x, centre y, crop side and a face confidence
    # confidence 0 means i can't judge the head (no face points, cut off by the frame, or way too close)
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1.0)
    ok = lambda j: kp[j, 2] > KC and _inside(kp[j, :2], w, h)
    sw = np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]) if ok(L_SH) and ok(R_SH) else 0.0
    # side comes from the shoulders, but sideways people have narrow shoulders and the cap got cut off,
    # so the box height sets a minimum
    side = float(np.clip(max(1.15 * sw, 0.20 * bh), 0.14 * bh, 0.45 * bh))
    too_close = side > 0.5 * min(w, h)  # close up, most of the box is outside the frame
    side = min(side, 0.5 * min(w, h))
    face = [j for j in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[j, 2] > KC]
    if not face:
        return (x1 + x2) / 2, y1 + 0.45 * side, side, 0.0
    c = kp[face, :2].mean(0)
    hx, hy = float(c[0]), float(c[1]) - 0.30 * side  # face points sit low in the head, the cap is above them
    conf = float(max(kp[j, 2] for j in face)) if any(_inside(kp[j, :2], w, h) for j in face) else 0.0
    if too_close or hy - side / 2 < -0.1 * side:
        conf = 0.0
    return hx, hy, side, conf


def head_crop(frame, box, kp):
    h, w = frame.shape[:2]
    hx, hy, side, _ = head_geometry(box, kp, w, h)
    # keep the crop inside the frame instead of repeating border pixels
    return square_crop(frame, float(np.clip(hx, side / 2, max(w - side / 2, side / 2))), max(hy, side / 2), side)


def person_regions(frame, box, kp):
    # crops and visibility scores for one person, kp is (17, 3) with x, y, confidence
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    ok = lambda j: kp[j, 2] > KC and _inside(kp[j, :2], w, h)
    crops = {"head": head_crop(frame, box, kp)}
    vis = {"head": head_geometry(box, kp, w, h)[3]}
    wrists = []
    for name, sh, el, wr in (("l", L_SH, L_EL, L_WR), ("r", R_SH, R_EL, R_WR)):
        if kp[wr, 2] > KC:
            wrists.append(kp[wr, :2])
        vis["hand_" + name] = float(kp[wr, 2]) if ok(wr) else 0.0
        vis["arm_" + name] = float(min(kp[sh, 2], kp[el, 2])) if ok(sh) and ok(el) else 0.0
    # both hands in one crop with a bit of context (tap, water, bowl), only used for the review sheet
    if wrists:
        pts = np.array(wrists)
        c = pts.mean(0)
        spread = float(np.ptp(pts[:, 0])) if len(pts) == 2 else 0.0
        crops["hands"] = square_crop(frame, c[0], c[1], max(1.6 * spread, 0.34 * bh))
    else:
        crops["hands"] = np.full((224, 224, 3), 114, np.uint8)

    # upper body with both arms
    xs = [x1, x2]
    ys = [y1 + 0.12 * bh, y1 + 0.70 * bh]
    for j in (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR):
        if ok(j):
            xs.append(kp[j, 0])
            ys.append(kp[j, 1] + (0.05 * bh if j in (L_WR, R_WR) else 0))
    top = min(kp[j, 1] for j in (L_SH, R_SH) if ok(j)) - 0.10 * bh if ok(L_SH) or ok(R_SH) else y1 + 0.12 * bh
    crops["upper"] = letterbox_crop(frame, max(min(xs), x1 - 0.1 * bw), top, min(max(xs), x2 + 0.1 * bw), max(ys))
    vis["torso"] = float(np.mean([kp[j, 2] for j in (L_SH, R_SH)])) if ok(L_SH) and ok(R_SH) else 0.0
    return crops, vis


def hand_square(kp, box, el, wr):
    # centre x, centre y and side of the square around one hand
    body = max(box[3] - box[1], 1.0)
    vec = kp[wr, :2] - kp[el, :2] if kp[el, 2] > KC else np.zeros(2)
    length = float(np.linalg.norm(vec)) or 0.2 * body
    c = kp[wr, :2] + 0.35 * vec
    return c[0], c[1], float(np.clip(0.8 * length, 0.05 * body, 0.45 * body))


def hand_crops(frame, kp, box):
    # one crop per hand (left, right), grey square when the wrist is missing
    # 0.8 x forearm length: 0.5 was too small for thin clear gloves on the 1080p video, wider crops
    # started to pick up the box of gloves the cook was holding
    crops = []
    for el, wr in ((L_EL, L_WR), (R_EL, R_WR)):
        if kp[wr, 2] <= KC:
            crops.append(np.full((224, 224, 3), 114, np.uint8))
        else:
            crops.append(square_crop(frame, *hand_square(kp, box, el, wr)))
    return crops


def _patch_pixels(ycc, p, r):
    h, w = ycc.shape[:2]
    x, y = int(round(p[0])), int(round(p[1]))
    r = max(int(round(r)), 1)
    return ycc[max(y - r, 0):min(y + r + 1, h), max(x - r, 0):min(x + r + 1, w)].reshape(-1, 3)


def forearm_skin(ycc, kp):
    # share of skin coloured pixels on each forearm (elbow to wrist, hand left out), NaN if elbow or wrist is missing
    # this decides the sleeve length. a rolled up chef jacket and a t-shirt both leave the forearm bare
    # y > 60 on purpose: a black sleeve in warm light looks like skin otherwise
    out = np.full(2, np.nan, np.float32)
    for i, (el, wr) in enumerate(((L_EL, L_WR), (R_EL, R_WR))):
        if kp[el, 2] <= KC or kp[wr, 2] <= KC:
            continue
        p0, p1 = kp[el, :2], kp[wr, :2]
        r = max(1.5, 0.10 * float(np.linalg.norm(p1 - p0)))
        px = np.concatenate([_patch_pixels(ycc, p0 + (p1 - p0) * t, r) for t in np.linspace(0.15, 0.8, 8)])
        if len(px):
            y, cr, cb = (px[:, j].astype(float) for j in range(3))
            out[i] = float(((cr > 133) & (cr < 175) & (cb > 77) & (cb < 128) & (y > 60) & (y < 245)).mean())
    return out


# ---- models

_LOADED = {}


def get_embedder(tag):
    # tag looks like openclip:ViT-B-16:laion2b_s34b_b88k or siglip:google/siglip-base-patch16-224
    if tag not in _LOADED:
        if tag.startswith("openclip"):
            _, name, pretrained = tag.split(":", 2)
            _LOADED[tag] = Embedder("openclip", name, pretrained)
        else:
            _, name = tag.split(":", 1)
            _LOADED[tag] = Embedder("siglip", name)
    return _LOADED[tag]


class Embedder:
    # frozen image and text encoder, kind is openclip or siglip
    def __init__(self, kind, name, pretrained=None):
        self.kind, self.name = kind, name
        if kind == "openclip":
            import open_clip
            self.model, _, pre = open_clip.create_model_and_transforms(name, pretrained=pretrained)
            self.tokenizer = open_clip.get_tokenizer(name)
            norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
            mean, std = norm.mean, norm.std
        else:
            from transformers import AutoModel, AutoTokenizer
            self.model = AutoModel.from_pretrained(name)
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        self.model = self.model.to(DEVICE).to(DTYPE).eval()
        self.mean = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
        self.tag = f"{kind}:{name}" + (f":{pretrained}" if pretrained else "")

    @staticmethod
    def _tensor(out):
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def images(self, crops_bgr, batch=256):
        # normalised embeddings for a list of 224x224 bgr crops
        feats = []
        for i in range(0, len(crops_bgr), batch):
            x = torch.from_numpy(np.stack(crops_bgr[i:i + batch])[..., ::-1].copy()).to(DEVICE)
            x = ((x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std).to(DTYPE)
            f = self.model.encode_image(x) if self.kind == "openclip" else self._tensor(self.model.get_image_features(pixel_values=x))
            feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
        return torch.cat(feats).numpy().astype(np.float16) if feats else np.zeros((0, 1), np.float16)

    @torch.no_grad()
    def texts(self, prompts):
        if self.kind == "openclip":
            f = self.model.encode_text(self.tokenizer(prompts).to(DEVICE))
        else:
            tok = self.tokenizer(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(DEVICE)
            f = self._tensor(self.model.get_text_features(**tok))
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    def scale(self):
        return float(self.model.logit_scale.exp().item())


def class_probs(img_emb, text_embs, scale):
    # softmax over the classes, text_embs has one (n_prompts, d) array per class
    protos = np.stack([t.mean(0) / np.linalg.norm(t.mean(0)) for t in text_embs])
    logits = scale * img_emb.astype(np.float32) @ protos.T
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


class ActionModel:
    # VideoMAE finetuned on kinetics 400, one of the classes is "washing hands"
    NAME = "MCG-NJU/videomae-base-finetuned-kinetics"

    def __init__(self):
        from transformers import VideoMAEForVideoClassification
        self.model = VideoMAEForVideoClassification.from_pretrained(self.NAME).to(DEVICE).to(DTYPE).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 1, 3, 1, 1)

    @torch.no_grad()
    def logits(self, clips_bgr):
        # clips_bgr: list of (16, 224, 224, 3) arrays, returns (n, 400) logits
        x = torch.from_numpy(np.stack(clips_bgr)[..., ::-1].copy()).to(DEVICE)
        x = ((x.permute(0, 1, 4, 2, 3).float() / 255 - self.mean) / self.std).to(DTYPE)
        return self.model(pixel_values=x).logits.float().cpu().numpy().astype(np.float16)


# ---- zero shot scoring

# the first state is the one i get the probability for
STATES = {"T1": ("gloves", "bare_hands"), "T2": ("half_sleeve", "full_sleeve"),
          "T3": ("cap", "bare_head"), "T4": ("washing", "not_washing")}

PROMPTS = {
    "T1": {
        "A": (["a photo of a hand wearing a glove", "a gloved hand"],
              ["a photo of a bare hand", "a hand without a glove"]),
        "B": (["a hand wearing a black nitrile glove", "a hand wearing a disposable plastic glove",
               "a hand wearing a white latex glove", "a hand in a rubber kitchen glove", "a hand in a protective glove"],
              ["a bare human hand with visible skin", "a hand with bare fingers and skin", "a hand with no glove",
               "a hand holding food with bare skin"]),
        "C": (["a hand wearing a clear transparent plastic glove", "a hand in a thin translucent disposable glove with wrinkles",
               "a hand wearing a black nitrile glove", "a gloved hand"],
              ["a bare human hand with visible skin", "a bare hand with natural skin texture and fingernails",
               "a hand with no glove"]),
    },
    "T2": {
        "A": (["a photo of a person wearing a short sleeve shirt", "a person with bare arms"],
              ["a photo of a person wearing a long sleeve shirt", "a person with arms covered by sleeves"]),
        "B": (["a person wearing a short sleeved t-shirt with bare forearms", "a person wearing a sleeveless top",
               "a cook wearing a short sleeve shirt and an apron with bare arms"],
              ["a person wearing a long sleeved shirt with sleeves down to the wrists", "a chef in a long sleeve white jacket",
               "a person wearing a long sleeve black shirt covering the arms"]),
    },
    "T3": {
        "A": (["a photo of a person wearing a cap", "a person wearing a hat"],
              ["a photo of a person with bare hair and no hat", "a person without a hat"]),
        "B": (["a person wearing a baseball cap", "a person wearing a black cap on the head",
               "a chef wearing a hat or hairnet", "a person wearing a hood or beanie"],
              ["the head of a person with uncovered hair", "a person with a bare head",
               "a person with short hair and no hat", "a person with long hair tied back and no hat"]),
    },
}


class TextCache:
    def __init__(self, tags):
        self.embedders = {t: get_embedder(t) for t in tags}
        self.cache = {}

    def probs(self, tag, img_emb, prompts):
        key = (tag, tuple(map(tuple, prompts)))
        if key not in self.cache:
            e = self.embedders[tag]
            self.cache[key] = [e.texts(p) for p in prompts]
        return class_probs(img_emb, self.cache[key], self.embedders[tag].scale())


def zero_shot(F, tc, beh, prompt_set, k, region):
    # P(first state) for every record, from embedder k and one crop region
    tag = str(F["models"][k])
    return tc.probs(tag, F[f"emb{k}_{region}"].astype(np.float32), PROMPTS[beh][prompt_set])[:, 0]


def head_visibility(F):
    w, h = int(F["w"]), int(F["h"])
    conf = np.array([head_geometry(b, k, w, h)[3] for b, k in zip(F["rec_box"], F["rec_kp"])])
    return np.where(conf > 0.3, conf, 0.0)


def washing_prob(F):
    # VideoMAE probability of the washing hands class. it only runs every few samples, so the gaps
    # are filled from the nearest window of the same person
    act = F["rec_act"].astype(np.float32)
    have = np.isfinite(act[:, 0])
    prob = np.full(len(act), np.nan, np.float32)
    if have.any():
        z = act[have] - act[have].max(1, keepdims=True)
        e = np.exp(z)
        prob[have] = (e / e.sum(1, keepdims=True))[:, F["wash_ids"]].sum(1)
    gid, frame = F["rec_gid"], F["rec_frame"]
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        ok = idx[have[idx]]
        if len(ok):
            prob[idx] = np.interp(frame[idx], frame[ok], prob[ok])
    return prob


# ---- smoothing and picking a person

def smooth_posterior(p0, weight, eps):
    # two state forward backward. p0 = P(state 0) per step, weight 0..1 = how much i trust the step,
    # eps = chance of switching between two samples (small eps gives long segments)
    p = np.clip(np.nan_to_num(p0, nan=0.5), 0.02, 0.98)
    ll = np.stack([np.log(p), np.log(1 - p)], 1) * np.nan_to_num(weight)[:, None]
    n = len(p)
    T = np.array([[1 - eps, eps], [eps, 1 - eps]])
    fwd, bwd = np.zeros((n, 2)), np.ones((n, 2))
    a = np.array([0.5, 0.5])
    for t in range(n):
        a = (a @ T if t else a) * np.exp(ll[t] - ll[t].max())
        a /= a.sum()
        fwd[t] = a
    for t in range(n - 2, -1, -1):
        b = T @ (bwd[t + 1] * np.exp(ll[t + 1] - ll[t + 1].max()))
        bwd[t] = b / b.sum()
    post = fwd * bwd
    return post[:, 0] / post.sum(1)


MIN_SAMPLES = 5  # visible samples a person needs before the score counts (about 0.7 s)


def person_posteriors(F, p0, vis, temp, eps, vis_thr):
    post = np.full(len(p0), np.nan, np.float32)
    gid, frame = F["rec_gid"], F["rec_frame"]
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        idx = idx[np.argsort(frame[idx])]
        w = np.where(vis[idx] >= vis_thr, temp * np.clip(vis[idx], 0, 1), 0.0)
        # without enough visible samples the person stays undecided, two odd crops
        # must not set a state that then gets held for half a minute
        if (w > 0).sum() >= MIN_SAMPLES:
            post[idx] = smooth_posterior(p0[idx], w, eps)
    return post


def _box_area(F):
    b = F["rec_box"]
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / float(F["w"] * F["h"])


def aggregate(F, post, vis, rule, vis_thr=0.15):
    # one value per sampled frame, returns frames, P(state 0), confidence weight, "somebody visible" flag
    frames = np.unique(F["rec_frame"])
    area = _box_area(F)
    # rank people by how much of the video they are clearly visible (area x visibility)
    total = {g: float((area * np.clip(vis, 0, 1))[F["rec_gid"] == g].sum()) for g in np.unique(F["rec_gid"])}
    rank = {g: i for i, g in enumerate(sorted(total, key=total.get, reverse=True))}
    out_p = np.full(len(frames), np.nan)
    out_w = np.zeros(len(frames))
    seen = np.zeros(len(frames), bool)
    by_frame = {}
    for r, f in enumerate(F["rec_frame"]):
        by_frame.setdefault(int(f), []).append(r)
    for k, f in enumerate(frames):
        rs = [r for r in by_frame[int(f)] if np.isfinite(post[r])]
        if not rs:
            continue
        seen[k] = max(vis[r] for r in rs) >= vis_thr
        if not seen[k]:
            continue  # nobody shows this body part here, stay undecided and hold the last state
        rs = [r for r in rs if vis[r] >= vis_thr]
        if rule == "primary":  # the one person who is biggest over the whole video
            r = min(rs, key=lambda r: rank[int(F["rec_gid"][r])])
            out_p[k], out_w[k] = post[r], vis[r]
        elif rule == "prominent":  # whoever is biggest and most visible right now, even if the track id changes
            r = max(rs, key=lambda r: area[r] * vis[r])
            out_p[k], out_w[k] = post[r], vis[r]
        else:  # vote, weighted in the logit space
            wt = np.array([max(vis[r], 1e-3) * (area[r] ** 0.5) for r in rs])
            lg = np.array([np.log(np.clip(post[r], 0.02, 0.98) / (1 - np.clip(post[r], 0.02, 0.98))) for r in rs])
            out_p[k] = 1 / (1 + np.exp(-(wt * lg).sum() / wt.sum()))
            out_w[k] = float(wt.max())
    return frames, out_p, out_w, seen


def fill_gaps(p):
    # nobody there: hold the last state, and use the first known one before the first person shows up
    p = p.copy()
    known = np.where(np.isfinite(p))[0]
    if len(known) == 0:
        return np.full(len(p), 0.5)
    p[:known[0]] = p[known[0]]
    for i in range(known[0] + 1, len(p)):
        if not np.isfinite(p[i]):
            p[i] = p[i - 1]
    return p


def merge_short(state, min_len):
    # runs shorter than min_len samples get absorbed by the longer neighbour, repeat until none is left
    state = state.copy()
    while True:
        edges = np.flatnonzero(np.diff(state)) + 1
        starts = np.r_[0, edges]
        ends = np.r_[edges, len(state)]
        lens = ends - starts
        if len(starts) == 1 or lens.min() >= min_len:
            return state
        i = int(np.argmin(lens))
        left = lens[i - 1] if i > 0 else -1
        right = lens[i + 1] if i + 1 < len(lens) else -1
        state[starts[i]:ends[i]] = state[starts[i - 1]] if left >= right else state[starts[i + 1]]


def to_intervals(beh, frames, p0, hidden, F, min_seg_s=2.0):
    # contiguous intervals from 0 to the end of the video, p0 = P(state 0) per sampled frame
    fps, step = float(F["fps"]), int(F["step"])
    s0, s1 = STATES[beh]
    if not np.isfinite(p0).any():
        hidden = np.ones(len(p0), bool)  # never judged anywhere in the video, so I claim neither state
    state = np.where(fill_gaps(p0) > 0.5, 0, 1)  # a tie means no evidence and goes to the second state
    state = merge_short(state, max(1, int(round(min_seg_s * fps / step))))
    label = np.array([s0, s1, "not_visible"], dtype=object)[np.where(hidden, 2, state)]
    times = (frames - int(F["start"])) / fps
    times[0] = 0.0
    end = int(F["n_frames"]) / fps
    out, i = [], 0
    while i < len(label):
        j = i
        while j + 1 < len(label) and label[j + 1] == label[i]:
            j += 1
        t1 = times[j + 1] if j + 1 < len(times) else end
        p = np.nan_to_num(p0[i:j + 1], nan=0.5)
        c = np.where(state[i:j + 1] == 0, p, 1 - p)
        out.append([label[i], round(float(times[i]), 3), round(float(t1), 3), round(float(np.clip(np.mean(c), 0, 1)), 3)])
        i = j + 1
    return out


def hidden_stretches(seen, F, min_s=8.0):
    # not_visible only where nobody is there for min_s seconds or more, otherwise i commit to a state
    need = int(round(min_s * float(F["fps"]) / int(F["step"])))
    hidden = np.zeros(len(seen), bool)
    i = 0
    while i < len(seen):
        if seen[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(seen) and not seen[j + 1]:
            j += 1
        if j - i + 1 >= need:
            hidden[i:j + 1] = True
        i = j + 1
    return hidden


# ---- final settings and per person scores

# picked after the experiments in outputs/experiments_behaviours.csv
CONFIG = {
    "T1": dict(sets="C", bias=2.2, vis_thr=0.4, temp=0.6, eps=0.03, min_seg=8.0),
    "T2": dict(sets="AB", skin_gain=8.0, clip_weight=0.3, vis_thr=0.5, temp=0.6, eps=0.03, min_seg=4.0),
    "T3": dict(sets="AB", vis_thr=0.5, temp=0.6, eps=0.03, min_seg=3.0),
    "T4": dict(thr=0.25, gain=1.5, close_bonus=0.5, vis_thr=0.3, temp=0.6, eps=0.03, min_seg=1.5),
}


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ensemble(F, tc, beh, sets, region):
    # average the logits of both models and all prompt sets so no single wording decides
    zs = [_logit(zero_shot(F, tc, beh, s, k, region)) for k in range(len(F["models"])) for s in sets]
    return _sigmoid(np.mean(zs, 0))


def person_scores(F, tc, beh):
    # per record P(state 0) and visibility, before smoothing
    cfg = CONFIG[beh]
    v = F["rec_vis"]
    if beh == "T1":
        zl = np.where(v[:, 1] >= cfg["vis_thr"], _logit(ensemble(F, tc, "T1", cfg["sets"], "hand_tl")), np.nan)
        zr = np.where(v[:, 2] >= cfg["vis_thr"], _logit(ensemble(F, tc, "T1", cfg["sets"], "hand_tr")), np.nan)
        # gloves if at least one visible hand looks gloved. thin clear gloves look a lot like skin,
        # so the bar is high (bias) and the smoothing keeps the long runs together
        with np.errstate(all="ignore"):
            z = np.fmax(zl, zr) - cfg["bias"]
        return _sigmoid(z), np.maximum(v[:, 1], v[:, 2])
    if beh == "T2":
        zc = _logit(ensemble(F, tc, "T2", cfg["sets"], "upper"))
        # bare forearm skin decides when there is an elbow and a wrist, the garment model only fills in
        with np.errstate(all="ignore"):
            fm = np.fmax(F["rec_fskin"][:, 0], F["rec_fskin"][:, 1])
        zs = np.clip(cfg["skin_gain"] * (fm - 0.5), -4, 4)
        vis = np.minimum(v[:, 5], np.maximum(v[:, 3], v[:, 4]))
        return _sigmoid(np.where(np.isfinite(fm), zs + cfg["clip_weight"] * zc, zc)), vis
    if beh == "T3":
        return ensemble(F, tc, "T3", cfg["sets"], "head"), head_visibility(F)
    if beh == "T4":
        # washing only when the action model clearly sees it and the hands are close together
        wp = np.clip(washing_prob(F), 1e-4, 1)
        z = cfg["gain"] * (np.log(wp) - np.log(cfg["thr"]))
        kp = F["rec_kp"]
        sw = np.linalg.norm(kp[:, L_SH, :2] - kp[:, R_SH, :2], axis=1)
        gap = np.linalg.norm(kp[:, L_WR, :2] - kp[:, R_WR, :2], axis=1)
        close = (kp[:, L_WR, 2] > KC) & (kp[:, R_WR, 2] > KC) & (gap < 0.8 * np.maximum(sw, 1.0))
        z = z + np.where(close, cfg["close_bonus"], -cfg["close_bonus"])
        return _sigmoid(z), np.maximum(v[:, 1], v[:, 2])
    raise ValueError(beh)
