"""Per person features and scoring for the four behaviours (gloves, sleeves, cap, hand washing).

Everything here is zero shot or cue based. I have no labels, so nothing is trained on ground truth.
"""
import cv2
import numpy as np
import torch

KC = 0.4  # keypoint confidence I trust
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
REGIONS = ["upper"]  # the region I embed during extraction, extend() adds the head and the hand crops
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32  # half precision is only safe on the GPU


# ---------------------------------------------------------------- crops

def _slice(frame, x1, y1, x2, y2):
    """Integer crop that may reach outside the frame, the outside is filled by repeating the border."""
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
    """Resize to a square, big crops with area averaging and small ones with Lanczos (the footage is low res)."""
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
    """Where the head is. Returns centre x, centre y, crop side, face confidence and a flag for a head seen from behind.

    The face confidence is 0 when the face points are outside the frame or when the top of the head is cut off by
    the top of the frame, because then there is no hair or cap to judge.
    """
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1.0)
    ok = lambda j: kp[j, 2] > KC and _inside(kp[j, :2], w, h)
    sw = np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]) if ok(L_SH) and ok(R_SH) else 0.0
    # the size comes from the shoulders, but a person who turns sideways has narrow shoulders and the crop then cut
    # the cap off, so the box height sets a lower limit
    side = float(np.clip(max(1.15 * sw, 0.20 * bh), 0.14 * bh, 0.45 * bh))
    too_close = side > 0.5 * min(w, h)  # a head that big is a close up, the box is mostly outside the frame
    side = min(side, 0.5 * min(w, h))
    face = [j for j in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[j, 2] > KC]
    if face:
        c = kp[face, :2].mean(0)
        hx, hy = float(c[0]), float(c[1]) - 0.30 * side  # the face points are low in the head, a cap sits above them
        conf = float(max(kp[j, 2] for j in face)) if any(_inside(kp[j, :2], w, h) for j in face) else 0.0
        if too_close or hy - side / 2 < -0.1 * side:
            conf = 0.0
        return hx, hy, side, conf, False
    # no face points: a head seen from behind counts only when there is room for a whole head between the top of
    # the box and the shoulders, otherwise the top of the box is a shoulder, a raised hand or a cut off head
    room = ok(L_SH) and ok(R_SH) and (kp[[L_SH, R_SH], 1].mean() - y1) > 0.6 * side
    return (x1 + x2) / 2, y1 + 0.45 * side, side, 0.0, bool(room and y1 > 0.03 * h)


def head_crop(frame, box, kp):
    """Square crop around the head. It is kept inside the frame instead of repeating the border pixels."""
    h, w = frame.shape[:2]
    hx, hy, side, _, _ = head_geometry(box, kp, w, h)
    return square_crop(frame, float(np.clip(hx, side / 2, max(w - side / 2, side / 2))), max(hy, side / 2), side)


def person_regions(frame, box, kp):
    """Crops, visibility and geometry for one person. kp is a (17, 3) array of x, y, confidence."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    ok = lambda j: kp[j, 2] > KC and _inside(kp[j, :2], w, h)
    body = max(bh, 1.0)
    crops = {"head": head_crop(frame, box, kp)}
    vis = {"head": head_geometry(box, kp, w, h)[3]}
    hand_pts = {}
    for name, sh, el, wr in (("l", L_SH, L_EL, L_WR), ("r", R_SH, R_EL, R_WR)):
        wrist_ok = ok(wr)
        if kp[wr, 2] > KC:
            vec = kp[wr, :2] - kp[el, :2] if kp[el, 2] > KC else np.zeros(2)
            length = float(np.linalg.norm(vec)) or 0.2 * body
            centre = kp[wr, :2] + 0.3 * vec
            hs = float(np.clip(0.8 * length, 0.10 * body, 0.35 * body))
            crops["hand_" + name] = square_crop(frame, centre[0], centre[1], hs)
            hand_pts[name] = kp[wr, :2]
        else:
            crops["hand_" + name] = np.full((224, 224, 3), 114, np.uint8)
        vis["hand_" + name] = float(kp[wr, 2]) if wrist_ok else 0.0
        vis["arm_" + name] = float(min(kp[sh, 2], kp[el, 2])) if ok(sh) and ok(el) else 0.0
    # both hands in one crop, with some context around them (tap, water, bowl)
    if hand_pts:
        pts = np.array(list(hand_pts.values()))
        c = pts.mean(0)
        spread = float(np.ptp(pts[:, 0])) if len(pts) == 2 else 0.0
        crops["hands"] = square_crop(frame, c[0], c[1], max(1.6 * spread, 0.34 * body))
    else:
        crops["hands"] = np.full((224, 224, 3), 114, np.uint8)

    # upper body with both arms, outermost garment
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


# ---------------------------------------------------------------- cues

def _patch_pixels(ycc, p, r):
    h, w = ycc.shape[:2]
    x, y = int(round(p[0])), int(round(p[1]))
    r = max(int(round(r)), 1)
    patch = ycc[max(y - r, 0):min(y + r + 1, h), max(x - r, 0):min(x + r + 1, w)]
    return patch.reshape(-1, 3)


def skin_reference(ycc, kp, sw):
    """Chroma of this person's own face skin (nose patch), None when the face is not clearly seen."""
    if kp[NOSE, 2] > 0.6 and kp[L_EYE, 2] > 0.5 and kp[R_EYE, 2] > 0.5:
        px = _patch_pixels(ycc, kp[NOSE, :2], max(2, 0.04 * sw))
        if len(px) >= 5:
            return np.median(px[:, 1:], axis=0)
    return None


def skin_fraction(ycc, p0, p1, ref):
    """Share of pixels along the segment p0 to p1 that look like skin. ref is the person's own chroma or None."""
    pts = [p0 + (p1 - p0) * t for t in np.linspace(0.25, 0.85, 8)]
    r = max(1.5, 0.10 * float(np.linalg.norm(p1 - p0)))
    px = np.concatenate([_patch_pixels(ycc, p, r) for p in pts])
    if len(px) == 0:
        return float("nan")
    cr, cb = px[:, 1].astype(float), px[:, 2].astype(float)
    if ref is None:  # generic skin range, weaker
        mask = (cr > 133) & (cr < 175) & (cb > 77) & (cb < 128)
    else:
        mask = (np.abs(cr - ref[0]) < 9) & (np.abs(cb - ref[1]) < 9)
    return float(mask.mean())


def arm_cues(frame, kp, sw):
    """Skin visibility on forearm and upper arm of both sides, with the person's own skin tone when known."""
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    ref = skin_reference(ycc, kp, sw)
    out = np.full(4, np.nan, np.float32)  # fore_l, fore_r, upper_l, upper_r
    for i, (sh, el, wr) in enumerate(((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR))):
        if kp[el, 2] > KC and kp[wr, 2] > KC:
            out[i] = skin_fraction(ycc, kp[el, :2], kp[wr, :2], ref)
        if kp[sh, 2] > KC and kp[el, 2] > KC:
            out[2 + i] = skin_fraction(ycc, kp[sh, :2], kp[el, :2], ref)
    return out, ref is not None


def hand_motion(prev_gray, gray, kp, box):
    """Mean frame difference around the wrists, with the whole person box as the reference level."""
    pts = [kp[j, :2] for j in (L_WR, R_WR) if kp[j, 2] > KC]
    if prev_gray is None or not pts:
        return float("nan"), float("nan")
    h, w = gray.shape
    bh = max(box[3] - box[1], 1.0)
    r = 0.12 * bh
    vals = []
    for p in pts:
        x1, y1, x2, y2 = int(max(p[0] - r, 0)), int(max(p[1] - r, 0)), int(min(p[0] + r, w)), int(min(p[1] + r, h))
        if x2 > x1 and y2 > y1:
            vals.append(np.abs(gray[y1:y2, x1:x2].astype(np.float32) - prev_gray[y1:y2, x1:x2]).mean())
    bx1, by1, bx2, by2 = [int(v) for v in box]
    whole = np.abs(gray[max(by1, 0):by2, max(bx1, 0):bx2].astype(np.float32)
                   - prev_gray[max(by1, 0):by2, max(bx1, 0):bx2]).mean() if by2 > by1 and bx2 > bx1 else float("nan")
    return (float(np.mean(vals)) if vals else float("nan")), float(whole)


def hand_crops(frame, kp, box):
    """Crops right on the left and the right hand. A missing wrist gives a grey square.

    The crop is 0.8 of the forearm length wide. 0.5 was too small for thin clear gloves on 1080p footage, and a
    wide crop also picked up a box of gloves the person was holding, so this is the middle.
    """
    body = max(box[3] - box[1], 1.0)
    crops = []
    for el, wr in ((L_EL, L_WR), (R_EL, R_WR)):
        if kp[wr, 2] <= KC:
            crops.append(np.full((224, 224, 3), 114, np.uint8))
            continue
        vec = kp[wr, :2] - kp[el, :2] if kp[el, 2] > KC else np.zeros(2)
        length = float(np.linalg.norm(vec)) or 0.2 * body
        c = kp[wr, :2] + 0.35 * vec
        crops.append(square_crop(frame, c[0], c[1], float(np.clip(0.8 * length, 0.05 * body, 0.45 * body))))
    return crops


def forearm_skin(ycc, kp):
    """Share of skin coloured pixels on the forearm (elbow towards the wrist, the hand itself is left out), per arm.

    This is what decides the sleeve length, not the type of garment: a rolled up chef jacket and a short sleeve
    shirt both leave the forearm bare. Very dark pixels do not count as skin, a black sleeve in warm light
    otherwise looks like skin. NaN when the elbow or the wrist is not found.
    """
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


# ---------------------------------------------------------------- embedding models

_LOADED = {}


def get_embedder(tag):
    """Embedders are big, so I load each one once. tag looks like openclip:ViT-B-16:laion2b_s34b_b88k."""
    if tag not in _LOADED:
        if tag.startswith("openclip"):
            _, name, pretrained = tag.split(":", 2)
            _LOADED[tag] = Embedder("openclip", name, pretrained)
        else:
            _, name = tag.split(":", 1)
            _LOADED[tag] = Embedder("siglip", name)
    return _LOADED[tag]

class Embedder:
    """Frozen image and text encoder. kind is openclip or siglip."""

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
        """L2 normalised embeddings for a list of 224x224 BGR crops."""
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
    """Softmax over classes. text_embs is a list with one (n_prompts, d) array per class, averaged per class."""
    protos = np.stack([t.mean(0) / np.linalg.norm(t.mean(0)) for t in text_embs])
    logits = scale * img_emb.astype(np.float32) @ protos.T
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


class ActionModel:
    """VideoMAE fine tuned on Kinetics-400, it knows a washing hands class."""

    NAME = "MCG-NJU/videomae-base-finetuned-kinetics"

    def __init__(self):
        from transformers import VideoMAEForVideoClassification
        self.model = VideoMAEForVideoClassification.from_pretrained(self.NAME).to(DEVICE).to(DTYPE).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 1, 3, 1, 1)

    @torch.no_grad()
    def logits(self, clips_bgr):
        """clips_bgr: list of (16, 224, 224, 3) uint8 arrays, returns (n, 400) logits."""
        x = torch.from_numpy(np.stack(clips_bgr)[..., ::-1].copy()).to(DEVICE)
        x = ((x.permute(0, 1, 4, 2, 3).float() / 255 - self.mean) / self.std).to(DTYPE)
        return self.model(pixel_values=x).logits.float().cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------- zero shot scoring

# state 0 is the one I give the probability for
STATES = {"T1": ("gloves", "bare_hands"), "T2": ("half_sleeve", "full_sleeve"),
          "T3": ("cap", "bare_head"), "T4": ("washing", "not_washing")}
NAMES = {"T1": "hand covering", "T2": "sleeve length", "T3": "head covering", "T4": "hand washing"}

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
    "T4": {
        "A": (["a photo of hands being washed under running water", "a person washing their hands at a sink"],
              ["a photo of a person's hands holding something", "a person cooking in a kitchen"]),
        "B": (["hands under a running tap with soap and water", "a person scrubbing their hands with soap at a sink",
               "wet soapy hands at a kitchen sink"],
              ["hands chopping food on a counter", "hands holding a pan or a knife", "dry hands resting"]),
    },
}
REGION = {"T1": ("hand_tl", "hand_tr"), "T2": ("upper",), "T3": ("head",), "T4": ("hands",)}
VIS_COL = {"head": 0, "hand_l": 1, "hand_r": 2, "arm_l": 3, "arm_r": 4, "torso": 5}


class TextCache:
    """Caches the text embeddings of every prompt set for the loaded embedders."""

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
    """P(state 0) for every record from model k and one crop region."""
    tag = str(F["models"][k])
    return tc.probs(tag, F[f"emb{k}_{region}"].astype(np.float32), PROMPTS[beh][prompt_set])[:, 0]


def head_visibility(F, back_guess=0.0):
    """Visibility of the head per record. back_guess is the value for a head seen from behind."""
    w, h = int(F["w"]), int(F["h"])
    geo = [head_geometry(F["rec_box"][i], F["rec_kp"][i], w, h) for i in range(len(F["rec_box"]))]
    conf = np.array([g[3] for g in geo])
    back = np.array([g[4] for g in geo])
    return np.where(conf > 0.3, conf, back_guess * back)


def region_visibility(F, region):
    v = F["rec_vis"]
    return {"head": head_visibility(F), "hand_l": v[:, 1], "hand_r": v[:, 2], "hands": np.maximum(v[:, 1], v[:, 2]),
            "upper": np.minimum(v[:, 5], np.maximum(v[:, 3], v[:, 4]))}[region]


def washing_prob(F, mode="sum"):
    """VideoMAE probability of the washing hands class, filled to every record of the same person."""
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
            prob[idx] = np.interp(frame[idx], frame[ok], prob[ok])  # nearest window in time
    return prob


# ---------------------------------------------------------------- temporal smoothing and aggregation

def smooth_posterior(p0, weight, eps):
    """Two state forward backward. p0 is P(state 0) per step, weight in 0..1 says how much I trust a step.

    eps is the chance of switching state between two samples, so a small eps gives long segments.
    """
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


MIN_SAMPLES = 5  # visible samples a person needs before their score counts, about 0.7 s of video


def person_posteriors(F, p0, vis, temp, eps, vis_thr):
    """Smooth the score of every tracked person over time, returns the posterior of state 0 per record."""
    post = np.full(len(p0), np.nan, np.float32)
    gid, frame = F["rec_gid"], F["rec_frame"]
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        idx = idx[np.argsort(frame[idx])]
        w = np.where(vis[idx] >= vis_thr, temp * np.clip(vis[idx], 0, 1), 0.0)
        # a track that hardly shows the body part has no real evidence, so it stays undecided. Two odd samples
        # must not set a state that is then held for half a minute.
        if (w > 0).sum() >= MIN_SAMPLES:
            post[idx] = smooth_posterior(p0[idx], w, eps)
    return post


def primary_order(F, vis):
    """People ranked by how much of the video they are clearly visible (box area times visibility)."""
    area = (F["rec_box"][:, 2] - F["rec_box"][:, 0]) * (F["rec_box"][:, 3] - F["rec_box"][:, 1]) / float(F["w"] * F["h"])
    score = {g: float((area * np.clip(vis, 0, 1))[F["rec_gid"] == g].sum()) for g in np.unique(F["rec_gid"])}
    return sorted(score, key=score.get, reverse=True), score


def aggregate(F, post, vis, rule, extra=None, vis_thr=0.15):
    """One value per sample frame. Returns (frames, P(state 0), confidence weight, visible flag)."""
    frames = np.unique(F["rec_frame"])
    order, _ = primary_order(F, vis)
    rank = {g: i for i, g in enumerate(order)}
    area = (F["rec_box"][:, 2] - F["rec_box"][:, 0]) * (F["rec_box"][:, 3] - F["rec_box"][:, 1]) / float(F["w"] * F["h"])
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
            continue  # nobody shows this body part here, so I leave it undecided and hold the previous state
        rs = [r for r in rs if vis[r] >= vis_thr]
        if rule == "primary":
            r = min(rs, key=lambda r: rank[int(F["rec_gid"][r])])
            out_p[k], out_w[k] = post[r], vis[r]
        elif rule == "prominent":  # whoever is biggest and most visible at this moment, even if the track ID changes
            r = max(rs, key=lambda r: area[r] * vis[r])
            out_p[k], out_w[k] = post[r], vis[r]
        elif rule == "sink" and extra is not None:
            r = max(rs, key=lambda r: extra[r] if np.isfinite(extra[r]) else -1)
            out_p[k], out_w[k] = post[r], vis[r]
        else:  # vote
            wt = np.array([max(vis[r], 1e-3) * (area[r] ** 0.5) for r in rs])
            lg = np.array([np.log(np.clip(post[r], 0.02, 0.98) / (1 - np.clip(post[r], 0.02, 0.98))) for r in rs])
            out_p[k] = 1 / (1 + np.exp(-(wt * lg).sum() / wt.sum()))
            out_w[k] = float(wt.max())
    return frames, out_p, out_w, seen


def fill_gaps(p):
    """No person at some samples: hold the last state, and use the first known state before the first person."""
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
    """Merge runs shorter than min_len samples into their longer neighbour, repeat until none are left."""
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


def flicker_per_min(state, step_frames, fps):
    changes = int((np.diff(state) != 0).sum())
    minutes = len(state) * step_frames / fps / 60
    return changes / max(minutes, 1e-9)


def to_intervals(beh, frames, p0, conf, hidden, F, min_seg_s=2.0):
    """Contiguous intervals from 0 to the end of the video. p0 is P(state 0) at every sample frame."""
    fps, step = float(F["fps"]), int(F["step"])
    s0, s1 = STATES[beh]
    state = np.where(fill_gaps(p0) > 0.5, 0, 1)  # a tie means no evidence, which falls on the second state
    state = merge_short(state, max(1, int(round(min_seg_s * fps / step))))
    label = np.array([s0, s1, "not_visible"], dtype=object)[np.where(hidden, 2, state)]
    start_frame = int(F["start"])
    times = (frames - start_frame) / fps
    times[0] = 0.0
    end = int(F["n_frames"]) / fps
    out, i = [], 0
    while i < len(label):
        j = i
        while j + 1 < len(label) and label[j + 1] == label[i]:
            j += 1
        t1 = times[j + 1] if j + 1 < len(times) else end
        c = np.where(state[i:j + 1] == 0, np.nan_to_num(p0[i:j + 1], nan=0.5), 1 - np.nan_to_num(p0[i:j + 1], nan=0.5))
        out.append([label[i], round(float(times[i]), 3), round(float(t1), 3), round(float(np.clip(np.mean(c), 0, 1)), 3)])
        i = j + 1
    return out


def hidden_stretches(seen, frames, F, min_s=8.0):
    """not_visible only where no person shows the body part for min_s seconds or more, otherwise I commit to a state."""
    fps, step = float(F["fps"]), int(F["step"])
    need = int(round(min_s * fps / step))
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


def log_experiment(path, **row):
    import csv
    import os
    from datetime import datetime
    cols = ["time", "behaviour", "video", "method", "model", "settings", "pos_fraction", "flicker_per_min", "agreement", "notes"]
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({"time": datetime.now().strftime("%H:%M:%S"), **{c: row.get(c, "") for c in cols[1:]}})


# ---------------------------------------------------------------- final settings and per person scores

# the settings I picked after the experiments in outputs/experiments_behaviours.csv
T4_CFG = dict(thr=0.25, gain=1.5, close_bonus=0.5, vis_thr=0.3, temp=0.6, eps=0.03, min_seg=1.5)
CONFIG = {
    "T1": dict(sets="C", bias=2.2, vis_thr=0.4, temp=0.6, eps=0.03, min_seg=8.0),
    "T2": dict(sets="AB", skin_gain=8.0, clip_weight=0.3, vis_thr=0.5, temp=0.6, eps=0.03, min_seg=4.0),
    "T3": dict(sets="AB", back_guess=0.0, vis_thr=0.5, temp=0.6, eps=0.03, min_seg=3.0),
    "T4": T4_CFG,
}


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ensemble(F, tc, beh, sets, region):
    """Average the logits of every model and prompt set, so no single prompt wording decides."""
    zs = [_logit(zero_shot(F, tc, beh, s, k, region)) for k in range(len(F["models"])) for s in sets]
    return _sigmoid(np.mean(zs, 0))


def person_scores(F, tc, beh):
    """Per record P(state 0) and visibility for one behaviour, before temporal smoothing."""
    cfg = CONFIG[beh]
    if beh == "T1":
        v = F["rec_vis"]
        zl = np.where(v[:, 1] >= cfg["vis_thr"], _logit(ensemble(F, tc, "T1", cfg["sets"], "hand_tl")), np.nan)
        zr = np.where(v[:, 2] >= cfg["vis_thr"], _logit(ensemble(F, tc, "T1", cfg["sets"], "hand_tr")), np.nan)
        # gloves when at least one visible hand looks gloved. Thin clear gloves look a lot like skin, so the
        # bar is high (bias) and the temporal smoothing then keeps the long runs together
        with np.errstate(all="ignore"):
            z = np.fmax(zl, zr) - cfg["bias"]
            return _sigmoid(z), np.maximum(v[:, 1], v[:, 2])
    if beh == "T2":
        zc = _logit(ensemble(F, tc, "T2", cfg["sets"], "upper"))
        # bare forearm skin decides when I can find an elbow and a wrist, the garment model only fills in
        with np.errstate(all="ignore"):
            fm = np.fmax(F["rec_fskin"][:, 0], F["rec_fskin"][:, 1])
        zs = np.clip(cfg["skin_gain"] * (fm - 0.5), -4, 4)
        return _sigmoid(np.where(np.isfinite(fm), zs + cfg["clip_weight"] * zc, zc)), region_visibility(F, "upper")
    if beh == "T3":
        return ensemble(F, tc, "T3", cfg["sets"], "head"), head_visibility(F, cfg["back_guess"])
    if beh == "T4":
        # I only call it washing when the action model clearly sees it, the hands are close together and visible
        wp = np.clip(washing_prob(F), 1e-4, 1)
        z = cfg["gain"] * (np.log(wp) - np.log(cfg["thr"]))
        kp = F["rec_kp"]
        sw = np.linalg.norm(kp[:, L_SH, :2] - kp[:, R_SH, :2], axis=1)
        gap = np.linalg.norm(kp[:, L_WR, :2] - kp[:, R_WR, :2], axis=1)
        close = (kp[:, L_WR, 2] > KC) & (kp[:, R_WR, 2] > KC) & (gap < 0.8 * np.maximum(sw, 1.0))
        z = z + np.where(close, cfg["close_bonus"], -cfg["close_bonus"])
        v = F["rec_vis"]
        return _sigmoid(z), np.maximum(v[:, 1], v[:, 2])
    raise ValueError(beh)
