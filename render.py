"""Software 3D renderer (numpy + OpenCV) with focus highlighting and overlays."""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib

from geometry import PID, FLOWER_PARTS, build, smooth

_FD = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')
_fc = {}


def font(style, size):
    key = (style, size)
    if key not in _fc:
        fn = {'r': 'DejaVuSans.ttf', 'b': 'DejaVuSans-Bold.ttf',
              'i': 'DejaVuSans-Oblique.ttf', 'bi': 'DejaVuSans-BoldOblique.ttf'}[style]
        _fc[key] = ImageFont.truetype(os.path.join(_FD, fn), size)
    return _fc[key]


FOCUS_PARTS = {
    'overview': None, 'habit': None,
    'stem': ['stem'], 'leaves': ['leaves'], 'sepals': ['sepals'],
    'petals': ['petals'], 'stamens': ['stamens'], 'pistil': ['pistil'],
    'fruit': ['fruit'], 'bracts': ['bracts'], 'spur': ['spur'],
    'flower': list(FLOWER_PARTS),
}
FOCUS_ELEV = {'overview': 18, 'habit': 16, 'stem': 14, 'leaves': 38, 'sepals': 32, 'petals': 30,
              'stamens': 40, 'pistil': 40, 'fruit': 20, 'bracts': 28, 'spur': 22, 'flower': 28}
FOCUS_ZOOM = {'overview': 1.0, 'habit': 0.95, 'stem': 0.8, 'leaves': 1.0, 'sepals': 1.5, 'petals': 1.5,
              'stamens': 1.8, 'pistil': 1.9, 'fruit': 1.4, 'bracts': 1.4, 'spur': 1.6, 'flower': 1.5}
FOCUS_LABEL = {'overview': 'PLANT', 'habit': 'HABIT', 'stem': 'STEM', 'leaves': 'LEAVES', 'sepals': 'SEPALS',
               'petals': 'PETALS', 'stamens': 'STAMENS', 'pistil': 'PISTIL', 'fruit': 'FRUIT',
               'bracts': 'BRACTS', 'spur': 'SPUR', 'flower': 'FLOWER'}


def ease(x):
    return smooth(x)


class Scene:
    def __init__(self, spec, out_w=1280, out_h=720, ss=2):
        self.spec = spec
        self.W, self.H, self.ss = out_w, out_h, ss
        self.RW, self.RH = out_w * ss, out_h * ss
        self.f = 0.95 * self.RW
        self.cx, self.cy = 0.60 * self.RW, 0.47 * self.RH
        q, c, p = build(spec, 1.0)
        self.final = (q, c, p)
        ctr = q.mean(1)
        lo, hi = ctr.min(0), ctr.max(0)
        self.bb_c = (lo + hi) / 2
        self.bb_r = max(0.5 * np.linalg.norm(hi - lo), 0.6)
        self.focus_cache = {}
        self.bg = self._bg()
        self.g_cache_key = None

    def _bg(self):
        h, w = self.RH, self.RW
        y = np.linspace(0, 1, h)[:, None]
        top = np.array([40, 30, 18], float)   # BGR
        bot = np.array([84, 62, 36], float)
        col = top + (bot - top) * y
        img = np.repeat(col[:, None, :], w, axis=1)
        xx = np.linspace(-1, 1, w)[None, :]
        vig = 1 - 0.28 * (xx ** 2) - 0.16 * ((y * 2 - 1) ** 2)
        img = img * vig[..., None]
        return img.astype(np.uint8)

    # ------------------------------------------------------------ focus info
    def focus_info(self, focus):
        if focus in self.focus_cache:
            return self.focus_cache[focus]
        parts = FOCUS_PARTS.get(focus)
        q, c, p = self.final
        if parts is None:
            res = (self.bb_c.copy(), self.bb_r * (0.95 if focus == 'overview' else 0.85), None)
        else:
            ids = [PID[x] for x in parts]
            mask = np.isin(p, ids)
            if not mask.any():
                res = (self.bb_c.copy(), self.bb_r, None)
            else:
                ctr = q[mask].mean(1)
                cen = ctr.mean(0)
                d = np.linalg.norm(ctr - cen, axis=1)
                r = max(np.percentile(d, 92) * 1.25, 0.12)
                if focus in ('leaves', 'stem'):
                    cen = 0.7 * cen + 0.3 * self.bb_c
                    r = max(r, 0.35 * self.bb_r)
                res = (cen, r, ids)
        self.focus_cache[focus] = res
        return res

    # -------------------------------------------------------------- camera
    def cam_params(self, focus):
        cen, r, ids = self.focus_info(focus)
        zoom = FOCUS_ZOOM.get(focus, 1.0)
        dist = (r * 4.3) / zoom * (1.0 if focus not in ('overview', 'habit') else 1.05)
        return cen, dist, np.radians(FOCUS_ELEV.get(focus, 25))

    def project(self, V, cam):
        tgt, dist, az, el = cam
        cp = tgt + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        fwd = (tgt - cp) / np.linalg.norm(tgt - cp)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rel = V - cp
        x, y, z = rel @ right, rel @ up, rel @ fwd
        z = np.maximum(z, 0.05)
        sx = self.cx + self.f * x / z
        sy = self.cy - self.f * y / z
        return np.stack([sx, sy], -1), z, (right, up, fwd)

    # --------------------------------------------------------------- render
    def render(self, geom, cam, focus_ids, focus_amt, t):
        q, c, p = geom
        n = len(q)
        V = q.reshape(-1, 3)
        S, Z, (right, up, fwd) = self.project(V, cam)
        S = S.reshape(n, 4, 2)
        Zq = Z.reshape(n, 4).mean(1)
        # normals in camera space
        d1, d2 = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
        nr = np.cross(d1, d2)
        nr /= (np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12)
        nc = np.stack([nr @ right, nr @ up, nr @ fwd], -1)
        Lv = np.array([-0.35, 0.55, -0.75])
        Lv /= np.linalg.norm(Lv)
        diff = np.abs(nc @ Lv)
        rim = 1 - np.abs(nc[:, 2])
        shade = 0.40 + 0.62 * diff + 0.10 * rim
        col = np.clip(c * shade[:, None], 0, 1)
        # depth fog
        zn, zf = Zq.min(), Zq.max()
        fog = ((Zq - zn) / max(zf - zn, 1e-6) * 0.18)[:, None]
        bgc = np.array([0.20, 0.25, 0.30])
        col = col * (1 - fog) + bgc * fog
        # dim non-focused parts
        if focus_ids is not None and focus_amt > 0:
            isf = np.isin(p, focus_ids)
            dimk = (0.62 * focus_amt)
            grey = col.mean(1, keepdims=True) * 0.55 + 0.10
            dimmed = col * (1 - dimk) + grey * dimk * 0.8 + bgc * dimk * 0.25
            col = np.where(isf[:, None], np.clip(col * (1 + 0.12 * focus_amt), 0, 1), dimmed)
        else:
            isf = np.zeros(n, bool)
        bgr = (col[:, ::-1] * 255).astype(np.uint8)
        pts = np.round(S).astype(np.int32)
        img = self.bg.copy()
        # ground shadow
        self._shadow(img, cam)
        order = np.argsort(-Zq)
        onscr = ((pts[..., 0] > -50).any(1) & (pts[..., 0] < self.RW + 50).any(1) &
                 (pts[..., 1] > -50).any(1) & (pts[..., 1] < self.RH + 50).any(1))
        bl = bgr.tolist()
        fp = cv2.fillConvexPoly
        for i in order:
            if onscr[i]:
                fp(img, pts[i], bl[i])
        # focus glow + outline
        if focus_ids is not None and focus_amt > 0.02 and isf.any():
            mask = np.zeros((self.RH, self.RW), np.uint8)
            for i in order:
                if isf[i] and onscr[i]:
                    fp(mask, pts[i], 255)
            k = max(3, int(self.ss * 5))
            glow = cv2.GaussianBlur(mask, (0, 0), self.ss * 9).astype(np.float32) / 255.0
            pulse = 0.75 + 0.25 * np.sin(t * 5.0)
            add = glow[..., None] * np.array([120, 215, 255], np.float32) * (0.55 * focus_amt * pulse)
            img = np.clip(img.astype(np.float32) + add, 0, 255).astype(np.uint8)
            edge = cv2.dilate(mask, np.ones((k, k), np.uint8)) - mask
            ed = (edge > 0)
            img[ed] = (img[ed].astype(np.float32) * (1 - 0.8 * focus_amt)
                       + np.array([170, 235, 255], np.float32) * 0.8 * focus_amt).astype(np.uint8)
        out = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return out

    def _shadow(self, img, cam):
        th = np.linspace(0, 2 * np.pi, 40)
        q = self.final[0]
        hx = np.abs(q.mean(1)[:, :2] - self.bb_c[:2]).max()
        R = max(hx * 1.15, 0.8)
        ring = np.stack([self.bb_c[0] + R * np.cos(th), self.bb_c[1] + R * np.sin(th), np.zeros_like(th)], -1)
        S, _, _ = self.project(ring, cam)
        ov = img.copy()
        cv2.fillPoly(ov, [np.round(S).astype(np.int32)], (22, 28, 20))
        cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)

    def anchor(self, focus, cam):
        cen, r, ids = self.focus_info(focus)
        S, _, _ = self.project(cen[None, :], cam)
        return S[0] / self.ss


# ----------------------------------------------------------------- overlays
def _wrap(draw, text, fnt, maxw):
    words = text.split()
    lines, cur = [], []
    for w in words:
        trial = ' '.join(cur + [w])
        if draw.textlength(trial, font=fnt) <= maxw or not cur:
            cur.append(w)
        else:
            lines.append(cur)
            cur = [w]
    if cur:
        lines.append(cur)
    return lines


def overlay(frame_bgr, spec, segs, idx, seg_prog, t_total, T_total, tags, anchor_xy, focus_amt, W, H,
            title_fade=1.0):
    img = Image.fromarray(frame_bgr[:, :, ::-1]).convert('RGBA')
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    s = W / 1280.0
    # left info panel
    px, py, pw = int(24 * s), int(24 * s), int(330 * s)
    ph = int(175 * s) + int(24 * s) * len(tags)
    d.rounded_rectangle([px, py, px + pw, py + ph], int(14 * s), fill=(8, 18, 24, 170))
    d.text((px + 18 * s, py + 14 * s), f"PLATE {spec['plate']}", font=font('b', int(14 * s)), fill=(150, 215, 240, 255))
    y = py + 38 * s
    for ln in _wrap(d, spec['latin'], font('bi', int(26 * s)), pw - 36 * s):
        d.text((px + 18 * s, y), ' '.join(ln), font=font('bi', int(26 * s)), fill=(255, 255, 255, 255))
        y += 32 * s
    if spec.get('common'):
        d.text((px + 18 * s, y), spec['common'], font=font('r', int(17 * s)), fill=(255, 224, 150, 255))
        y += 26 * s
    d.text((px + 18 * s, y), f"Family: {spec['family']}", font=font('r', int(15 * s)), fill=(190, 205, 210, 255))
    y += 34 * s
    d.line([px + 18 * s, y, px + pw - 18 * s, y], fill=(120, 150, 160, 120), width=1)
    y += 12 * s
    for i, tg in enumerate(tags):
        cur = (i == idx)
        d.ellipse([px + 18 * s, y + 5 * s, px + 30 * s, y + 17 * s],
                  fill=(255, 205, 90, 255) if cur else ((90, 190, 120, 255) if i < idx else (70, 85, 92, 255)))
        d.text((px + 42 * s, y), tg, font=font('b' if cur else 'r', int(15 * s)),
               fill=(255, 255, 255, 255) if cur else (170, 185, 190, 255))
        y += 24 * s
    # callout
    tag = tags[idx]
    if anchor_xy is not None and focus_amt > 0.05 and segs[idx][0] not in ('overview', 'habit'):
        bx, by = W * 0.70, H * 0.12
        fnt = font('b', int(22 * s))
        tw = d.textlength(tag, font=fnt)
        a = int(255 * min(1, focus_amt * 1.4))
        ax_, ay_ = anchor_xy
        d.line([bx, by + 18 * s, ax_, ay_], fill=(255, 224, 150, int(a * 0.8)), width=max(2, int(2 * s)))
        d.ellipse([ax_ - 6 * s, ay_ - 6 * s, ax_ + 6 * s, ay_ + 6 * s], outline=(255, 224, 150, a), width=max(2, int(2 * s)))
        d.rounded_rectangle([bx - 14 * s, by - 8 * s, bx + tw + 14 * s, by + 38 * s], int(10 * s),
                            fill=(12, 24, 30, int(215 * min(1, focus_amt * 1.4))), outline=(255, 224, 150, a), width=2)
        d.text((bx, by), tag, font=fnt, fill=(255, 236, 180, a))
    # subtitle
    text = segs[idx][1]
    fnt = font('r', int(25 * s))
    maxw = W * 0.80
    lines = _wrap(d, text, fnt, maxw)
    nwords = sum(len(l) for l in lines)
    spoken = int(np.clip(seg_prog, 0, 1) * nwords + 0.99)
    lh = 36 * s
    bh = lh * len(lines) + 26 * s
    bx0, by0 = W * 0.10, H - bh - 40 * s
    d.rounded_rectangle([bx0 - 20 * s, by0, W * 0.90 + 20 * s, by0 + bh], int(14 * s), fill=(6, 12, 16, 190))
    k = 0
    y = by0 + 13 * s
    for ln in lines:
        x = bx0
        for w in ln:
            k += 1
            c = (255, 255, 255, 255) if k <= spoken else (140, 155, 160, 255)
            d.text((x, y), w, font=fnt, fill=c)
            x += d.textlength(w + ' ', font=fnt)
        y += lh
    # progress bar
    d.rectangle([0, H - 5 * s, W * (t_total / max(T_total, 1e-6)), H], fill=(120, 215, 150, 255))
    out = Image.alpha_composite(img, lay).convert('RGB')
    return np.asarray(out)[:, :, ::-1].copy()
