"""Shared helpers for the Streamlit catalogue (no streamlit import here)."""
import os
import numpy as np
import cv2

from plants_data import PLANTS, by_plate
from geometry import build, PID
from render import Scene, FOCUS_PARTS, FOCUS_LABEL

HERE = os.path.dirname(os.path.abspath(__file__))
THUMBS = os.path.join(HERE, 'assets', 'thumbs')
OUT = os.path.join(HERE, 'out')

FOCUS_TR = {
    'overview': 'Genel görünüm', 'habit': 'Büyüme biçimi', 'stem': 'Gövde', 'leaves': 'Yapraklar',
    'sepals': 'Çanak yapraklar', 'petals': 'Taç yapraklar', 'stamens': 'Erkek organlar',
    'pistil': 'Dişi organ', 'fruit': 'Meyve', 'bracts': 'Brakteler', 'spur': 'Mahmuz',
    'flower': 'Tüm çiçek',
}
HABIT_TR = {'erect': 'Dik', 'cushion': 'Yastık', 'prostrate': 'Yayılıcı', 'shrub': 'Çalı', 'climber': 'Tırmanıcı'}
FORM_TR = {'open': 'Açık (yıldız/tabak)', 'bell': 'Çan', 'pea': 'Kelebeksi', 'viola': 'Menekşe tipi'}
COLOR_GROUPS = {
    'Beyaz / krem': ['white', 'cream'],
    'Sarı / turuncu': ['yellow', 'gold', 'orange'],
    'Pembe / kırmızı': ['pink', 'palepink', 'rose', 'red', 'crimson'],
    'Mor / lila': ['violet', 'purple', 'lilac'],
    'Mavi': ['blue', 'azure', 'paleblue', 'darkblue'],
}


def color_group(spec):
    fl = spec.get('fl', {})
    col = fl.get('col') or (spec.get('infl', {}) or {}).get('col')
    if fl.get('form') == 'bell' and not col:
        col = 'blue'
    for g, names in COLOR_GROUPS.items():
        if col in names:
            return g
    return 'Diğer'


def meta(spec):
    fl = spec.get('fl', {})
    return dict(plate=spec['plate'], id=spec['id'], latin=spec['latin'], common=spec.get('common', ''),
                family=spec['family'], habit=HABIT_TR.get(spec['habit'], spec['habit']),
                habit_key=spec['habit'], height_in=spec['H'], form=FORM_TR.get(fl.get('form'), '-'),
                color=color_group(spec), infl=(spec.get('infl') or {}).get('type', 'single'),
                tags=[s[2] if len(s) > 2 else s[0].upper() for s in spec['segs']])


def view_cam(scene, focus, az_deg, el_deg, zoom):
    tgt, dist, el0 = scene.cam_params(focus)
    el = np.radians(el_deg) if el_deg is not None else el0
    return (tgt, dist / zoom, np.radians(az_deg), el)


def render_view(scene, spec, focus='overview', az=-50, el=None, zoom=1.0, g=1.0, highlight=True, t=0.0):
    geom = scene.final if g >= 0.999 else build(spec, round(g, 2))
    cam = view_cam(scene, focus, az, el, zoom)
    _, _, ids = scene.focus_info(focus)
    fa = 1.0 if (highlight and ids is not None and g > 0.6) else 0.0
    return scene.render(geom, cam, ids if fa else None, fa, t)     # BGR


def thumb_path(plate):
    return os.path.join(THUMBS, f'plate{plate:02d}.png')


def make_thumb(spec, force=False, w=480, h=360):
    p = thumb_path(spec['plate'])
    if os.path.exists(p) and not force:
        return p
    os.makedirs(THUMBS, exist_ok=True)
    W, H = w * 2, h * 2
    sc = Scene(spec, W, H, 2)
    img = render_view(sc, spec, 'overview', az=-50, zoom=1.0)
    bg = cv2.resize(sc.bg, (W, H), interpolation=cv2.INTER_AREA)
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(2) > 40
    ys, xs = np.where(diff)
    if len(xs) > 50:
        x0, x1 = np.percentile(xs, [0.3, 99.7]); y0, y1 = np.percentile(ys, [0.3, 99.7])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw, bh = (x1 - x0) * 1.25 + 40, (y1 - y0) * 1.25 + 40
        r = max(bw / w, bh / h)
        cw, ch = w * r, h * r
        # keep crop inside the frame by shifting; pad with bg colour if larger
        x0c, y0c = int(cx - cw / 2), int(cy - ch / 2)
        pad = int(max(cw, ch))
        big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        crop = big[y0c + pad:y0c + pad + int(ch), x0c + pad:x0c + pad + int(cw)]
        img = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    else:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(p, img)
    return p


def video_path(plate):
    if os.path.isdir(OUT):
        for f in sorted(os.listdir(OUT)):
            if f.startswith(f'plate{plate:02d}_') and f.endswith('.mp4'):
                return os.path.join(OUT, f)
    return None


def turntable_gif(spec, path, frames=36, w=480, h=360, focus='flower'):
    """Small rotating preview as GIF (uses Pillow)."""
    from PIL import Image
    sc = Scene(spec, w, h, 2)
    ims = []
    for i in range(frames):
        im = render_view(sc, spec, focus, az=-90 + i * 360 / frames, zoom=1.0, highlight=False)
        ims.append(Image.fromarray(im[:, :, ::-1]))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=70, loop=0)
    return path
