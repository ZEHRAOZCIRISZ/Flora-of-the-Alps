"""Procedural 3D plant geometry for the Flora of the Alps visualiser.

Everything is built from quads (N,4,3) tagged with a *part* id so that the
renderer can highlight e.g. the petals while the narrator talks about them.
Units are inches (the book's unit).
"""
import numpy as np

PARTS = ['stem', 'leaves', 'sepals', 'petals', 'stamens', 'pistil',
         'fruit', 'bracts', 'spur']
PID = {n: i for i, n in enumerate(PARTS)}
FLOWER_PARTS = ('petals', 'sepals', 'stamens', 'pistil', 'spur')

COL = {
    'white': (0.97, 0.96, 0.93), 'cream': (0.96, 0.93, 0.74),
    'yellow': (0.98, 0.84, 0.15), 'gold': (0.96, 0.70, 0.08),
    'orange': (0.96, 0.52, 0.12), 'pink': (0.96, 0.58, 0.72),
    'palepink': (0.98, 0.78, 0.86), 'rose': (0.90, 0.32, 0.50),
    'red': (0.84, 0.14, 0.18), 'crimson': (0.72, 0.08, 0.26),
    'lilac': (0.72, 0.58, 0.88), 'violet': (0.50, 0.30, 0.78),
    'purple': (0.48, 0.14, 0.50), 'blue': (0.28, 0.45, 0.90),
    'azure': (0.34, 0.62, 0.96), 'paleblue': (0.66, 0.78, 0.96),
    'darkblue': (0.16, 0.20, 0.62),
    'green': (0.28, 0.58, 0.22), 'leaf': (0.30, 0.60, 0.24),
    'leafdark': (0.12, 0.36, 0.14), 'leaflight': (0.55, 0.78, 0.35),
    'grey': (0.62, 0.70, 0.62), 'silver': (0.80, 0.86, 0.84),
    'brown': (0.42, 0.28, 0.16), 'stem': (0.36, 0.55, 0.22),
    'wood': (0.40, 0.28, 0.18), 'redbrown': (0.55, 0.22, 0.14),
    'anther': (0.95, 0.78, 0.18), 'blackish': (0.18, 0.12, 0.16),
}


def C(c):
    if isinstance(c, str):
        return np.array(COL[c], float)
    return np.array(c, float)


def mix(a, b, t):
    return a + (b - a) * t


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def frame_from(a):
    a = unit(a)
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(a, h))
    e2 = np.cross(a, e1)
    return e1, e2


def rot(v, axis, ang):
    """Rodrigues rotation of v about axis by ang."""
    k = unit(axis)
    v = np.asarray(v, float)
    return (v * np.cos(ang) + np.cross(k, v) * np.sin(ang)
            + k * np.dot(k, v) * (1 - np.cos(ang)))


class Mesh:
    def __init__(self):
        self.q, self.c, self.p = [], [], []

    def add(self, quads, colors, part):
        quads = np.asarray(quads, float).reshape(-1, 4, 3)
        n = len(quads)
        if n == 0:
            return
        colors = np.asarray(colors, float)
        if colors.ndim == 1:
            colors = np.broadcast_to(colors, (n, 3))
        self.q.append(quads)
        self.c.append(colors)
        self.p.append(np.full(n, PID[part]))

    def arrays(self):
        return (np.concatenate(self.q), np.concatenate(self.c),
                np.concatenate(self.p))


def grid_quads(P):
    return np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]],
                    axis=2).reshape(-1, 4, 3)


def grad_cols(nu, nv, base, col, tip, vein=None):
    t = (np.arange(nu - 1) + 0.5) / (nu - 1)
    cb, cc = C(base), C(col)
    ct = C(tip) if tip is not None else cc
    a = np.clip(t / 0.55, 0, 1)[:, None]
    b = np.clip((t - 0.6) / 0.4, 0, 1)[:, None]
    colr = mix(cb[None, :], cc[None, :], a)
    colr = mix(colr, ct[None, :], b)
    out = np.repeat(colr[:, None, :], nv - 1, axis=1)
    if vein is not None:
        mask = (np.arange(nv - 1) % 2 == 0)
        out[:, mask, :] = mix(out[:, mask, :], C(vein)[None, None, :], 0.5)
    return out.reshape(-1, 3)


def prof(shape, u):
    u = np.clip(u, 0, 1)
    if shape == 'obovate':
        return np.sin(np.pi * u ** 1.4) ** 0.65
    if shape == 'ovate':
        return np.sin(np.pi * u ** 0.7) ** 0.7
    if shape == 'lanceolate':
        return np.sin(np.pi * u ** 0.85) ** 1.1
    if shape == 'linear':
        return np.clip(u * 10, 0, 1) ** 0.5 * np.clip((1 - u) * 5, 0, 1) ** 0.7
    if shape == 'round':
        return np.sin(np.pi * u) ** 0.55
    if shape == 'spathulate':
        return np.sin(np.pi * u ** 1.9) ** 0.7
    return np.sin(np.pi * u ** 0.85)


def petal(m, part, o, d, n, L, W, shape='obovate', curl=0.0, cup=0.2,
          notch=0.0, tooth=0, col='white', base=None, tip=None, vein=None,
          nu=6, nv=5, side=0.0):
    """General curved leaf-like surface. d = direction, n = 'up' normal,
    L = length, W = half-width."""
    o = np.asarray(o, float)
    d = unit(d)
    n = unit(n - d * np.dot(n, d))
    s = np.cross(d, n)
    t = np.linspace(0, 1, nu)[:, None]
    v = np.linspace(-1, 1, nv)[None, :]
    umax = 1 - notch * (1 - np.abs(v)) ** 2
    if tooth:
        umax = umax - 0.09 * (0.5 + 0.5 * np.cos(tooth * np.pi * v))
    u = t * umax
    if abs(curl) < 1e-6:
        A, B = u, 0 * u
    else:
        A = np.sin(curl * u) / curl
        B = (1 - np.cos(curl * u)) / curl
    w = W * prof(shape, u)
    nloc = (-np.sin(curl * u)[..., None] * d + np.cos(curl * u)[..., None] * n)
    P = (o + side * s + L * (A[..., None] * d + B[..., None] * n)
         + (w * v)[..., None] * s + (cup * w * v ** 2)[..., None] * nloc)
    base = col if base is None else base
    m.add(grid_quads(P), grad_cols(nu, nv, base, col, tip, vein), part)


def tube_path(m, part, pts, r, col, sides=5, col2=None):
    pts = np.asarray(pts, float)
    k = len(pts)
    r = np.broadcast_to(np.asarray(r, float), (k,))
    tang = np.gradient(pts, axis=0)
    tang = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring, prev = [], None
    for i in range(k):
        tg = tang[i]
        if prev is None:
            h = np.array([1.0, 0, 0]) if abs(tg[0]) < 0.9 else np.array([0, 1.0, 0])
            nn = unit(np.cross(tg, h))
        else:
            nn = unit(prev - tg * np.dot(prev, tg))
        bb = np.cross(tg, nn)
        ring.append(pts[i] + r[i] * (np.cos(ang)[:, None] * nn + np.sin(ang)[:, None] * bb))
        prev = nn
    ring = np.array(ring)
    ring = np.concatenate([ring, ring[:, :1]], axis=1)
    q = grid_quads(ring)
    if col2 is None:
        m.add(q, C(col), part)
    else:
        tt = np.repeat((np.arange(k - 1) + 0.5) / (k - 1), sides)[:, None]
        m.add(q, mix(C(col)[None, :], C(col2)[None, :], tt), part)


def blob(m, part, c, rad, col, nu=4, nv=6):
    c = np.asarray(c, float)
    rad = np.broadcast_to(np.asarray(rad, float), (3,))
    th = np.linspace(0, np.pi, nu)[:, None]
    ph = np.linspace(0, 2 * np.pi, nv + 1)[None, :]
    P = np.stack([np.sin(th) * np.cos(ph) * rad[0] + 0 * ph,
                  np.sin(th) * np.sin(ph) * rad[1] + 0 * ph,
                  np.cos(th) * rad[2] + 0 * ph], axis=-1) + c
    m.add(grid_quads(P), C(col), part)


# ---------------------------------------------------------------- stems
def stem_path(p0, p1, bend=0.0, n=12, perp=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, n)[:, None]
    pts = p0 + (p1 - p0) * t
    if bend:
        d = unit(p1 - p0)
        pp = perp if perp is not None else frame_from(d)[0]
        pts = pts + bend * np.linalg.norm(p1 - p0) * np.sin(np.pi * t) * pp
    return pts


# --------------------------------------------------------------- flowers
def _det(sc, base=6):
    return max(3, int(round(base * min(1.0, 0.45 + sc * 1.2))))


def flower_open(m, o, a, f, sc, bl, rng, rot_az=0.0):
    a = unit(a)
    e1, e2 = frame_from(a)
    if rot_az:
        e1, e2 = rot(e1, a, rot_az), rot(e2, a, rot_az)
    pl = f.get('L', 0.45) * sc
    wr = f.get('wr', 0.8)
    n = int(f.get('n', 5))
    cupdeg = f.get('cup', 25)
    elev = np.radians(cupdeg + (1 - bl) * (82 - cupdeg))
    nu = _det(sc, 6)
    nv = _det(sc, 5)
    shape = f.get('shape', 'obovate')
    pcol = f.get('col', 'white')
    # sepals (showy if sL given)
    ns = int(f.get('ns', 5))
    if ns:
        sl = f.get('sL', 0.42 * f.get('L', 0.45)) * sc
        swr = f.get('swr', 0.35)
        showy = 'sL' in f
        selev = np.radians((cupdeg if showy else cupdeg + 20) + (1 - bl) * 60)
        off = 0.0 if showy and n == 0 else np.pi / max(ns, 1)
        for k in range(ns):
            ph = 2 * np.pi * k / ns + off
            r = np.cos(ph) * e1 + np.sin(ph) * e2
            d = np.cos(selev) * r + np.sin(selev) * a
            nn = -np.sin(selev) * r + np.cos(selev) * a
            petal(m, 'sepals', o, d, nn, sl, 0.5 * swr * sl, f.get('sshape', 'lanceolate'),
                  curl=f.get('scurl', -0.2), cup=0.25, col=f.get('scol', 'green'),
                  base=f.get('sbase'), tip=f.get('stip'), nu=nu, nv=nv)
    if f.get('ctube'):
        Lc, rc = f['ctube']
        tube_path(m, 'sepals', [o - a * Lc * sc, o - a * Lc * 0.5 * sc, o + a * 0.03 * sc],
                  np.array([rc * 0.8, rc, rc * 1.1]) * sc, f.get('scol', 'green'), sides=6, col2=f.get('ctcol2'))
    # petals
    for k in range(n):
        ph = 2 * np.pi * k / max(n, 1) + (0.3 if n % 2 == 0 else 0.0)
        r = np.cos(ph) * e1 + np.sin(ph) * e2
        d = np.cos(elev) * r + np.sin(elev) * a
        nn = -np.sin(elev) * r + np.cos(elev) * a
        sz = 1.0
        if f.get('une') and k % 2 == 0:
            sz = 1 + f['une']
        petal(m, 'petals', o + a * 0.01, d, nn, pl * sz, 0.5 * wr * pl * sz,
              shape, curl=f.get('curl', 0.0), cup=f.get('pcup', 0.25),
              notch=f.get('notch', 0.0), tooth=f.get('tooth', 0),
              col=pcol, base=f.get('base'), tip=f.get('tip'), vein=f.get('vein'),
              nu=nu, nv=nv)
        # spur behind each petal (columbine)
        if f.get('spur'):
            sp = f['spur'] * sc
            pts = []
            for tt in np.linspace(0, 1, 6):
                pts.append(o - a * (0.15 * sp + tt * sp * 0.9) + r * (0.12 * pl + 0.35 * sp * np.sin(tt * 2.2)))
            tube_path(m, 'spur', pts, np.linspace(0.05, 0.012, 6) * max(pl, 0.3) * 1.5, pcol, col2=f.get('spurcol', pcol))
    # staminodes / fan-shaped glands
    if f.get('fans'):
        for k in range(5):
            ph = 2 * np.pi * k / 5 + 0.6
            r = np.cos(ph) * e1 + np.sin(ph) * e2
            d = np.cos(elev + 0.5) * r + np.sin(elev + 0.5) * a
            nn = -np.sin(elev + 0.5) * r + np.cos(elev + 0.5) * a
            petal(m, 'stamens', o + a * 0.01, d, nn, pl * 0.38, pl * 0.30, 'round',
                  curl=0.4, tooth=7, col='cream', base='leaflight', nu=4, nv=5)
    # stamens
    ns_ = int(min(f.get('stam', 10), 30))
    stc = f.get('stcol', 'anther')
    for k in range(ns_):
        ph = 2 * np.pi * k / max(ns_, 1) + rng.uniform(-0.2, 0.2)
        r = np.cos(ph) * e1 + np.sin(ph) * e2
        rr = rng.uniform(0.12, 0.3) * pl
        h = rng.uniform(0.18, 0.32) * pl * (0.4 + 0.6 * bl)
        pts = [o + a * 0.01, o + a * h * 0.5 + r * rr * 0.5, o + a * h + r * rr]
        tube_path(m, 'stamens', pts, max(0.003, 0.012 * pl), 'cream', sides=3)
        blob(m, 'stamens', pts[-1], max(0.01, 0.045 * pl), stc, nu=3, nv=4)
    # pistil
    pc = f.get('pcol', 'leaflight')
    ps = f.get('pis', 0.09) * pl
    blob(m, 'pistil', o + a * ps * 0.8, ps, pc, nu=4, nv=6)
    if f.get('ovary'):
        tube_path(m, 'pistil', [o - a * f['ovary'] * sc, o], f.get('ovr', 0.035) * sc, 'green', sides=4)


def flower_bell(m, o, a, f, sc, bl, rng, rot_az=0.0):
    a = unit(a)
    e1, e2 = frame_from(a)
    L = f.get('L', 0.9) * sc * (0.35 + 0.65 * bl)
    R1 = f.get('R1', 0.45) * sc * (0.5 + 0.5 * bl)
    R0 = f.get('R0', 0.1) * sc
    nl = int(f.get('nl', 5))
    lobe = f.get('lobe', 0.22)
    p = f.get('p', 1.8)
    flare = f.get('flare', 0.12)
    nu, nph = 7, nl * 4 + 1
    t = np.linspace(0, 1, nu)[:, None]
    ph = np.linspace(0, 2 * np.pi, nph)[None, :]
    umax = 1 - lobe * (0.5 + 0.5 * np.cos(nl * ph))
    u = t * umax
    rad = R0 + (R1 - R0) * u ** p + flare * L * np.clip(u - 0.75, 0, 1) ** 1.2 * 4
    h = L * u
    P = (o + h[..., None] * a + (rad * np.cos(ph))[..., None] * e1
         + (rad * np.sin(ph))[..., None] * e2)
    cols = grad_cols(nu, nph, f.get('base', f.get('col', 'azure')), f.get('col', 'azure'),
                     f.get('tip'), f.get('vein'))
    m.add(grid_quads(P), cols, 'petals')
    # calyx
    ns = int(f.get('ns', 5))
    sl = f.get('sL', 0.28) * sc
    for k in range(ns):
        phk = 2 * np.pi * k / ns
        r = np.cos(phk) * e1 + np.sin(phk) * e2
        d = unit(0.35 * r + a)
        petal(m, 'sepals', o - a * 0.02, d, r, sl, 0.04 * sc * 2, 'lanceolate', col=f.get('scol', 'green'),
              nu=3, nv=3)
    if f.get('style'):
        tube_path(m, 'pistil', [o, o + a * L * f['style']], 0.012 * sc, 'cream', sides=3)
        blob(m, 'pistil', o + a * L * f['style'], 0.03 * sc, 'leaflight', nu=3, nv=4)
    if f.get('stam'):
        for k in range(int(f['stam'])):
            phk = 2 * np.pi * k / f['stam']
            r = np.cos(phk) * e1 + np.sin(phk) * e2
            tip = o + a * L * 0.78 + r * R1 * 0.5
            tube_path(m, 'stamens', [o + a * 0.02, tip], 0.008 * sc, 'cream', sides=3)
            blob(m, 'stamens', tip, 0.03 * sc, 'anther', nu=3, nv=4)


def flower_pea(m, o, a, f, sc, bl, rng, rot_az=0.0):
    """Pea-like / polygala-like flower. a = up, forward chosen by rot_az."""
    a = unit(a)
    e1, e2 = frame_from(a)
    fw = np.cos(rot_az) * e1 + np.sin(rot_az) * e2
    sd = np.cross(a, fw)
    L = f.get('L', 0.6) * sc * (0.5 + 0.5 * bl)
    nu, nv = _det(sc, 6), _det(sc, 5)
    # calyx
    blob(m, 'sepals', o + fw * 0.05 * L, [0.16 * L, 0.16 * L, 0.22 * L], f.get('scol', 'green'), nu=3, nv=6)
    wsz = f.get('wsz', 0.85)
    # wings (wing-sepals in Polygala)
    wc = f.get('wcol', f.get('col', 'violet'))
    wpart = 'sepals' if f.get('wingsepals') else 'petals'
    for sg in (-1, 1):
        petal(m, wpart, o + sd * sg * 0.1 * L, unit(fw + 0.35 * a), a, L * wsz, 0.4 * L * wsz * f.get('wwr', 0.7),
              f.get('wshape', 'obovate'), curl=0.2, cup=0.35, col=wc, base=f.get('wbase'), nu=nu, nv=nv)
    # keel
    for sg in (-1, 1):
        petal(m, 'petals', o + sd * sg * 0.04 * L - a * 0.03 * L, unit(fw - 0.12 * a), a, L * 0.75,
              0.20 * L, 'lanceolate', curl=0.7, cup=0.3, col=f.get('kcol', f.get('col', 'violet')),
              tip=f.get('ktip'), nu=nu, nv=4)
    # standard
    if f.get('std', 1.0) > 0:
        petal(m, 'petals', o + fw * 0.02 * L, unit(0.18 * fw + a), fw, L * f.get('std', 1.0) * 1.05,
              0.42 * L * f.get('swr', 1.0), f.get('sshape', 'obovate'), curl=-0.55, cup=0.3, notch=0.15,
              col=f.get('col', 'violet'), base=f.get('stbase'), tip=f.get('sttip'), vein=f.get('vein'),
              nu=nu, nv=nv)
    if f.get('crest'):
        petal(m, 'petals', o + fw * 0.3 * L, unit(fw + 0.4 * a), a, L * 0.3, 0.12 * L, 'round', tooth=9,
              col='cream', nu=3, nv=5)


def flower_viola(m, o, a, f, sc, bl, rng, rot_az=0.0):
    a = unit(a)
    e1, e2 = frame_from(a)
    fw = np.cos(rot_az) * e1 + np.sin(rot_az) * e2
    sd = np.cross(a, fw)
    L = f.get('L', 0.45) * sc * (0.5 + 0.5 * bl)
    nu, nv = _det(sc, 6), _det(sc, 5)
    col, vein = f.get('col', 'yellow'), f.get('vein')
    blob(m, 'sepals', o - fw * 0.02 * L, [0.12 * L, 0.12 * L, 0.12 * L], 'green', nu=3, nv=5)
    for sg in (-1, 1):   # upper
        petal(m, 'petals', o, unit(fw * 0.45 + a * 0.8 + sd * sg * 0.35), fw, L, 0.34 * L, 'obovate',
              curl=-0.3, cup=0.2, col=col, vein=vein, nu=nu, nv=nv)
    for sg in (-1, 1):   # lateral
        petal(m, 'petals', o, unit(fw + sd * sg * 0.9), a, L * 0.95, 0.30 * L, 'obovate',
              curl=0.1, cup=0.2, col=col, vein=vein, nu=nu, nv=nv)
    petal(m, 'petals', o, unit(fw - 0.5 * a), a, L * 1.05, 0.40 * L, 'obovate', curl=0.3, cup=0.3, notch=0.1,
          col=col, vein=vein, nu=nu, nv=nv)
    pts = [o, o - fw * 0.25 * L - a * 0.12 * L, o - fw * 0.55 * L - a * 0.3 * L]
    tube_path(m, 'spur', pts, [0.06 * L, 0.05 * L, 0.03 * L], col, sides=4)
    blob(m, 'pistil', o + fw * 0.15 * L, 0.07 * L, 'leaflight', nu=3, nv=4)


def add_flower(m, o, a, f, sc=1.0, bl=1.0, rng=None, rot_az=0.0):
    rng = rng or np.random.default_rng(1)
    form = f.get('form', 'open')
    fn = {'open': flower_open, 'bell': flower_bell, 'pea': flower_pea,
          'viola': flower_viola}[form]
    fn(m, np.asarray(o, float), a, f, sc, bl, rng, rot_az)


# ---------------------------------------------------------------- leaves
def leaf_at(m, o, d, n, sc, lf, part='leaves', rng=None):
    rng = rng or np.random.default_rng(3)
    o = np.asarray(o, float)
    d, n = unit(d), unit(n)
    kind = lf.get('kind', 'simple')
    L = lf.get('L', 1.0) * sc
    W = lf.get('W', 0.3) * sc
    col = lf.get('col', 'leaf')
    base = lf.get('base', 'leafdark')
    tip = lf.get('tip')
    shape = lf.get('shape', 'ovate')
    curl = lf.get('curl', -0.45)
    pet = lf.get('pet', 0.0) * sc
    nu = _det(sc, 6)
    if pet > 0:
        tube_path(m, 'stem' if part == 'leaves' else part, [o, o + d * pet * 0.5, o + (d + 0.05 * n) * pet],
                  0.012 * max(sc, 0.4) + 0.004, 'stem', sides=3)
        o = o + (d + 0.05 * n) * pet
    if kind == 'simple':
        petal(m, part, o, d, n, L, W, shape, curl=curl, cup=lf.get('cup', 0.18), tooth=lf.get('tooth', 0),
              col=col, base=base, tip=tip, vein=lf.get('vein'), nu=nu, nv=5)
    elif kind == 'tri':
        for sg, ang, sz in ((0, 0, 1.0), (-1, 0.75, 0.85), (1, -0.75, 0.85)):
            dd = rot(d, n, ang) if ang else d
            petal(m, part, o, dd, n, L * sz, W * sz, shape, curl=curl, cup=0.15, tooth=lf.get('tooth', 0),
                  col=col, base=base, tip=tip, nu=nu, nv=5)
    elif kind == 'palm':
        k = int(lf.get('k', 5))
        fan = lf.get('fan', 2.3)
        for i in range(k):
            ang = (i / max(k - 1, 1) - 0.5) * fan
            petal(m, part, o, rot(d, n, ang), n, L, W, shape, curl=curl, cup=0.15, tooth=lf.get('tooth', 0),
                  col=col, base=base, tip=tip, nu=nu, nv=5)
    elif kind == 'pinn':
        npairs = int(lf.get('np', 4))
        Lr = L
        ls = lf.get('ls', 0.28) * sc
        lw = lf.get('lw', 0.11) * sc
        pts = [o + (d * t + n * (0.1 * np.sin(np.pi * t) - 0.18 * t * t)) * Lr for t in np.linspace(0, 1, 6)]
        tube_path(m, part, pts, 0.01 * max(sc, 0.4) + 0.003, 'stem', sides=3)
        for j in range(npairs):
            tt = (j + 1) / (npairs + 1)
            p = o + (d * tt + n * (0.1 * np.sin(np.pi * tt) - 0.18 * tt * tt)) * Lr
            for sg in (-1, 1):
                dd = rot(d, n, sg * 1.15)
                petal(m, part, p, dd, n, ls, lw, shape, curl=-0.2, cup=0.2, col=col, base=base, tip=tip,
                      nu=4, nv=3)
        petal(m, part, pts[-1], d, n, ls * 1.1, lw, shape, curl=-0.2, col=col, base=base, nu=4, nv=3)
    elif kind == 'fine':
        nh = int(lf.get('nh', 18))
        for _ in range(nh):
            ang = rng.uniform(-1.0, 1.0)
            ax = rot(d, n, ang)
            side = rot(ax, np.cross(ax, n), rng.uniform(-0.35, 0.35))
            pts = [o + (side * t + n * (0.35 * np.sin(np.pi * t) - 0.5 * t * t)) * L for t in np.linspace(0, 1, 5)]
            tube_path(m, part, pts, 0.006 * max(sc, 0.5) + 0.002, col, sides=3, col2=tip)


# -------------------------------------------------------- inflorescences
def fibonacci_hemisphere(k, rng, jitter=0.0):
    out = []
    for i in range(k):
        z = 1 - (i + 0.5) / k * 0.95
        r = np.sqrt(max(0, 1 - z * z))
        ph = i * 2.399963
        out.append([r * np.cos(ph), r * np.sin(ph), z])
    return np.array(out)


def inflorescence(m, spec, top, up, g, rng):
    """Place flowers on top of the stem."""
    f = spec['fl']
    inf = spec.get('infl', {'type': 'single'})
    typ = inf.get('type', 'single')
    n = inf.get('n', 1)
    sc = inf.get('sc', 1.0) * (0.35 + 0.65 * g)
    bl = g
    up = unit(up)
    e1, e2 = frame_from(up)
    tilt = np.radians(inf.get('tilt', 0))
    taz = np.radians(inf.get('taz', 0))
    out = np.cos(taz) * e1 + np.sin(taz) * e2
    axis = unit(np.cos(tilt) * up + np.sin(tilt) * out)

    def fl_at(p, ax, s=1.0, az=0.0):
        add_flower(m, p, ax, f, sc * s, bl, rng, az)

    if typ == 'single':
        fl_at(top, axis)
    elif typ == 'pair':
        sp = inf.get('spread', 0.55) * sc
        for sg in (-1, 1):
            p = top + out * sg * sp + up * 0.1
            tube_path(m, 'stem', [top - up * 0.1, top + up * 0.1 + out * sg * sp * 0.4, p], 0.012, 'stem', sides=3)
            ax = unit(np.cos(tilt) * up + np.sin(tilt) * out * sg)
            fl_at(p, ax, 1.0, sg)
    elif typ == 'cluster':
        R = inf.get('R', 0.5) * sc
        pts = fibonacci_hemisphere(n, rng)
        for k in range(n):
            q = pts[k]
            p = top + up * (0.15 + q[2] * R * 0.9) + (q[0] * e1 + q[1] * e2) * R
            tube_path(m, 'stem', [top, top + up * 0.12 + (q[0] * e1 + q[1] * e2) * R * 0.3, p - up * 0.02],
                      0.01, 'stem', sides=3)
            ax = unit(up * 0.7 + (q[0] * e1 + q[1] * e2) * 0.7)
            fl_at(p, ax, inf.get('fs', 1.0), rng.uniform(0, 6.28))
        if inf.get('bracts'):
            bc = inf['bracts']
            nb = bc.get('n', 6)
            for k in range(nb):
                ph = 2 * np.pi * k / nb
                r = np.cos(ph) * e1 + np.sin(ph) * e2
                petal(m, 'bracts', top - up * 0.05, unit(r + 0.7 * up), r, bc.get('L', 0.6) * sc,
                      bc.get('W', 0.08) * sc, 'lanceolate', curl=-0.3, col=bc.get('col', 'brown'), nu=4, nv=3)
    elif typ in ('raceme', 'spike'):
        length = inf.get('len', 1.5)
        for k in range(n):
            tt = (k + 0.5) / n
            z = -length * (1 - tt) * sc * (0.4 + 0.6 * g)
            ph = k * 2.399963
            r = np.cos(ph) * e1 + np.sin(ph) * e2
            stem_pt = top + up * z
            ped = inf.get('ped', 0.25) * sc
            s = (1.0 - 0.45 * (1 - tt) * inf.get('taper', 0.0)) * inf.get('fs', 1.0)
            p = stem_pt + r * ped + up * ped * 0.5
            if ped > 0.02:
                tube_path(m, 'stem', [stem_pt, stem_pt + r * ped * 0.5 + up * ped * 0.3, p], 0.01, 'stem', sides=3)
            if f.get('form') in ('pea', 'viola'):
                fl_at(p, up, s, ph)
            else:
                fl_at(p, unit(0.8 * r + 0.55 * up), s, ph)
    elif typ == 'umbel':
        R = inf.get('R', 0.9) * sc
        rays = inf.get('rays', 10)
        fs = inf.get('fs', 0.35)
        for k in range(rays):
            ph = 2 * np.pi * k / rays
            r = np.cos(ph) * e1 + np.sin(ph) * e2
            p = top + r * R + up * R * 0.45
            tube_path(m, 'stem', [top, top + r * R * 0.5 + up * R * 0.4, p], 0.01, 'stem', sides=3)
            fl_at(p, unit(up + 0.2 * r), fs, ph)
        fl_at(top + up * R * 0.6, up, fs, 0.2)
        br = inf.get('bracts')
        if br:
            nb = br.get('n', 10)
            for k in range(nb):
                ph = 2 * np.pi * (k + 0.5) / nb
                r = np.cos(ph) * e1 + np.sin(ph) * e2
                petal(m, 'bracts', top - up * 0.05, unit(r + br.get('lift', 0.45) * up), r,
                      br.get('L', 1.0) * sc, br.get('W', 0.14) * sc, br.get('shape', 'lanceolate'), curl=-0.15,
                      cup=0.15, col=br.get('col', 'white'), base=br.get('base'), tip=br.get('tip'), nu=5, nv=4)
    elif typ == 'head':
        R = inf.get('R', 0.45) * sc
        pts = fibonacci_hemisphere(n, rng)
        hl = inf.get('hl', 0.35) * sc
        col = f.get('col', 'blue')
        for k in range(n):
            q = pts[k]
            dirv = unit(q[0] * e1 + q[1] * e2 + q[2] * up)
            p0 = top + dirv * R * 0.5 + up * R * 0.2
            side = unit(np.cross(dirv, e1 if abs(np.dot(dirv, e1)) < 0.9 else e2))
            pts_t = [p0 + dirv * hl * t + (-up) * hl * 0.55 * t ** 2.2 * inf.get('curve', 1.0) for t in np.linspace(0, 1, 5)]
            tube_path(m, 'petals', pts_t, np.linspace(0.03, 0.012, 5) * sc * 1.2, col, sides=4, col2=f.get('tip', col))
            blob(m, 'petals', pts_t[-1], 0.03 * sc, f.get('tip', col), nu=3, nv=4)
        blob(m, 'sepals', top + up * R * 0.1, [R * 0.55, R * 0.55, R * 0.3], 'green', nu=4, nv=8)
        br = inf.get('bracts')
        if br:
            nb = br.get('n', 6)
            for k in range(nb):
                ph = 2 * np.pi * k / nb
                r = np.cos(ph) * e1 + np.sin(ph) * e2
                petal(m, 'bracts', top - up * 0.02, unit(r + 0.5 * up), r, br.get('L', 0.5) * sc,
                      br.get('W', 0.07) * sc, 'lanceolate', curl=-0.1, col=br.get('col', 'leaf'), nu=4, nv=3)


# ------------------------------------------------------------ whole plant
def feathery_fruit(m, o, up, n, L, rng):
    e1, e2 = frame_from(up)
    for _ in range(n):
        ph = rng.uniform(0, 6.28)
        tilt = rng.uniform(0.1, 1.05)
        r = np.cos(ph) * e1 + np.sin(ph) * e2
        d = unit(np.cos(tilt) * up + np.sin(tilt) * r)
        ln = L * rng.uniform(0.7, 1.15)
        pts = [o + d * ln * t + (up * 0.15 * ln * np.sin(np.pi * t) * 0) + r * 0.12 * ln * t * t
               for t in np.linspace(0, 1, 4)]
        tube_path(m, 'fruit', pts, np.linspace(0.012, 0.004, 4), 'silver', sides=3, col2='white')
    blob(m, 'fruit', o, 0.06, 'brown', nu=3, nv=5)


def build(spec, g=1.0):
    """Return (quads, colours, parts) for a plant at growth fraction g (0..1)."""
    rng = np.random.default_rng(spec['plate'] * 7 + 1)
    m = Mesh()
    gs = smooth(g / 0.55)
    gl = smooth((g - 0.12) / 0.5)
    gf = smooth((g - 0.45) / 0.55)
    habit = spec['habit']
    H = spec['H']
    lf = spec.get('lv', {})
    lay = lf.get('lay', 'stem')
    zero = np.zeros(3)
    up = np.array([0, 0, 1.0])
    stem_col = 'wood' if habit in ('shrub', 'climber') else 'stem'
    sr = spec.get('sr', 0.035)

    def leaves_on_path(pts, nl, sc0, ph0=0.0, opposite=False, lo=0.1, hi=0.85, spec_lf=None, elev=0.6):
        spec_lf = spec_lf or lf
        for i in range(nl):
            tt = lo + (hi - lo) * (i + 0.5) / nl
            idx = min(int(tt * (len(pts) - 1)), len(pts) - 2)
            p = pts[idx]
            sz = sc0 * (1.05 - 0.55 * tt) * gl
            if sz < 0.02:
                continue
            for sg in ((0, np.pi) if opposite else (0,)):
                ph = ph0 + i * 2.399963 * (0.5 if opposite else 1) + sg
                r = np.array([np.cos(ph), np.sin(ph), 0])
                d = unit(r * np.cos(elev) + up * np.sin(elev))
                nn = unit(-r * np.sin(elev) + up * np.cos(elev))
                leaf_at(m, p, d, nn, sz, spec_lf, rng=rng)

    if habit == 'cushion':
        R = spec.get('R', 1.6)
        nt = spec.get('nt', 34)
        pts = fibonacci_hemisphere(nt, rng)
        for q in pts:
            r2 = np.array([q[0], q[1], 0.0])
            base_p = zero + np.array([q[0] * R, q[1] * R, q[2] * R * 0.5]) * (0.4 + 0.6 * gs)
            for kk in range(spec.get('nl', 4)):
                ph = kk * 1.7 + rng.uniform(0, 1)
                r = np.array([np.cos(ph), np.sin(ph), 0])
                d = unit(r * 0.45 + unit(q * np.array([1, 1, 1.3])) * 0.9)
                nn = unit(np.cross(np.cross(d, up), d) + 1e-6)
                leaf_at(m, base_p, d, nn, 0.9 * gl, lf, rng=rng)
        nf = spec.get('nf', 7)
        fpts = fibonacci_hemisphere(nf, rng)
        fh = spec.get('fh', 0.25)
        for q in fpts:
            p = np.array([q[0] * R * 0.85, q[1] * R * 0.85, q[2] * R * 0.5 + fh]) * np.array([1, 1, 1]) * (0.4 + 0.6 * gs)
            if fh > 0.3:
                tube_path(m, 'stem', [p - up * fh, p - up * 0.02], 0.015, 'stem', sides=3)
            add_flower(m, p, unit(up + 0.25 * np.array([q[0], q[1], 0])), spec['fl'], gf * 0.65 + 0.35, gf, rng,
                       rng.uniform(0, 6))
        top_c = np.array([0, 0, R * 0.5 + fh])
    elif habit == 'prostrate':
        S = spec.get('S', max(H, 4.0))
        pts = stem_path(np.array([-S / 2, 0, 0.05]), np.array([S / 2, 0.0, 0.18]), bend=0.12, n=16,
                        perp=np.array([0, 1.0, 0])) * np.array([1, 1, 1])
        pts = pts.copy()
        pts[:, :2] *= (0.3 + 0.7 * gs)
        tube_path(m, 'stem', pts, sr * 0.9, 'wood', sides=5)
        pts2 = stem_path(np.array([-S / 2, 0, 0.05]), np.array([-S / 2 + S * 0.2, 0.9, 0.15]), bend=0.1)
        pts2[:, :2] *= (0.3 + 0.7 * gs)
        tube_path(m, 'stem', pts2, sr * 0.6, 'wood', sides=4)
        leaves_on_path(pts, spec.get('nlv', 14), spec.get('lsc', 1.0), opposite=lf.get('opp', False),
                       lo=0.05, hi=0.97, elev=0.45)
        nfl = spec.get('nfl', 2)
        fh = spec.get('fh', 2.0) * gs
        for i in range(nfl):
            tt = 0.45 + 0.4 * i / max(nfl - 1, 1) if nfl > 1 else 0.7
            base_p = pts[int(tt * (len(pts) - 1))]
            lean = np.array([0.0, 0.25 * (i - 0.5), 0])
            top = base_p + up * fh + lean
            if fh > 0.06:
                tube_path(m, 'stem', stem_path(base_p, top, 0.08), sr * 0.5, 'stem', sides=4)
            inflorescence(m, spec, top, up, g, rng)
        top_c = zero
    else:
        # erect-style: erect, rosette(scape), shrub, climber
        top = np.array([0.0, 0.0, H * gs])
        lean = np.array([spec.get('lean', 0.0), 0.0, 0.0])
        bend = spec.get('bend', 0.05)
        if habit == 'climber':
            t = np.linspace(0, 1, 40)[:, None]
            pts = np.hstack([0.55 * np.sin(t * 9) * t, 0.55 * np.cos(t * 7) * t * 0.7, t * H * gs])
            top = pts[-1]
        else:
            pts = stem_path(zero, top + lean, bend=bend, n=14)
            top = pts[-1]
        if habit == 'shrub':
            tube_path(m, 'stem', pts, np.linspace(sr * 1.6, sr * 0.7, len(pts)), 'wood', sides=6)
            nbr = spec.get('nbr', 3)
            ends = []
            for b in range(nbr):
                ph = b * 2.4 + 0.4
                r = np.array([np.cos(ph), np.sin(ph), 0])
                s0 = pts[int((0.35 + 0.15 * b) * (len(pts) - 1))]
                e = s0 + r * H * 0.45 * gs + up * H * 0.25 * gs
                bp = stem_path(s0, e, 0.12, n=10)
                tube_path(m, 'stem', bp, sr * 0.55, 'wood', sides=4)
                leaves_on_path(bp, spec.get('nlb', 6), spec.get('lsc', 1.0), ph0=b, lo=0.2, hi=0.98, elev=0.5)
                ends.append((e, unit(up + 0.2 * r)))
            for e, a_ in ends[:spec.get('nfl', 2)]:
                inflorescence(m, spec, e, a_, g, rng)
            inflorescence(m, spec, top, up, g, rng)
            hp = spec.get('hip')
            if hp and gs > 0.5:
                for k in range(hp.get('n', 2)):
                    e, a_ = ends[(k + 1) % len(ends)]
                    pos = e + a_ * 0.2 + np.array([0.14 * (k + 1), 0.1 * k, -0.1])
                    tube_path(m, 'stem', [e, pos - a_ * 0.06], 0.012, 'stem', sides=3)
                    r_ = hp.get('r', 0.13)
                    blob(m, 'fruit', pos, [r_, r_, r_ * hp.get('el', 1.5)], hp.get('col', 'red'), nu=5, nv=8)
        else:
            tube_path(m, 'stem', pts, np.linspace(sr * 1.15, sr * 0.7, len(pts)), stem_col, sides=5)
            if lay in ('stem', 'both', 'opp'):
                leaves_on_path(pts, spec.get('nlv', 6), lf.get('sc', 1.0), opposite=(lay == 'opp'),
                               lo=0.12 if lay != 'both' else 0.2, hi=0.85, elev=0.55)
            if lay in ('basal', 'both'):
                nb = spec.get('nb', 8)
                for k in range(nb):
                    ph = k * 2.399963
                    r = np.array([np.cos(ph), np.sin(ph), 0])
                    e = rng.uniform(0.2, 0.55)
                    d = unit(r * np.cos(e) + up * np.sin(e))
                    nn = unit(-r * np.sin(e) + up * np.cos(e))
                    leaf_at(m, zero + up * 0.02 + r * 0.02, d, nn, lf.get('bsc', 1.0) * gl, lf.get('blf', lf), rng=rng)
            if habit == 'climber':
                pass
            inflorescence(m, spec, top, up if habit != 'climber' else unit(up + np.array([0.5, 0, 0])), g, rng)
        top_c = top
    # secondary leaf-like bracts beneath single flowers (Anemone)
    sb = spec.get('sbr')
    if sb and habit not in ('cushion', 'prostrate'):
        for k in range(sb.get('n', 3)):
            ph = 2 * np.pi * k / sb.get('n', 3)
            r = np.array([np.cos(ph), np.sin(ph), 0])
            leaf_at(m, top_c - up * 0.35 * gs, unit(r + 0.6 * up), unit(up - 0.3 * r), sb.get('sc', 1.0) * gl,
                    sb.get('lf', lf), part='bracts', rng=rng)
    fr = spec.get('fruit')
    if fr and gs > 0.5:
        base_p = np.array([fr.get('dx', 1.4), fr.get('dy', 0.4), 0.0])
        topf = base_p + up * fr.get('H', H * 0.7) * gs
        tube_path(m, 'stem', stem_path(base_p, topf, 0.06), 0.03, 'stem', sides=4)
        feathery_fruit(m, topf, up, fr.get('n', 36), fr.get('L', 0.8) * gf, rng)
    return m.arrays()
