"""Flora of the Alps -- 3D animated, narrated plant viewer.

  python main.py --list
  python main.py --plate 31                 # one plant
  python main.py --all                      # all 58 plants
  python main.py --plate 31 --tts gtts      # choose a voice engine
  python main.py --plate 31 --fast          # 640x360 preview
"""
import argparse
import os
import shutil
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plants_data import PLANTS, by_plate
from geometry import build
from render import Scene, overlay, ease
import narrate


def make_tags(spec):
    return [s[2] if len(s) > 2 else s[0].upper() for s in spec['segs']]


def render_plant(spec, out_path, backend, W=1280, H=720, fps=24, ss=2, work_root='work', max_seconds=None):
    work = os.path.join(work_root, f"plate{spec['plate']:02d}")
    os.makedirs(work, exist_ok=True)
    segs = [(s[0], s[1]) for s in spec['segs']]
    tags = make_tags(spec)
    wav, times, T = narrate.build_track([s[1] for s in segs], work, backend)
    if max_seconds:
        T = min(T, max_seconds)
    scene = Scene(spec, W, H, ss)
    nF = int(T * fps) + fps // 2
    starts = [a for a, _ in times]
    ends = [b for _, b in times]
    tmp_video = os.path.join(work, 'silent.mp4')
    ff = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
         '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
         '-profile:v', 'main', '-level', '4.0', '-pix_fmt', 'yuv420p', tmp_video], stdin=subprocess.PIPE)
    geom_cache = {}
    grow_T = min(5.0, max(3.0, ends[0]))
    TR = 0.9
    az0 = np.radians(-60)
    cams = [scene.cam_params(s[0]) for s in segs]
    for fi in range(nF):
        t = fi / fps
        idx = 0
        for i, a in enumerate(starts):
            if t >= a:
                idx = i
        a, b = starts[idx], ends[idx]
        prog = (t - a) / max(b - a, 1e-6)
        # growth
        g = float(np.clip(t / grow_T, 0, 1))
        gk = round(g * 40) / 40
        if gk not in geom_cache:
            geom_cache = {k: v for k, v in geom_cache.items() if k == 1.0}
            geom_cache[gk] = build(spec, gk) if gk < 1 else scene.final
        geom = geom_cache[gk]
        # camera: blend previous -> current focus
        k = ease(min(1.0, (t - a) / TR)) if idx > 0 else 1.0
        c1, c0 = cams[idx], cams[max(idx - 1, 0)]
        tgt = c0[0] * (1 - k) + c1[0] * k
        dist = c0[1] * (1 - k) + c1[1] * k
        el = c0[2] * (1 - k) + c1[2] * k
        if t < grow_T:       # pull back a little while it grows
            dist *= 1 + 0.15 * (1 - ease(t / grow_T))
        az = az0 + 0.20 * t
        cam = (tgt, dist, az, el)
        focus = segs[idx][0]
        _, _, ids = scene.focus_info(focus)
        fa = ease(min(1.0, (t - a) / 0.7)) * (1 - ease(np.clip((t - (b - 0.3)) / 0.3, 0, 1)))
        if ids is None or g < 0.6:
            fa = 0.0
        frame = scene.render(geom, cam, ids, fa, t)
        anc = scene.anchor(focus, cam) if ids is not None else None
        frame = overlay(frame, spec, segs, idx, prog, min(t, T), T, tags, anc, fa, W, H)
        try:
            ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            break
    ff.stdin.close()
    ff.wait()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp_video, '-i', wav, '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-ac', '2',
                    '-movflags', '+faststart', '-shortest', out_path], check=True)
    return out_path, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tts', default='auto', choices=['auto', 'pyttsx3', 'gtts', 'edge', 'espeak', 'none'])
    ap.add_argument('--fast', action='store_true', help='640x360 preview')
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--out', default='out')
    ap.add_argument('--seconds', type=float, default=None, help='truncate (testing)')
    a = ap.parse_args()
    if a.list:
        for p in PLANTS:
            print(f"{p['plate']:>2}  {p['latin']:<36} {p['family']}")
        return
    plates = [p['plate'] for p in PLANTS] if a.all else (a.plate or [31])
    os.makedirs(a.out, exist_ok=True)
    backend = narrate.pick_backend(a.tts)
    print('TTS backend:', backend.name, '(none = silent, captions only)' if backend.name == 'none' else '')
    W, H, ss = (640, 360, 2) if a.fast else (1280, 720, 2)
    for n in plates:
        sp = by_plate(n)
        name = os.path.join(a.out, f"plate{n:02d}_{sp['id']}.mp4")
        _, T = render_plant(sp, name, backend, W, H, a.fps, ss, max_seconds=a.seconds)
        print(f'plate {n} -> {name} ({T:.1f}s)')


if __name__ == '__main__':
    main()
