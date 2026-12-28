"""Export every plant as a real 3D model file (GLB, PLY, OBJ).

    python export_models.py            # all 58  ->  models/plateNN_<id>.{glb,ply,obj}
    python export_models.py --plate 31

Units: metres (1 book-inch = 0.0254 m), +Y up in GLB (the scene itself is Z-up).
Colours are per-face; GLB/PLY/OBJ keep them (GLB as COLOR_0, OBJ as 'v x y z r g b').
"""
import json
import os
import struct
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'models')
SC = 0.0254


def mesh_arrays(spec, g=1.0):
    """-> (V (n,3) float32, F (m,3) int, face_rgb (m,3) 0..1, face_part (m,))"""
    from geometry import build
    q, c, p = build(spec, g)
    n = len(q)
    V = q.reshape(-1, 3).astype(np.float64)
    base = np.arange(n) * 4
    F = np.concatenate([np.stack([base, base + 1, base + 2], 1),
                        np.stack([base, base + 2, base + 3], 1)])
    rgb = np.concatenate([c, c])
    part = np.concatenate([p, p])
    return V, F, np.clip(rgb, 0, 1), part


def _normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nr = np.cross(b - a, c - a)
    return nr / (np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12)


def write_glb(path, spec):
    V, F, rgb, _ = mesh_arrays(spec)
    V = V * SC
    V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)          # Z-up -> Y-up
    nf = _normals(V, F)
    # one vertex per (face corner) so colours/normals are flat
    P = V[F].reshape(-1, 3).astype(np.float32)
    N = np.repeat(nf, 3, axis=0).astype(np.float32)
    lin = (rgb ** 2.2).astype(np.float32)                   # sRGB -> linear
    Cc = np.repeat(lin, 3, axis=0)
    I = np.arange(len(P), dtype=np.uint32)
    parts = [I.tobytes(), P.tobytes(), N.tobytes(), Cc.tobytes()]
    offs, o = [], 0
    for b in parts:
        offs.append(o)
        o += len(b)
    binb = b''.join(parts)
    js = {
        'asset': {'version': '2.0', 'generator': 'flora3d'},
        'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'name': spec['latin']}],
        'meshes': [{'name': spec['latin'], 'primitives': [{
            'attributes': {'POSITION': 1, 'NORMAL': 2, 'COLOR_0': 3}, 'indices': 0, 'material': 0}]}],
        'materials': [{'name': 'plant', 'doubleSided': True, 'pbrMetallicRoughness': {
            'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0.0, 'roughnessFactor': 0.85}}],
        'buffers': [{'byteLength': len(binb)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': offs[0], 'byteLength': len(parts[0]), 'target': 34963},
            {'buffer': 0, 'byteOffset': offs[1], 'byteLength': len(parts[1]), 'target': 34962},
            {'buffer': 0, 'byteOffset': offs[2], 'byteLength': len(parts[2]), 'target': 34962},
            {'buffer': 0, 'byteOffset': offs[3], 'byteLength': len(parts[3]), 'target': 34962}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5125, 'count': int(len(I)), 'type': 'SCALAR',
             'min': [0], 'max': [int(len(I) - 1)]},
            {'bufferView': 1, 'componentType': 5126, 'count': int(len(P)), 'type': 'VEC3',
             'min': P.min(0).tolist(), 'max': P.max(0).tolist()},
            {'bufferView': 2, 'componentType': 5126, 'count': int(len(N)), 'type': 'VEC3'},
            {'bufferView': 3, 'componentType': 5126, 'count': int(len(Cc)), 'type': 'VEC3'}],
    }
    jb = json.dumps(js, separators=(',', ':')).encode()
    jb += b' ' * (-len(jb) % 4)
    binb += b'\0' * (-len(binb) % 4)
    total = 12 + 8 + len(jb) + 8 + len(binb)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(jb), 0x4E4F534A) + jb)
        f.write(struct.pack('<II', len(binb), 0x004E4942) + binb)
    return len(F)


def write_ply(path, spec):
    V, F, rgb, _ = mesh_arrays(spec)
    V = V * SC
    col = (rgb * 255).astype(np.uint8)
    with open(path, 'w') as f:
        f.write(f"ply\nformat ascii 1.0\ncomment {spec['latin']} (Flora of the Alps, plate {spec['plate']})\n"
                f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(F)}\nproperty list uchar int vertex_indices\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f, V, fmt='%.5f')
        for tri, c in zip(F, col):
            f.write(f'3 {tri[0]} {tri[1]} {tri[2]} {c[0]} {c[1]} {c[2]}\n')


def write_obj(path, spec):
    V, F, rgb, _ = mesh_arrays(spec)
    V = V * SC
    # vertex colour = colour of the first face using it (quads share it anyway)
    vc = np.zeros((len(V), 3))
    vc[F[:, 0]] = rgb
    vc[F[:, 1]] = rgb
    vc[F[:, 2]] = rgb
    with open(path, 'w') as f:
        f.write(f"# {spec['latin']} - Flora of the Alps plate {spec['plate']} (Z up, metres)\n")
        np.savetxt(f, np.hstack([V, vc]), fmt='v %.5f %.5f %.5f %.4f %.4f %.4f')
        for tri in F + 1:
            f.write(f'f {tri[0]} {tri[1]} {tri[2]}\n')


def model_paths(spec):
    stem = os.path.join(MODELS, f"plate{spec['plate']:02d}_{spec['id']}")
    return {ext: f'{stem}.{ext}' for ext in ('glb', 'ply', 'obj')}


def export_plant(spec, force=False):
    paths = model_paths(spec)
    if not force and all(os.path.exists(p) for p in paths.values()):
        return paths
    os.makedirs(MODELS, exist_ok=True)
    ntri = write_glb(paths['glb'], spec)
    write_ply(paths['ply'], spec)
    write_obj(paths['obj'], spec)
    return paths


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    from plants_data import PLANTS, by_plate
    sel = []
    if '--plate' in sys.argv:
        sel = [by_plate(int(x)) for x in sys.argv[sys.argv.index('--plate') + 1:]]
    for sp in (sel or PLANTS):
        pth = export_plant(sp, force=True)
        print(f"plate {sp['plate']:>2} {sp['latin']:<34} {os.path.getsize(pth['glb']) / 1024:7.0f} KB glb")
