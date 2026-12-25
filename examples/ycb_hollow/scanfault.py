"""python scanfault.py: how far does the public scan of the mug bulge into the hollow? Rays from the axis outwards, against the clean inner wall."""
import numpy as np, trimesh
from shape import Body
B = Body("mug"); print("height mm: inner wall of the scan stands in by (mm: mean, largest) over 72 directions")
for f in ("google_16k", "google_64k"):
    try: m = trimesh.load(f"scan/025_mug/{f}/nontextured.stl", force="mesh")
    except Exception as e: print(f, "missing", e); continue
    m.apply_scale(1000); o = []
    for h in (3, 5, 10, 15, 20, 25, 30, 35, 38, 40, 42, 45, 50, 60, 70):
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False); O = B.to_scan(np.c_[0 * a, 0 * a, 0 * a + h]); D = np.c_[np.cos(a), np.sin(a), 0 * a] @ B.R.T; p, r, _ = m.ray.intersects_location(O, D, multiple_hits=True); d = np.full(72, np.nan); q = np.linalg.norm(p - O[r], axis=1)
        for i in range(72): k = q[r == i]; d[i] = k.min() if len(k) else np.nan
        inner = np.interp(h, B.inner[B.inner[:, 0] > 38][:, 1], B.inner[B.inner[:, 0] > 38][:, 0]); o.append((h, round(float(np.nanmean(inner - d)), 1), round(float(np.nanmax(inner - d)), 1)))
    print(f, o)
