"""speed of the five ways on the GPU with MuJoCo Warp: N worlds, 20 fingertips pressed on by springs, the settings of the OATH paper"""
import json, sys, time
import numpy as np, mujoco as mj, warp as wp, mujoco_warp as mjw
import compare as C
from shape import Body
N = int(sys.argv[1]); wp.init(); print("mujoco", mj.__version__, "mujoco_warp", getattr(mjw, "__version__", "?"), "warp", wp.__version__, wp.get_device(), flush=True)
def go(name, way, src):
    B = Body(name); P, w, _ = C.places(B); k = 20; q = B.to_scan(P[:k] + C.R * w[:k]) / 1000; u = -(w[:k] @ B.R.T); v = C.v
    b = "".join(f'<body pos="{v(x)}">' + "".join(f'<joint type="slide" axis="{a}" stiffness="400" damping="4" springref="{0.005 * z:.6g}"/>' for a, z in zip(("1 0 0", "0 1 0", "0 0 1"), y)) + f'<geom type="sphere" size="{C.R / 1000}" mass="0.02" contype="2" conaffinity="1"/></body>' for x, y in zip(q, u))
    m, n, c = C.model(name, way, src, B, b); m.geom_contype[: m.ngeom - k] = 1; m.geom_conaffinity[: m.ngeom - k] = 2; m.opt.iterations = 20; m.opt.ls_iterations = 30; d = mj.MjData(m); mj.mj_step(m, d, 60)
    wm = mjw.put_model(m); wd = mjw.put_data(m, d, nworld=N, nconmax=400, njmax=1600); 
    for _ in range(4): mjw.step(wm, wd)
    wp.synchronize(); t = time.time()
    for _ in range(60): mjw.step(wm, wd)
    wp.synchronize(); s = time.time() - t; x = wd.qpos.numpy(); return dict(shapes=n, steps_per_s=round(60 * N / s), finite=bool(np.isfinite(x).all()), off_mm=round(float(np.abs(x[0] - d.qpos).max() * 1000), 3))
for name in ("mug", "bowl"):
    for way, src in (("one convex hull", "scan"), ("CoACD, default", "scan"), ("CoACD, threshold 0.01", "scan"), ("MuJoCo sdf, depth 8", "clean mesh"), ("ours", "")):
        try: print(name, "|", way, "|", json.dumps(go(name, way, src)), flush=True)
        except Exception as e: print(name, "|", way, "| not possible:", repr(e)[:220], flush=True)
