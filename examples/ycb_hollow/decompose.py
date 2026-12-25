"""python decompose.py: the CoACD decompositions for compare.py (pip install coacd). Its defaults, only the threshold differs. 0.01 takes 3 minutes for the bowl and 11 for the mug."""
import time, numpy as np, trimesh, coacd
from shape import Body

coacd.set_log_level("error")
for name, scan in (("mug", "025_mug"), ("bowl", "024_bowl")):
    c = Body(name).mesh(n=96, m=60); c.apply_scale(0.001); c.export(f"clean_{name}.stl")                      # our clean mesh, in the object's own frame
    for f, t, o in ((f"scan/{scan}/google_16k/nontextured.stl", 0.05, f"scan_{scan}_0.05"), (f"scan/{scan}/google_16k/nontextured.stl", 0.01, f"scan_{scan}_0.01"), (f"clean_{name}.stl", 0.05, f"clean_{name}_0.05")):
        m = trimesh.load(f, force="mesh"); m.merge_vertices(); s = time.time(); p = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=t); np.savez(o, n=len(p), **{f"v{i}": q[0] for i, q in enumerate(p)}); print(o, len(p), "hulls,", sum(len(q[0]) for q in p), "corner points,", round(time.time() - s), "s", flush=True)
