"""python compare.py: when does MuJoCo report a touch? The same 1,000 places on the mug and on the bowl, seven ways to make the collision shape.
A fingertip (a ball 16 mm wide) is brought to each place from outside the material, at contact margin 0. Truth: the clean curves of shape.py; places where they and the scan disagree are few, and check_scan() lets the scan itself judge.
Needs scan/ (bash fetch.sh) and the decompositions (python decompose.py). Writes compare.json."""
import json, time
import numpy as np, mujoco as mj, trimesh
from shape import Body
from ycb_hollow import shapes, place, quat, TOL

R, N = 8.0, 1000
SCAN = dict(mug="025_mug", bowl="024_bowl"); PART = ("outside", "inside", "rim", "handle"); v = lambda x: " ".join("%.7g" % q for q in x)
WAYS = [("one convex hull", "scan"), ("CoACD, default", "scan"), ("CoACD, threshold 0.01", "scan"), ("CoACD, default", "clean mesh"), ("MuJoCo sdf, default", "scan"), ("MuJoCo sdf, depth 8", "clean mesh"), ("ours", "")]


def geoms(name, way, src, B):
    """(assets, geoms) as MJCF text in the frame of the scan, how many shapes and corner points"""
    f = f"scan/{SCAN[name]}/google_16k/nontextured.stl" if src == "scan" else f"clean_{name}.stl"; frame = "" if src != "clean mesh" else f' pos="{v(B.o / 1000)}" quat="{v(quat(B.R))}"'
    if way == "one convex hull": return f'<mesh name="m" file="{f}"/>', '<geom type="mesh" mesh="m"/>', 1, len(trimesh.load(f, force="mesh").convex_hull.vertices)
    if "sdf" in way: return f'<mesh name="m" file="{f}"/>', f'<geom type="sdf" mesh="m"{frame}/>', 1, 0
    if way == "ours": G, _ = place(B, shapes(B, TOL)[0], "scan"); return "", "".join(f'<geom type="{k}" size="{v(s)}" pos="{v(p)}" quat="{v(quat(M))}"/>' for k, s, p, M, _ in G), len(G), 8 * sum(g[0] == "box" for g in G)
    d = np.load(f"scan_{SCAN[name]}_{'0.01' if '0.01' in way else '0.05'}.npz" if src == "scan" else f"clean_{name}_0.05.npz"); n = int(d["n"])
    return "".join(f'<mesh name="m{i}" vertex="{v(d[f"v{i}"].ravel())}"/>' for i in range(n)), "".join(f'<geom type="mesh" mesh="m{i}"{frame}/>' for i in range(n)), n, int(sum(len(d[f"v{i}"]) for i in range(n)))


def places(B, n=N, seed=5):
    """random places on the true surface that the ball can really touch: point, direction out of the material, part of the object"""
    m = B.mesh(); P, f = trimesh.sample.sample_surface(m, 14 * n, seed=seed); d = m.face_normals[f]; e = 0.05; w = np.stack([B.sdf(P + e * np.eye(3)[k]) - B.sdf(P - e * np.eye(3)[k]) for k in range(3)], 1); w /= np.linalg.norm(w, axis=1)[:, None]; ok = (w * d).sum(1) > 0.9
    for g in (0.0, 1.0, 2.0, 3.0, 5.0): ok &= np.abs(B.sdf(P + (R + g) * w) - (R + g)) < 0.08                       # up to 5 mm away this place stays the nearest one
    P, w = P[ok], w[ok]; assert len(P) >= n, len(P); return P[:n], w[:n], B.region(P[:n])


BALL = f'<body><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><geom type="sphere" size="{R / 1000}" mass="0.02"/></body>'


def model(name, way, src, B, extra=BALL):
    a, g, n, c = geoms(name, way, src, B); x = f'<mujoco><option timestep="0.008333" integrator="implicitfast" cone="elliptic" impratio="10"><flag gravity="disable"/></option><size memory="400M"/><default><geom condim="4" solref="0.015 1" solimp="0.85 0.85 0.001 0.5 2" margin="0"/></default><asset>{a}</asset><worldbody>{g}{extra}</worldbody></mujoco>'
    if "depth 8" in way: s = mj.MjSpec.from_string(x); s.meshes[0].octree_maxdepth = 8; return s.compile(), n, c
    return mj.MjModel.from_xml_string(x), n, c


def touches(m, B, P, w, g):
    """does the detector report a contact when the ball's skin is g mm from the true surface?"""
    d = mj.MjData(m); q = B.to_scan(P + (R + g) * w) / 1000; h = np.zeros(len(q), bool)
    for i, x in enumerate(q): d.qpos[:] = x; mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_collision(m, d); h[i] = d.ncon > 0
    return h


def check_scan(name, B, P, w, h):
    """at the false touches 1 mm away: how far is the ball from the scan itself? (mm: mean, smallest)"""
    m = trimesh.load(f"scan/{SCAN[name]}/google_16k/nontextured.stl", force="mesh"); m.apply_scale(1000); _, d, _ = trimesh.proximity.closest_point(m, B.to_scan(P[h] + (R + 1) * w[h])); return round(float(d.mean() - R), 2), round(float(d.min() - R), 2)


def speed(name, way, src, B, P, w, k=20):
    """20 fingertips, each pulled onto its place by a spring of 2 N: simulation steps per second on one core"""
    q = B.to_scan(P[:k] + R * w[:k]) / 1000; u = -(w[:k] @ B.R.T); b = "".join(f'<body pos="{v(x)}">' + "".join(f'<joint type="slide" axis="{a}" stiffness="400" damping="4" springref="{0.005 * z:.6g}"/>' for a, z in zip(("1 0 0", "0 1 0", "0 0 1"), y)) + f'<geom type="sphere" size="{R / 1000}" mass="0.02" contype="2" conaffinity="1"/></body>' for x, y in zip(q, u))
    m, _, _ = model(name, way, src, B, b); m.geom_contype[: m.ngeom - k] = 1; m.geom_conaffinity[: m.ngeom - k] = 2; d = mj.MjData(m); mj.mj_step(m, d, 60); r = []
    for _ in range(3): t = time.time(); mj.mj_step(m, d, 300); r.append(300 / (time.time() - t))
    return round(max(r))


def main():
    out = {}; grid = np.round(np.arange(-2, 5.01, 0.1), 1)
    for name in ("mug", "bowl"):
        B = Body(name); P, w, reg = places(B); fault = (reg == 1) & (P[:, 2] > 4) & (P[:, 2] < 41) & (np.hypot(P[:, 0], P[:, 1]) > 15) if name == "mug" else np.zeros(len(P), bool)
        out[name] = dict(places={x: int((reg == i).sum()) for i, x in enumerate(PART)}, in_the_scan_fault=int(fault.sum()), ways=[])
        for way, src in WAYS:
            try: m, n, c = model(name, way, src, B)
            except Exception as e: print(name, way, src, "does not load:", str(e)[:200], flush=True); continue
            H = np.array([touches(m, B, P, w, g) for g in grid]); at = lambda g: H[int(np.argmin(abs(grid - g)))]; b = np.where(H.any(0), grid[len(grid) - 1 - np.argmax(H[::-1], axis=0)], -2.0); a = np.abs(b); far = at(1.0)
            row = dict(way=way, made_from=src, shapes=n, corner_points=c, false_1mm_away=int(at(1.0).sum()), false_half_mm_away=int(at(0.5).sum()), missed_half_mm_deep=int((~at(-0.5)).sum()), missed_1mm_deep=int((~at(-1.0)).sum()), begins_mm=dict(mean=round(float(a.mean()), 2), p95=round(float(np.percentile(a, 95)), 2), worst_early=round(float(b.max()), 1), worst_late=round(float(b.min()), 1)),
                       false_1mm_by_part={x: f"{int((far & (reg == i)).sum())}/{int((reg == i).sum())}" for i, x in enumerate(PART) if (reg == i).any()}, false_1mm_outside_the_scan_fault=f"{int((far & ~fault).sum())}/{int((~fault).sum())}", steps_per_s=speed(name, way, src, B, P, w))
            if far.any() and src == "scan": row["false_ones_distance_to_the_scan_mm"] = check_scan(name, B, P, w, far & ~fault)
            out[name]["ways"].append(row); print(name, "|", way, "|", src, json.dumps(row), flush=True); json.dump(out, open("compare.json", "w"), indent=1)


if __name__ == "__main__": main()
