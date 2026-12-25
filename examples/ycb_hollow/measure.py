"""python measure.py [tolerance ...]: how far the collision surface is from the true one, both ways, in mm. True = the clean curves of shape.py."""
import sys, numpy as np, trimesh
from shape import Body
from ycb_hollow import shapes, TOL


def prim_sdf(S, P):
    """distance from points to the union of the shapes (exact outside, and inside a single shape)"""
    f = np.full(len(P), 1e9)
    for k, s, p, R, w in S:
        q = np.abs((P - p) @ R)
        if k == "box": d = q - np.array(s); v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        elif k == "capsule": v = np.hypot(np.hypot(q[:, 0], q[:, 1]), np.maximum(q[:, 2] - s[1], 0)) - s[0]
        else: d = np.c_[np.hypot(q[:, 0], q[:, 1]) - s[0], q[:, 2] - s[1]]; v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        f = np.minimum(f, v)
    return f


def skin(S, step=0.35, seed=0, ball=1.0):
    """points on the outside of the union of the shapes that a ball of 2 mm can touch, about one per step x step"""
    r = np.random.default_rng(seed); out = []
    for k, s, p, R, w in S:
        if k == "box": m = trimesh.creation.box(extents=2 * np.array(s))
        elif k == "capsule": m = trimesh.creation.capsule(height=2 * s[1], radius=s[0], count=[24, 24]); m.apply_translation([0, 0, -m.bounds.mean(0)[2]])
        else: m = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=96)
        n = int(m.area / step ** 2) + 8; q, f = trimesh.sample.sample_surface(m, n, seed=int(r.integers(1 << 30))); out.append(np.c_[q @ R.T + p, m.face_normals[f] @ R.T])
    P = np.concatenate(out); P = P[prim_sdf(S, P[:, :3]) > -0.02]; return P[prim_sdf(S, P[:, :3] + ball * P[:, 3:]) > ball - 0.03, :3]


def measure(name, tol=TOL):
    B = Body(name); S, path = shapes(B, tol); P = skin(S); d = B.sdf(P); m = B.mesh(); Q, _ = trimesh.sample.sample_surface(m, 60000, seed=1); e = prim_sdf(S, Q); a = np.abs(d)
    return dict(name=name, tolerance=tol, shapes=len(S), collision_to_true=dict(mean=round(float(a.mean()), 3), p95=round(float(np.percentile(a, 95)), 3), sticks_out=round(float(d.max()), 3), lies_inside=round(float(-d.min()), 3)), true_to_collision=dict(mean=round(float(np.abs(e).mean()), 3), uncovered=round(float(e.max()), 3))), (P, d, B, path)


if __name__ == "__main__":
    for t in [float(x) for x in sys.argv[1:]] or [TOL]:
        for n in ("mug", "bowl"):
            r, (P, d, B, path) = measure(n, t); print(r); reg = B.region(P); print("   by part, worst out / in:", {w: (round(float(d[reg == i].max()), 2), round(float(-d[reg == i].min()), 2)) for i, w in enumerate(("outside", "inside", "rim", "handle")) if (reg == i).any()})
            for i in np.argsort(-np.abs(d))[:1]: print("   worst at", np.round(P[i], 1), "r", round(float(np.hypot(*P[i][:2])), 1), "error", round(float(d[i]), 2))
