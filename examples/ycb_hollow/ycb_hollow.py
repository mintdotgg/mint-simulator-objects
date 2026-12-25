"""python ycb_hollow.py [tolerance in mm]: collision shapes for the YCB mug (025) and bowl (024) that are really hollow, made of boxes, capsules and one cylinder.
Writes mug.xml and bowl.xml (MuJoCo), mug.usda and bowl.usda (OpenUSD) and the clean meshes to look at. Everything is in the frame of the public YCB scans; FRAME=dexycb gives the frame of DexYCB and YCB-Video.
How it works: the wall is followed from the middle of the floor to the rim. For every stretch the flat tile is found that is equally far from the true surface on both sides; a search then picks
the stretches and the number of tiles around, so that the whole object needs as few shapes as possible without leaving the tolerance."""
import json, math, os, sys
import numpy as np
from shape import Body

TOL = 0.5                       # mm, how far the collision surface may be from the true one, by design (measure.py measures it afterwards)
AROUND = range(8, 41, 2)        # tiles in one ring
HANDLE_FILL = 0.5               # sheet metal in the handle against a full bar: web 1.3 mm, sides 2.6 mm in the scan
# contact settings of the objects in Multiply Labs' OATH paper (arXiv 2610.14379, table I); friction is ours
CONTACT = dict(condim="4", solref="0.015 1", solimp="0.85 0.85 0.001 0.5 2", friction="0.6 0.005 0.0001", margin="0")
g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def faces(B, i, j):
    """Best flat tile for the wall between two places of the middle line: start, direction, into the hollow, levels of both faces, how much each face bends, largest radius."""
    k = np.linspace(i, j, 41).astype(int); a, b = B.mid[i], B.mid[j]; d = b - a; L = np.linalg.norm(d); d = d / L; n = np.array([-d[1], d[0]]); o, q = (B.outer[k] - a) @ n, (B.inner[k] - a) @ n
    return a, d, n, L, o, q, B.outer[k, 0], B.inner[k, 0]


def fit_ring(B, i, j, N):
    """levels of the tile's two faces, and the largest distance from the true surface"""
    a, d, n, L, o, q, ro, ri = faces(B, i, j); h = math.pi / N; rm = max(ro.max(), ri.max()); s = lambda r: abs(n[0]) * (rm * math.tan(h)) ** 2 / (2 * np.maximum(r, 1.0))      # at the edge of a tile the round wall has turned away by this much, towards the axis
    sg = np.sign(n[0]) if abs(n[0]) > 1e-9 else 0.0                                   # n points into the hollow: towards the axis on the wall, so the true surface moves by +s there
    lo = np.r_[o, o - sg * s(ro)]; li = np.r_[q, q - sg * s(ri)]; mo, mi = (lo.max() + lo.min()) / 2, (li.max() + li.min()) / 2; e = max(lo.max() - lo.min(), li.max() - li.min()) / 2
    x = np.array([-0.15, L + 0.15]); w = rm * math.tan(h); q = np.concatenate([a + d * x[:, None] + n * l for l in (mo, mi)]); return mo, mi, e, np.c_[np.hypot(q[:, 0], w), q[:, 1]]      # the corners of the tile: radius and height


def corner(B, q):
    """how far the worst corner stands out of the true body"""
    _, i = B.tree.query(q); return float((np.linalg.norm(q - B.poly[i], axis=1) * np.sign(((q - B.poly[i]) * B.pn[i]).sum(1))).max())


def search(B, tol):
    """fewest tiles: a shortest path over places on the middle line"""
    end = int(np.searchsorted(B.u, B.L - 0.75 * B.t[-1] / 2)); K = np.unique(np.linspace(0, end, 110).astype(int)); best = {0: (0, None, None)}; out = {}
    for b in range(1, len(K)):
        c = None
        for a in range(b):
            if a not in best: continue
            if a == 0:                                                               # the middle of the floor: one flat cylinder
                k = np.arange(0, K[b] + 1, 5); o, q = B.outer[k, 1], B.inner[k, 1]; e = max(o.max() - o.min(), q.max() - q.min()) / 2; n = 1 if e <= tol and B.mid[K[b], 0] > 6 else None
            else:
                n = None
                for N in AROUND:
                    if c and best[a][0] + N >= c[0]: break
                    mo, mi, e, q = fit_ring(B, K[a], K[b], N)
                    if e <= tol and mi - mo > 0.5 and corner(B, q) <= tol: n = N; break
            if n is not None and (c is None or best[a][0] + n < c[0]): c = (best[a][0] + n, a, n)
        if c: best[b] = c
    assert len(K) - 1 in best, f"no tiling within {tol} mm"; p, b = [], len(K) - 1
    while b: n, a, N = best[b]; p.append((K[a], K[b], N)); b = a
    return p[::-1]


def shapes(B, tol=TOL):
    """list of (kind, half sizes, position, rotation), in mm, local frame"""
    S, path = [], search(B, tol)
    for m, (i, j, N) in enumerate(path):
        if i == 0: k = np.arange(0, j + 1); lo, li = (B.outer[k, 1].max() + B.outer[k, 1].min()) / 2, (B.inner[k, 1].max() + B.inner[k, 1].min()) / 2; S.append(("cylinder", (B.mid[j, 0] + 0.3, (li - lo) / 2), np.array([0, 0, (lo + li) / 2]), np.eye(3), "floor")); continue
        a, d, n, L, *_ , ro, ri = faces(B, i, j); mo, mi, e, _ = fit_ring(B, i, j, N); T = mi - mo; h = math.pi / N; rm = max(ro.max(), ri.max())
        bend = lambda x: 0.5 * T * math.tan(min(abs(x), 1.2) / 2) + 0.12               # tiles reach into each other at a bend, so that no crack stays open
        ang = lambda p: math.atan2(*(B.mid[p[1]] - B.mid[p[0]])[::-1]); me = ang((i, j)); e0 = bend(me - ang(path[m - 1])) if m else 0.12; e1 = bend(me - ang(path[m + 1])) if m + 1 < len(path) else 0.3
        c = a + d * ((L + e1 - e0) / 2) + n * (mo + mi) / 2; R0 = np.array([[d[0], 0, n[0]], [0, 1, 0], [d[1], 0, n[1]]]); size = ((L + e0 + e1) / 2, rm * math.tan(h) + 0.05, T / 2)
        for t in range(N): z = 2 * h * (t + 0.5 * (m % 2)); Z = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]]); S.append(("box", size, Z @ np.array([c[0], 0, c[1]]), Z @ R0, "wall"))
    # the rolled end of the rim: a ring of capsules
    r, z = B.mid[-1]; R = B.t[-1] / 2; N = next(N for N in range(12, 60, 2) if r * (1 / math.cos(math.pi / N) - 1) / 2 <= tol * 0.8); h = math.pi / N; rc = r * (1 + 1 / math.cos(h)) / 2 * math.cos(h)
    for t in range(N): w = 2 * h * t; e = np.array([-math.sin(w), math.cos(w), 0]); S.append(("capsule", (R, r * math.tan(h)), np.array([rc * math.cos(w), rc * math.sin(w), z]), np.c_[[0, 0, 1.0], np.cross(e, [0, 0, 1.0]), e], "rim"))
    if B.name == "mug":                                                              # the handle: per stretch one box and two capsules, a bar with round edges
        n = len(B.hu); first = int(np.argmax(B.hx[:, 0] > 40.4)); last = n - 1 - int(np.argmax(B.hx[::-1, 0] > 40.4)); cut = [first]
        while cut[-1] < last:
            j = last
            while True:
                k = np.linspace(cut[-1], j, 30).astype(int); a, b = B.hx[k[0]], B.hx[k[-1]]; d = (b - a) / np.linalg.norm(b - a); f = (B.hx[k] - a) @ np.array([-d[1], d[0]]); D = B.hp["D"](B.hu[k]); W = B.hp["W"](B.hu[k])
                if (f.max() - f.min()) / 2 + (D.max() - D.min()) / 2 <= tol and (W.max() - W.min()) / 2 <= tol: break
                j = cut[-1] + int((j - cut[-1]) * 0.93)
            cut.append(max(j, cut[-1] + 1))
        for i, j in zip(cut, cut[1:]):
            k = np.linspace(i, j, 30).astype(int); a, b = B.hx[i], B.hx[j]; L = np.linalg.norm(b - a); d = (b - a) / L; m = np.array([-d[1], d[0]]); m *= np.sign(m @ B.hn[(i + j) // 2]); f = (B.hx[k] - a) @ m; D, W, y0 = (float((v.max() + v.min()) / 2) for v in (B.hp["D"](B.hu[k]), B.hp["W"](B.hu[k]), B.hp["y0"](B.hu[k])))
            c = (a + b) / 2 + m * (f.max() + f.min()) / 2; X, Y, Z = np.array([d[0], 0, d[1]]), np.array([0, 1.0, 0]), np.array([m[0], 0, m[1]]); Y = np.cross(Z, X); P = np.array([c[0], y0, c[1]])
            root = i == cut[0] or j == cut[-1]                                       # at the wall the bars end flat, so that nothing round reaches into the hollow
            S.append(("box", (L / 2 + (0.0 if root else 0.3), W - D, D), P, np.c_[X, Y, Z], "handle"))
            for s in (-1, 1): S.append(("cylinder" if root else "capsule", (D, L / 2), P + s * Y * (W - D), np.c_[Y, Z, X], "handle"))
    return S, path


def quat(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat(); return (w, x, y, z) if w >= 0 else (-w, -x, -y, -z)


def solid(B):
    """mass, centre and inertia of the fitted solid at the published mass (SI, scan frame), and its mesh"""
    T = np.eye(4); T[:3, :3] = B.R; T[:3, 3] = B.o / 1000; m = B.mesh(); m.apply_scale(0.001); m.apply_transform(T); parts = [(m, 1.0)]
    if B.name == "mug":                                                              # the handle is a bent channel of sheet metal, open towards the mug; we fill it for the fingers, but it weighs about half of a full bar
        import trimesh; b = B.mesh(handle=False); b.apply_scale(0.001); b.apply_transform(T); h = trimesh.boolean.difference([m, b], engine="manifold"); parts = [(b, 1.0), (h, HANDLE_FILL)]
    rho = B.mass / sum(x.volume * k for x, k in parts); M = [(x.volume * k * rho, x.center_mass) for x, k in parts]; com = sum(a * c for a, c in M) / B.mass; I = np.zeros((3, 3))
    for (x, k), (a, c) in zip(parts, M): x.density = rho * k; e = c - com; I += x.moment_inertia + a * (e @ e * np.eye(3) - np.outer(e, e))
    return m, com, I


def look(B):
    """the same shape as a light mesh, only to look at"""
    T = np.eye(4); T[:3, :3] = B.R; T[:3, 3] = B.o / 1000; m = B.mesh(96, 56); m.apply_scale(0.001); m.apply_transform(T); return m


def place(B, S, frame):
    """SI, in the frame asked for"""
    o = -B.dexycb / 1000 if frame == "dexycb" else np.zeros(3); return [(k, tuple(x / 1000 for x in s), B.to_scan(p) / 1000 + o, B.R @ R, w) for k, s, p, R, w in S], o


def write(name, tol=TOL, frame="scan", folder="."):
    B = Body(name); S, path = shapes(B, tol); _, com, I = solid(B); m = look(B); G, o = place(B, S, frame); m.apply_translation(o); com = com + o; os.makedirs(folder, exist_ok=True); f = os.path.join(folder, name); m.export(f + ".obj", include_normals=False, header=f"YCB {name}, fitted to the public scan (CC BY 4.0, Calli et al.); this mesh CC0, mint.gg")
    x = [f'<mujoco model="ycb_{name}">', '  <compiler angle="radian"/>', '  <option timestep="0.008333" integrator="implicitfast" cone="elliptic" impratio="10"/>', '  <default>', f'    <default class="{name}_hit"><geom group="3" mass="0" rgba="0.2 0.6 1 0.4" ' + " ".join(f'{k}="{v}"' for k, v in CONTACT.items()) + '/></default>', '  </default>',
         f'  <asset><mesh name="{name}_look" file="{name}.obj" inertia="shell"/></asset>', '  <worldbody>', f'    <body name="{name}">', f'      <freejoint name="{name}_free"/>', f'      <inertial pos="{g(*com)}" mass="{B.mass:g}" fullinertia="{g(I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])}"/>',
         f'      <geom type="mesh" mesh="{name}_look" group="2" contype="0" conaffinity="0" mass="0" rgba="{"0.72 0.12 0.10" if name == "mug" else "0.80 0.16 0.12"} 1"/>']
    for i, (k, s, p, R, w) in enumerate(G): x.append(f'      <geom class="{name}_hit" name="{name}_{w}_{i}" type="{k}" size="{g(*s)}" pos="{g(*p)}" quat="{g(*quat(R))}"/>')
    open(f + ".xml", "w").write("\n".join(x + ["    </body>", "  </worldbody>", "</mujoco>"]) + "\n"); usd(f + ".usda", name, B, G, m, com, I)
    c = {k: sum(q[0] == k for q in G) for k in ("box", "capsule", "cylinder")}; return dict(name=name, tolerance_mm=tol, shapes=len(G), **c, rings=[(round(float(B.u[i]), 1), round(float(B.u[j]), 1), n) for i, j, n in path], mass_kg=B.mass, com_m=np.round(com, 5).tolist())


def usd(path, name, B, G, m, com, I):
    from pxr import Gf, Kind, Usd, UsdGeom, UsdPhysics, Vt
    if os.path.exists(path): os.remove(path)
    st = Usd.Stage.CreateNew(path); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdPhysics.SetStageKilogramsPerUnit(st, 1.0); r = UsdGeom.Xform.Define(st, f"/ycb_{name}"); p = r.GetPrim(); st.SetDefaultPrim(p); Usd.ModelAPI(p).SetKind(Kind.Tokens.component)
    UsdPhysics.RigidBodyAPI.Apply(p); a = UsdPhysics.MassAPI.Apply(p); a.CreateMassAttr(B.mass); a.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com))); w, v = np.linalg.eigh(I); v = v * np.sign(np.linalg.det(v)); a.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w))); q = quat(v); a.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), *map(float, q[1:])))
    k = UsdGeom.Mesh.Define(st, f"/ycb_{name}/look"); k.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, np.float32))); k.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.faces), 3, np.int32))); k.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(m.faces, np.int32).reshape(-1))); k.CreateSubdivisionSchemeAttr("none"); k.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.05, 0.04)])
    c = UsdGeom.Scope.Define(st, f"/ycb_{name}/hit"); c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    for i, (kind, s, pos, R, w) in enumerate(G):
        n = f"/ycb_{name}/hit/{w}_{i}"; z = quat(R)
        if kind == "box": e = UsdGeom.Cube.Define(st, n); e.CreateSizeAttr(2.0); e.CreateExtentAttr([Gf.Vec3f(-1), Gf.Vec3f(1)])
        elif kind == "capsule": e = UsdGeom.Capsule.Define(st, n); e.CreateAxisAttr("Z"); e.CreateRadiusAttr(float(s[0])); e.CreateHeightAttr(float(2 * s[1])); h = s[0] + s[1]; e.CreateExtentAttr([Gf.Vec3f(-s[0], -s[0], -h), Gf.Vec3f(s[0], s[0], h)])
        else: e = UsdGeom.Cylinder.Define(st, n); e.CreateAxisAttr("Z"); e.CreateRadiusAttr(float(s[0])); e.CreateHeightAttr(float(2 * s[1])); e.CreateExtentAttr([Gf.Vec3f(-s[0], -s[0], -s[1]), Gf.Vec3f(s[0], s[0], s[1])])
        e.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos))); e.AddOrientOp().Set(Gf.Quatf(float(z[0]), *map(float, z[1:])))
        if kind == "box": e.AddScaleOp().Set(Gf.Vec3f(*map(float, s)))
        UsdPhysics.CollisionAPI.Apply(e.GetPrim())
    st.GetRootLayer().Save()


if __name__ == "__main__":
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else TOL; frame = os.environ.get("FRAME", "scan"); r = [write(n, tol, frame, os.environ.get("OUT", ".")) for n in ("mug", "bowl")]; json.dump(r, open(os.path.join(os.environ.get("OUT", "."), "shapes.json"), "w"), indent=1)
    for x in r: print(x["name"], x["shapes"], "shapes:", x["box"], "boxes,", x["capsule"], "capsules,", x["cylinder"], "cylinder; rings", x["rings"], "centre of mass", x["com_m"])
