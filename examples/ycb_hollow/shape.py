"""shape.py: the YCB mug (025) and bowl (024) as clean curves, in millimetres, fitted to the public scans.
A round body = one middle line with a thickness, turned about a slightly tilted axis; the mug's handle = a rounded bar along a second line.
Local frame of an object: Z along the axis, X towards the handle, origin on the axis at the scan's height 0. `Body.to_scan` puts points into the frame of the scans."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

# radius, height, thickness of the wall along its middle line, from the middle of the floor to the end of the rolled rim
MUG = np.array([[0, 2.383, 2.066], [11.995, 1.883, 1.189], [23.996, 1.321, 1.277], [33.01, 0.388, 1.183], [37.731, 1.597, 1.189], [39.534, 5.49, 1.193], [39.917, 11.0, 1.199], [40.059, 25.0, 1.214],
                [40.269, 44.999, 1.236], [40.306, 62.0, 1.177], [40.318, 74.001, 1.206], [40.694, 77.041, 1.63], [42.172, 78.941, 2.104], [44.0, 79.39, 2.365], [45.149, 79.111, 2.269]])
BOWL = np.array([[0, 1.465, 1.0], [14.999, 1.288, 0.975], [30.003, 0.854, 0.91], [39.998, 0.218, 0.874], [44.497, 0.608, 0.922], [47.688, 3.509, 0.829], [54.191, 9.838, 0.842], [61.138, 18.398, 0.915],
                 [66.825, 28.583, 0.941], [70.577, 37.98, 0.984], [72.311, 45.997, 0.994], [73.429, 49.962, 0.925], [75.889, 52.217, 1.111], [78.019, 52.473, 2.064], [78.905, 51.685, 2.978]])
# the handle: x, z, half depth, half width, shift in y, corner radius; from its upper to its lower end
HANDLE = np.array([[39.792, 65.09, 3.375, 7.256, 0.336, 3.274], [44.932, 64.782, 3.423, 6.88, 0.339, 3.32], [50.864, 64.165, 3.505, 6.579, 0.287, 3.4], [56.695, 63.052, 3.722, 6.416, 0.233, 3.61], [61.749, 60.19, 3.412, 6.574, 0.201, 3.31],
                   [64.866, 54.412, 3.201, 6.663, 0.106, 3.105], [66.138, 45.999, 4.015, 6.393, 0.204, 3.895], [66.007, 36.975, 3.782, 6.187, 0.097, 3.668], [64.013, 28.996, 3.194, 5.801, -0.04, 3.098], [60.511, 22.875, 2.62, 5.738, -0.033, 2.541],
                   [55.399, 18.992, 2.235, 5.78, -0.126, 2.168], [48.972, 16.509, 2.181, 6.004, -0.169, 2.116], [43.531, 15.102, 2.179, 6.212, -0.022, 2.114], [39.858, 14.308, 2.176, 6.404, -0.001, 2.111]])
# where the axis stands in the scan (x, y at height 0, and its lean), which way the handle points, mass in kg (Calli et al. 2015, table I),
# and the shift from the frame of DexYCB and YCB-Video to the frame of the scans
OBJ = dict(mug=dict(C=MUG, axis=(-20.84653, 17.3293, 0.00132, -0.00031), az=-2.87, mass=0.118, dexycb=(-17.1004, 16.6358, 38.4923), scan="025_mug"),
           bowl=dict(C=BOWL, axis=(-14.77899, -43.67712, 0.00038, 0.00618), az=0.0, mass=0.147, dexycb=(-14.9952, -42.5084, 23.9847), scan="024_bowl"))


class Body:
    def __init__(s, name):
        o = OBJ[name]; s.name, s.C, s.mass, s.dexycb = name, o["C"], o["mass"], np.array(o["dexycb"]); cx, cy, ax, ay = o["axis"]
        z = np.array([ax, ay, 1.0]); z /= np.linalg.norm(z); a = np.radians(o["az"]); x = np.array([np.cos(a), np.sin(a), 0]); x -= z * (x @ z); x /= np.linalg.norm(x); s.R = np.c_[x, np.cross(z, x), z]; s.o = np.array([cx, cy, 0.0])
        C = s.C; q = np.r_[0, np.cumsum(np.hypot(*np.diff(C[:, :2], axis=0).T))]; s.L = q[-1]; s.cs = CubicSpline(q, C[:, :2], bc_type=((1, [1, 0]), "not-a-knot")); s.th = PchipInterpolator(q, C[:, 2])
        s.u = np.linspace(0, s.L, 3000); s.mid, s.tan, s.nor, s.t = s.line(s.u); R = s.t[-1] / 2; w = np.linspace(-np.pi / 2, np.pi / 2, 90)[1:-1]
        cap = s.mid[-1] + R * (np.cos(w)[:, None] * s.tan[-1] + np.sin(w)[:, None] * s.nor[-1]); s.outer, s.inner = s.mid - s.nor * s.t[:, None] / 2, s.mid + s.nor * s.t[:, None] / 2
        s.poly = np.r_[s.outer, cap, s.inner[::-1]]; s.pn = np.r_[-s.nor, (cap - s.mid[-1]) / R, s.nor[::-1]]; s.part = np.r_[np.zeros(len(s.u)), np.full(len(cap), 2), np.ones(len(s.u))].astype(int); s.tree = cKDTree(s.poly)      # part: 0 outside, 1 inside, 2 end of the rim
        if name == "mug":
            H = HANDLE; q = np.r_[0, np.cumsum(np.hypot(*np.diff(H[:, :2], axis=0).T))]; s.hs = q; s.hc = CubicSpline(q, H[:, :2]); s.hu = np.linspace(0, q[-1], 1200); s.hx = s.hc(s.hu); d = s.hc(s.hu, 1); s.hd = d / np.linalg.norm(d, axis=1)[:, None]
            s.hn = np.c_[-s.hd[:, 1], s.hd[:, 0]]; s.hn *= np.sign(s.hn[600] @ np.array([1.0, 0])); s.hp = {k: PchipInterpolator(q, H[:, i]) for i, k in enumerate(("D", "W", "y0", "rc"), 2)}; s.htree = cKDTree(s.hx)

    def line(s, u):
        """middle line at length u: point (radius, height), direction, direction into the hollow, thickness"""
        x = s.cs(u); d = s.cs(u, 1); d = d / np.linalg.norm(d, axis=-1)[..., None]; return x, d, np.stack([-d[..., 1], d[..., 0]], -1), s.th(u)

    def to_scan(s, P): return np.asarray(P) @ s.R.T + s.o
    def to_local(s, P): return (np.asarray(P) - s.o) @ s.R

    def body_sdf(s, P):
        q = np.c_[np.hypot(P[:, 0], P[:, 1]), P[:, 2]]; d, i = s.tree.query(q); return np.where(((q - s.poly[i]) * s.pn[i]).sum(1) > 0, d, -d), i

    def handle_sdf(s, P):
        q = P[:, [0, 2]]; _, i = s.htree.query(q); e = q - s.hx[i]; a = (e * s.hn[i]).sum(1); u = s.hu[i]; D, W, y0, rc = (s.hp[k](u) for k in ("D", "W", "y0", "rc")); A, B = np.abs(a) - D + rc, np.abs(P[:, 1] - y0) - W + rc
        f = np.hypot(np.maximum(A, 0), np.maximum(B, 0)) + np.minimum(np.maximum(A, B), 0) - rc; over = np.abs((e * s.hd[i]).sum(1)) * ((i == 0) | (i == len(s.hu) - 1)); return np.where(over > 1e-3, np.hypot(np.maximum(f, 0), over), f)

    def sdf(s, P):
        """distance in mm from points in the local frame to the true surface; negative inside the material"""
        f = s.body_sdf(P)[0]; return np.minimum(f, s.handle_sdf(P)) if s.name == "mug" else f

    def region(s, P):
        """which part of the surface a point belongs to: 0 outside, 1 inside, 2 rim, 3 handle"""
        f, i = s.body_sdf(P); r = s.part[i].copy(); r[P[:, 2] > (75.0 if s.name == "mug" else 50.0)] = 2
        if s.name == "mug": r[s.handle_sdf(P) < f] = 3
        return r

    def mesh(s, n=192, m=150, handle=True):
        """a clean closed mesh of the true shape, in mm, local frame"""
        import trimesh, manifold3d as mf
        k = np.unique(np.r_[np.linspace(0, len(s.u) - 1, m).astype(int)]); w = np.linspace(-np.pi / 2, np.pi / 2, 12)[1:-1]; R = s.t[-1] / 2; cap = s.mid[-1] + R * (np.cos(w)[:, None] * s.tan[-1] + np.sin(w)[:, None] * s.nor[-1]); p = np.r_[s.outer[k], cap, s.inner[k][::-1]]; p[0, 0] = p[-1, 0] = 0
        b = trimesh.creation.revolve(p, sections=n); b.merge_vertices(); b.fix_normals()
        if s.name != "mug" or not handle: return b
        q = np.linspace(0, 2 * np.pi, 49)[:-1]; i = np.linspace(0, len(s.hu) - 1, 90).astype(int); V = []
        for j in i:
            u = s.hu[j]; D, W, y0, rc = (float(s.hp[h](u)) for h in ("D", "W", "y0", "rc")); c, z = np.cos(q), np.sin(q); a, y = np.sign(c) * (D - rc) + rc * c, np.sign(z) * (W - rc) + rc * z + y0; V.append(np.c_[s.hx[j, 0] + a * s.hn[j, 0], y, s.hx[j, 1] + a * s.hn[j, 1]])
        N = len(q); F = [f for r in range(len(i) - 1) for k in range(N) for x in [(r * N + k, r * N + (k + 1) % N, (r + 1) * N + k, (r + 1) * N + (k + 1) % N)] for f in ((x[0], x[1], x[2]), (x[1], x[3], x[2]))]; V = np.concatenate(V); e = len(V); V = np.r_[V, [V[:N].mean(0)], [V[-N:].mean(0)]]
        F += [(e, (k + 1) % N, k) for k in range(N)] + [(e + 1, e - N + k, e - N + (k + 1) % N) for k in range(N)]; h = trimesh.Trimesh(V, F); h.fix_normals()
        # the handle's ends reach into the wall: cut away what would stand in the hollow
        core = trimesh.creation.revolve(np.r_[[[0, 0]], s.outer[k], [[0, s.outer[-1, 1]]]], sections=n); core.merge_vertices(); core.fix_normals(); g = lambda t: mf.Manifold(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
        o = (g(h) - (g(core) - g(b))) + g(b); o = o.to_mesh(); t = trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts)); t.merge_vertices(); return t
