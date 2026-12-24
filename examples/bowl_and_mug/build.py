"""python build.py: a bowl and a mug whose collision shapes are fitted boxes, one cylinder and a few capsules, so that both are really hollow. Writes bowl/ and mug/ (MJCF, URDF, OBJ, GLB).
A thin wall that follows a curve is laid out as flat tiles: each tile is as thick as the wall, and it is placed so that its error is the same on both sides of the true surface."""
import json, math, os
import numpy as np, trimesh
from lxml import etree as ET
RHO = 2400                                                       # stoneware, kg/m3
g = lambda *v: " ".join(f"{x:.7g}" for x in v)

# ---- the true shapes
B = dict(foot=0.030, rim=0.080, h=0.070, t=0.0035, rings=7, sectors=31, cuts=[0, 0.124, 0.298, 0.444, 0.578, 0.75, 0.922, 1.0])     # cuts: where the seven rings meet, as shares of the wall's length; found by a short search
M = dict(r=0.041, h=0.095, t=0.004, base=0.005, sectors=32, tube=0.0050, reach=0.031, z=(0.023, 0.075), pieces=10)


def bowl_curve(n, at=None):
    """Outer curve of the bowl at n even steps of its length, or at the given shares of it: radius, height, and the direction into the wall."""
    u = np.linspace(0, math.pi/2, 4001); r = B["foot"] + (B["rim"] - B["foot"])*np.sin(u); z = B["h"]*(1 - np.cos(u)); s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]
    v = np.interp((np.linspace(0, 1, n) if at is None else np.asarray(at))*s[-1], s, u); r = B["foot"] + (B["rim"] - B["foot"])*np.sin(v); z = B["h"]*(1 - np.cos(v)); dr, dz = (B["rim"] - B["foot"])*np.cos(v), B["h"]*np.sin(v); L = np.hypot(dr, dz)
    return r, z, -dz/L, dr/L


def revolve(profile, n=160):
    p = np.array(profile); m = trimesh.creation.revolve(p, sections=n); m.merge_vertices(); m.fix_normals(); assert m.is_watertight; return m


def bowl_mesh():
    r, z, nr, nz = bowl_curve(80); out = np.c_[r, z]; inn = np.c_[r + nr*B["t"], z + nz*B["t"]]; return revolve([[0, 0], *out, *inn[::-1], [0, B["t"]]])


def handle_line(n, clear=None):
    """Middle line of the mug's handle: half an ellipse that starts inside the wall. `clear`: only the part this far from the axis, for the capsules, so that their round ends stay out of the hollow."""
    x0 = M["r"] - M["t"]/2; e = math.pi/2 if clear is None else math.acos((clear - x0)/M["reach"]); a = np.linspace(-e, e, n); zc, zr = sum(M["z"])/2, (M["z"][1] - M["z"][0])/2; return np.c_[x0 + M["reach"]*np.cos(a), 0*a, zc + zr*np.sin(a)]


def mug_mesh():
    cup = revolve([[0, 0], [M["r"], 0], [M["r"], M["h"]], [M["r"] - M["t"], M["h"]], [M["r"] - M["t"], M["base"]], [0, M["base"]]]); P = handle_line(49); rings = []
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; d /= np.linalg.norm(d); y = np.array([0, 1.0, 0]); x = np.cross(y, d); rings.append([p + M["tube"]*(math.cos(q)*x + math.sin(q)*y) for q in np.linspace(0, 2*math.pi, 24, endpoint=False)])
    V = np.array(rings).reshape(-1, 3); F = [f for i in range(len(P) - 1) for k in range(24) for a, b, c, e in [(i*24 + k, i*24 + (k + 1) % 24, (i + 1)*24 + k, (i + 1)*24 + (k + 1) % 24)] for f in ((a, b, c), (b, e, c))]
    n = len(V); V = np.vstack([V, P[0], P[-1]]); F += [(n, (k + 1) % 24, k) for k in range(24)] + [(n + 1, n - 24 + k, n - 24 + (k + 1) % 24) for k in range(24)]; tube = trimesh.Trimesh(V, F); tube.fix_normals(); return cup, tube


# ---- the collision shapes: (kind, half sizes or radius and half length, position, rotation matrix)
def tile(a, r, z, e1, e3, size): return ("box", size, np.array([r*math.cos(a), r*math.sin(a), z]), np.c_[[e1[0]*math.cos(a), e1[0]*math.sin(a), e1[1]], [-math.sin(a), math.cos(a), 0], [e3[0]*math.cos(a), e3[0]*math.sin(a), e3[1]]])


def bowl_shapes():
    n, N = B["rings"], B["sectors"]; at = B["cuts"] or list(np.linspace(0, 1, n + 1)); r, z, nr, nz = bowl_curve(n + 1, at); h = math.pi/N; S = [("cylinder", (B["foot"] + 0.002, B["t"]/2), np.array([0, 0, B["t"]/2]), np.eye(3))]
    for i in range(n):
        A, C = np.array([r[i], z[i]]), np.array([r[i+1], z[i+1]]); d = C - A; L = np.linalg.norm(d); d /= L; e3 = np.array([-d[1], d[0]])   # along the wall, and into the bowl
        fr, fz, _, _ = bowl_curve(41, np.linspace(at[i], at[i+1], 41)); arc = np.c_[fr, fz]; dev = (arc - A)@e3; mid = (dev.max() + dev.min())/2 if i else 0.0          # the arc bulges away from the chord: go half way, but not below the foot
        c = (A + C)/2 + e3*(mid + B["t"]/2); rm = max(A[0], C[0]); c[0] -= c[0]*h*h/4*abs(e3[0])                                                 # and half way between the inner and the outer polygon
        if i == 0: c = c + d*0.0002                                                                                                        # the lowest ring overlaps upwards only
        for s in range(N): S.append(tile(2*h*s, c[0], c[1], d, e3, (L/2 + 0.0002*(1 + (i > 0)), rm*math.tan(h) + 0.0001, B["t"]/2)))
    return S


def mug_shapes():
    N = M["sectors"]; h = math.pi/N; rm = M["r"] - M["t"]/2; H = M["h"] - M["base"]; S = [("cylinder", (M["r"] - 0.0004, M["base"]/2), np.array([0, 0, M["base"]/2]), np.eye(3))]
    for s in range(N): S.append(tile(2*h*s, rm*(1 - h*h/4), M["base"] + H/2 - 0.0002, (0, 1), (-1, 0), (H/2 + 0.0002, M["r"]*math.tan(h), M["t"]/2)))
    P = handle_line(M["pieces"] + 1, clear=M["r"] - M["t"] + M["tube"])
    for a, b in zip(P, P[1:]):
        d = b - a; L = np.linalg.norm(d); d /= L; y = np.array([0, 1.0, 0]); S.append(("capsule", (M["tube"], L/2), (a + b)/2, np.c_[np.cross(y, d), y, d]))
    return S


def quat(R): t = trimesh.transformations.quaternion_from_matrix(np.vstack([np.c_[R, [0, 0, 0]], [0, 0, 0, 1]])); return t if t[0] >= 0 else -t


def write(name, title, meshes, shapes, color):
    os.makedirs(name, exist_ok=True); whole = trimesh.util.concatenate(meshes); open(f"{name}/{name}.obj", "w").write(trimesh.exchange.obj.export_obj(whole, include_normals=True, header=f"{title}, mint.gg, CC0"))
    m = sum(x.volume for x in meshes)*RHO; com = sum(x.volume*x.center_mass for x in meshes)*RHO/m; I = np.zeros((3, 3))
    for x in meshes: x.density = RHO; c = x.center_mass - com; I += x.moment_inertia + x.mass*(c@c*np.eye(3) - np.outer(c, c))
    gl = whole.copy(); gl.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[int(255*c) for c in color] + [255], metallicFactor=0.0, roughnessFactor=0.35)); gl.apply_transform(trimesh.transformations.rotation_matrix(-math.pi/2, [1, 0, 0])); gl.export(f"{name}/{name}.glb")
    r = ET.Element("mujoco", model=name); ET.SubElement(r, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10"); a = ET.SubElement(r, "asset"); ET.SubElement(a, "mesh", name=name, file=f"{name}.obj", inertia="shell"); ET.SubElement(a, "material", name="glaze", rgba=g(*color, 1), specular="0.5", shininess="0.7")
    b = ET.SubElement(ET.SubElement(r, "worldbody"), "body", name=name); ET.SubElement(b, "freejoint", name=f"{name}_free"); ET.SubElement(b, "inertial", pos=g(*com), mass=g(m), fullinertia=g(I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))
    ET.SubElement(b, "geom", type="mesh", mesh=name, material="glaze", contype="0", conaffinity="0", group="2", mass="0")
    for i, (k, s, p, R) in enumerate(shapes): ET.SubElement(b, "geom", name=f"{name}_{i}", type=k, size=g(*s), pos=g(*p), quat=g(*quat(R)), group="3", mass="0", condim="4", friction="0.45 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.001", rgba="0.2 0.6 1 0.35")
    ET.ElementTree(r).write(f"{name}/{name}.xml", pretty_print=True)
    u = ET.Element("robot", name=name); l = ET.SubElement(u, "link", name=name); q = ET.SubElement(l, "inertial"); ET.SubElement(q, "origin", xyz=g(*com), rpy="0 0 0"); ET.SubElement(q, "mass", value=g(m)); ET.SubElement(q, "inertia", ixx=g(I[0, 0]), ixy=g(I[0, 1]), ixz=g(I[0, 2]), iyy=g(I[1, 1]), iyz=g(I[1, 2]), izz=g(I[2, 2]))
    ET.SubElement(ET.SubElement(ET.SubElement(l, "visual"), "geometry"), "mesh", filename=f"{name}.obj")
    for k, s, p, R in shapes:
        c = ET.SubElement(l, "collision"); ET.SubElement(c, "origin", xyz=g(*p), rpy=g(*trimesh.transformations.euler_from_matrix(R, "sxyz"))); o = ET.SubElement(c, "geometry")
        if k == "box": ET.SubElement(o, "box", size=g(*[2*x for x in s]))
        elif k == "cylinder": ET.SubElement(o, "cylinder", radius=g(s[0]), length=g(2*s[1]))
        else: ET.SubElement(o, "capsule", radius=g(s[0]), length=g(2*s[1]))
    ET.ElementTree(u).write(f"{name}/{name}.urdf", pretty_print=True, xml_declaration=True, encoding="utf-8")
    print(f"{name}: {len(shapes)} collision shapes, {m*1000:.0f} g, {len(whole.faces)} triangles to look at"); return dict(name=name, shapes=len(shapes), kinds={k: sum(s[0] == k for s in shapes) for k in ("box", "cylinder", "capsule")}, mass_kg=round(float(m), 4))


if __name__ == "__main__":
    json.dump([write("bowl", "Bowl, 160 mm", [bowl_mesh()], bowl_shapes(), (0.90, 0.88, 0.83)), write("mug", "Mug with a handle", list(mug_mesh()), mug_shapes(), (0.24, 0.42, 0.50))], open("objects.json", "w"), indent=1)
