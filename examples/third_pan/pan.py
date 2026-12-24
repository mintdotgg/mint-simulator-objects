"""pan.py: a third-size steam table pan, 100 mm deep, that is really hollow. Writes third_pan.xml (MJCF), third_pan.usda, third_pan.obj.
General sizes of a North American third-size pan (12.8 x 6.9 in over the rim, 4 in deep). Stainless steel, 0.7 mm sheet; the collision wall is 2 mm thick, grown outward, so the inside is true.
Metres, kilograms. Z is up, the origin is the middle of the underside."""
import math, numpy as np, trimesh
LX, LY, H, RIM, R0, TAPER, SHEET, WALL = 0.325, 0.176, 0.100, 0.011, 0.028, math.radians(4.0), 0.0007, 0.0020
RHO = 7900; NC = 6                                                   # tiles per rounded corner


def outline(z, n=NC, off=0.0):
    """Inside of the pan at height z over its floor: a rounded rectangle; it is wider at the top. off moves it outward. Points and outward normals."""
    a, b = LX/2 - RIM - (H - z)*math.tan(TAPER), LY/2 - RIM - (H - z)*math.tan(TAPER); r = R0; P = []
    for sx, sy, q in ((1, 1, 0), (-1, 1, 1), (-1, -1, 2), (1, -1, 3)):
        for k in range(n + 1): t = math.pi/2*(q + k/n); P.append((sx*(a - r) + (r + off)*math.cos(t), sy*(b - r) + (r + off)*math.sin(t)))
    return np.array(P)


def mesh():
    """What you see: one closed sheet with a rolled-out flat rim."""
    n = 24; rings = [np.c_[outline(0, n)*0.0, np.zeros(4*(n + 1))]]; z0 = SHEET
    prof = [(outline(0, n), z0), (outline(H, n), H), (outline(H, n, RIM), H), (outline(H, n, RIM), H - 0.004), (outline(H, n, RIM - SHEET), H - 0.004), (outline(H, n, RIM - SHEET), H - SHEET), (outline(H, n, SHEET), H - SHEET), (outline(0, n, SHEET), 0.0)]
    V = [np.c_[p, np.full(len(p), z)] for p, z in prof]; m = len(V[0]); F = []
    for i in range(len(V) - 1):
        for k in range(m): a, b, c, d = i*m + k, i*m + (k + 1) % m, (i + 1)*m + k, (i + 1)*m + (k + 1) % m; F += [(a, c, b), (b, c, d)]
    A = np.vstack(V); top, bot = len(A), len(A) + 1; A = np.vstack([A, [0, 0, z0], [0, 0, 0.0]]); e = (len(V) - 1)*m
    F += [(top, k, (k + 1) % m) for k in range(m)] + [(bot, e + (k + 1) % m, e + k) for k in range(m)]; t = trimesh.Trimesh(A, F, process=True); t.fix_normals(); assert t.is_watertight; return t


def floor_points():
    """The floor as one convex plate that follows the rounded corners and reaches 1 mm into the walls."""
    p = outline(0, 8, 0.001); return np.vstack([np.c_[p, np.full(len(p), z)] for z in (-0.0008, SHEET)])


def boxes():
    """Collision: flat tiles behind the inner surface and a rim; the floor is floor_points(). (name, half sizes, position, 3x3 axes)"""
    lo, hi = outline(0), outline(H); m = len(lo); out = []
    for k in range(m):
        a, b, c, d = lo[k], lo[(k + 1) % m], hi[k], hi[(k + 1) % m]; e = (b - a + d - c)/2; w = np.linalg.norm(e)
        if w < 1e-6: continue
        x = np.r_[e/w, 0]; p = np.r_[(a + b)/2, SHEET]; q = np.r_[(c + d)/2, H - 0.001]; y = (q - p); L = np.linalg.norm(y); y /= L; n = np.cross(x, y); n = n if n[:2]@((a + b)/2) > 0 else -n; x = np.cross(y, n); wide = max(np.linalg.norm(b - a), np.linalg.norm(d - c))
        out.append((f"wall_{k}", (wide/2 + 0.0004, L/2, WALL/2), (p + q)/2 + n*(WALL/2), np.c_[x, y, n]))
    for n, s, p in (("rim_1", (LX/2, RIM/2, 0.0015), (0, LY/2 - RIM/2, H - 0.0015)), ("rim_2", (LX/2, RIM/2, 0.0015), (0, -LY/2 + RIM/2, H - 0.0015)), ("rim_3", (RIM/2, LY/2 - RIM, 0.0015), (LX/2 - RIM/2, 0, H - 0.0015)), ("rim_4", (RIM/2, LY/2 - RIM, 0.0015), (-LX/2 + RIM/2, 0, H - 0.0015))): out.append((n, s, p, np.eye(3)))
    return out


g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def quat(M):
    q = trimesh.transformations.quaternion_from_matrix(np.block([[M, np.zeros((3, 1))], [np.zeros((1, 3)), 1]])); return q


def props(t):
    t.density = RHO; return t.mass, t.center_mass, t.moment_inertia


def mjcf():
    t = mesh(); M, c, I = props(t); G = "\n      ".join(f'<geom name="{n}" type="box" size="{g(*s)}" pos="{g(*p)}" quat="{g(*quat(A))}" class="touch"/>' for n, s, p, A in boxes())
    fl = "  ".join(g(*v) for v in floor_points()); return f'''<mujoco model="third_pan">
  <compiler angle="radian"/>
  <default><default class="touch"><geom group="3" priority="1" friction="0.40 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.0005" rgba="0.2 0.5 0.9 0.4"/></default><default class="look"><geom type="mesh" contype="0" conaffinity="0" group="2"/></default></default>
  <asset><mesh name="third_pan" file="third_pan.obj"/><mesh name="floor" vertex="{fl}"/><material name="stainless" rgba="0.78 0.79 0.80 1" specular="0.8" shininess="0.6"/></asset>
  <worldbody>
    <body name="third_pan"><freejoint name="third_pan"/><inertial mass="{M:.5g}" pos="{g(*c)}" fullinertia="{g(I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2])}"/>
      <geom name="look" class="look" mesh="third_pan" material="stainless"/>
      <geom name="floor" type="mesh" mesh="floor" class="touch"/>
      {G}
    </body>
  </worldbody>
</mujoco>
'''


def usd(path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf
    t = mesh(); M, c, I = props(t); s = Usd.Stage.CreateNew(path); UsdGeom.SetStageUpAxis(s, "Z"); UsdGeom.SetStageMetersPerUnit(s, 1.0); UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
    r = UsdGeom.Xform.Define(s, "/third_pan"); s.SetDefaultPrim(r.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(r.GetPrim()); ma = UsdPhysics.MassAPI.Apply(r.GetPrim()); w, v = np.linalg.eigh(I); v = v if np.linalg.det(v) > 0 else v*[1, 1, -1]; q = quat(v)
    ma.CreateMassAttr(float(M)); ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, c))); ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w))); ma.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, q)))
    mt = UsdShade.Material.Define(s, "/third_pan/stainless"); pm = UsdPhysics.MaterialAPI.Apply(mt.GetPrim()); pm.CreateStaticFrictionAttr(0.40); pm.CreateDynamicFrictionAttr(0.35); pm.CreateRestitutionAttr(0.1)
    sh = UsdShade.Shader.Define(s, "/third_pan/stainless/surface"); sh.CreateIdAttr("UsdPreviewSurface"); sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.77, .78, .79)); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3); mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    m = UsdGeom.Mesh.Define(s, "/third_pan/look"); m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in t.vertices]); m.CreateFaceVertexCountsAttr([3]*len(t.faces)); m.CreateFaceVertexIndicesAttr([int(i) for i in t.faces.ravel()]); m.CreateSubdivisionSchemeAttr("none"); m.CreateExtentAttr([Gf.Vec3f(*map(float, b)) for b in t.bounds]); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mt)
    UsdGeom.Scope.Define(s, "/third_pan/touch")
    for n, h, p, A in boxes():
        b = UsdGeom.Cube.Define(s, f"/third_pan/touch/{n}"); b.CreateSizeAttr(2.0); b.CreateExtentAttr([Gf.Vec3f(-1), Gf.Vec3f(1)]); b.CreatePurposeAttr("guide"); x = UsdGeom.Xformable(b); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, p))); x.AddOrientOp().Set(Gf.Quatf(*map(float, quat(A)))); x.AddScaleOp().Set(Gf.Vec3f(*map(float, h)))
        UsdPhysics.CollisionAPI.Apply(b.GetPrim()); UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mt, UsdShade.Tokens.weakerThanDescendants, "physics")
    h = trimesh.convex.convex_hull(floor_points()); f = UsdGeom.Mesh.Define(s, "/third_pan/touch/floor"); f.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in h.vertices]); f.CreateFaceVertexCountsAttr([3]*len(h.faces)); f.CreateFaceVertexIndicesAttr([int(i) for i in h.faces.ravel()]); f.CreateSubdivisionSchemeAttr("none"); f.CreateExtentAttr([Gf.Vec3f(*map(float, b)) for b in h.bounds]); f.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(f.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(f.GetPrim()).CreateApproximationAttr("convexHull"); UsdShade.MaterialBindingAPI.Apply(f.GetPrim()).Bind(mt, UsdShade.Tokens.weakerThanDescendants, "physics")
    s.GetRootLayer().Save()


if __name__ == "__main__": mesh().export("third_pan.obj"); open("third_pan.xml", "w").write(mjcf()); usd("third_pan.usda"); print("mass", round(props(mesh())[0], 3), "kg,", len(boxes()) + 1, "collision shapes")
