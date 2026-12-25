"""stud_brick.py: a plain 2x4 studded toy brick whose COLLISION shape has the studs, the hollow underside, the three support tubes and the ribs,
and a second one that clutches onto it by a tiny interference (no weld, no magnet). Writes MJCF and USD. CC0.
Sizes in mm here, metres in the files. x is the long side, z is up, z = 0 is the lower edge, the origin is the middle of the underside. No maker's product.

python stud_brick.py    writes stud_brick.xml and stud_brick.usda (16 mm pitch) and stud_brick_8mm.xml"""
import math, numpy as np
# [A] to [F]: the sources, with links, in README.md. No real brick was measured.
SIZE = {
    16: dict(P=16.0, L=63.6, W=31.8, H=19.2,          # pitch, length, width, height: [A] pitch 16, half sizes 31.8 x 15.9 x 9.6
             SD=9.4, SH=4.6, BORE=6.4,                # stud: diameter and height [A] radius 4.7, half height 2.3; [B] calipers 9.4 and 4.55; bore [C] 6.44
             WALL=1.5, ROOF=1.6,                      # [A] walls and roof 1.6; [D] scaled from a published photo: 1.45
             TI=10.9, TUP=2.0,                        # tube: bore [B] 10.7 to 11.25, end above the lower edge [A] 2.0, [D] 1.9. Outside follows from DELTA: 13.41, [A] 13.4, [B] 13.5
             RT=1.1, WT=1.1, WUP=4.4,                 # rib and web thickness [A] 1.1; lower end of the web [A] 4.4
             DELTA=0.090, MASS=None, CLUTCH=10.0),    # clutch: [A] tuned to 10 N, the mode of what they measured on real bricks (6 to 18 N, median 12 N)
    8: dict(P=8.0, L=31.8, W=15.8, H=9.6,             # [E] drawing of 27 March 2019; [F] LDraw units: 8.0 pitch, 9.6 high, stud 4.8
            SD=4.8, SH=1.8, BORE=0.0,                 # [E] 4.8 and 1.8; [F] 1.6; BrickSim 1.7
            WALL=1.2, ROOF=1.0, TI=4.8, TUP=0.3,      # [E] 1.2, 1.0, 4.8; the tube end is flush in [E], 0.3 here so that it never carries the brick. Outside follows: 6.61, [E] 6.51
            RT=0.6, WT=0.8, WUP=2.3,                  # [E] 0.6, 0.8, 2.3
            DELTA=0.050, MASS=2.16, CLUTCH=10.6)}     # mass: Liu et al. 2024 (arXiv 2402.10711), table I, mean of ten; clutch: ASEE 2004, fig. 11: 5.3 N for a 2x2 pair, twice the studs
RHO = 1.05                                            # g/cm3, ABS, for the size without a published mass
COLOR = {"a": "0.86 0.66 0.12 1", "b": "0.72 0.16 0.13 1"}


def pieces(size=16, tubes="ring", delta=None, chamfer=0.45, ramp=1.2):
    """The convex pieces: (name, kind, numbers, role). kind box: x0 x1 y0 y1 z0 z1; cyl: x y radius z0 z1; hull: its corners. role: body, stud, or clutch (ribs and tubes: they hold the studs)."""
    s = SIZE[size]; P, L, W, H, r, t = s["P"], s["L"]/2, s["W"]/2, s["H"], s["SD"]/2, s["WALL"]; d = s["DELTA"] if delta is None else delta; top = H - s["ROOF"]; k = P/16
    o = [("roof", "box", (-L, L, -W, W, top, H), "body"), ("wall_front", "box", (-L, L, -W, -W + t, 0, top), "body"), ("wall_back", "box", (-L, L, W - t, W, 0, top), "body"),
         ("wall_left", "box", (-L, -L + t, -W + t, W - t, 0, top), "body"), ("wall_right", "box", (L - t, L, -W + t, W - t, 0, top), "body")]
    X = [P*(i - 1.5) for i in range(4)]; Y = [-P/2, P/2]
    o += [(f"stud_{i}{j}", "cyl", (x, y, r, H, H + s["SH"]), "stud") for j, y in enumerate(Y) for i, x in enumerate(X)]
    # the face of a rib or tube, from its lower end up: a chamfer that finds the stud, a gentle ramp that builds up the interference, then straight
    prof = lambda z0: [(z0, chamfer*k + d), (z0 + 0.9*k, d), (z0 + (0.9 + ramp)*k, 0.0), (top, 0.0)]
    zr = 0.4*k; h = s["RT"]/2
    for sgn, n in ((-1, "front"), (1, "back")):
        o += [(f"rib_{n}_{i}", "hull", [(x + u*h, sgn*y, z) for z, b in prof(zr) for u in (-1, 1) for y in (W - t, P/2 + r - d + b)], "clutch") for i, x in enumerate(X)]
    for sgn, n in ((-1, "left"), (1, "right")):
        o += [(f"rib_{n}_{j}", "hull", [(sgn*x, y + u*h, z) for z, b in prof(zr) for u in (-1, 1) for x in (L - t, 1.5*P + r - d + b)], "clutch") for j, y in enumerate(Y)]
    R = P/math.sqrt(2) - r + d; c8 = math.cos(math.pi/8)                       # the tube's face stands d inside the stud's flank
    for q in range(3):
        cx = P*(q - 1)
        if tubes == "solid": o.append((f"tube_{q}", "cyl", (cx, 0, R, s["TUP"], top), "clutch")); continue
        for m in range(8):                                                     # eight pieces; their faces look at 0, 45, 90 ... degrees, the studs touch those at 45, 135 ...
            a = [math.pi/4*m + e*math.pi/8 for e in (-1, 1)]
            o.append((f"tube_{q}{m}", "hull", [(cx + q_*math.cos(b), q_*math.sin(b), z) for z, bk in prof(s["TUP"]) for b in a for q_ in (s["TI"]/2/c8, (R - bk)/c8)], "clutch"))
    w = s["WT"]/2; ry = R*0.97
    o += [("web_front", "box", (-w, w, -W + t, -ry, s["WUP"], top), "body"), ("web_back", "box", (-w, w, ry, W - t, s["WUP"], top), "body")]
    return o


def coarse(size=16, kind="box"):
    """What the brick becomes under the usual quick choices: one bounding box, or one convex hull."""
    s = SIZE[size]; L, W, H, T = s["L"]/2, s["W"]/2, s["H"], s["H"] + s["SH"]
    if kind == "box": return [("box", "box", (-L, L, -W, W, 0, T), "body")]
    v = [(a*L, b*W, z) for a in (-1, 1) for b in (-1, 1) for z in (0, H)]; r = s["SD"]/2
    return [("hull", "hull", v + [(a*(1.5*s["P"] + r*math.cos(u)), b*(s["P"]/2 + r*math.sin(u)), T) for a in (-1, 1) for b in (-1, 1) for u in [math.pi/32*i for i in range(17)]], "body")]


def mass_kg(size=16):
    """Published mass, or the volume of the real shape times the density (hollow studs, pieces do not overlap by more than 1 %)."""
    s = SIZE[size]
    if s["MASS"]: return s["MASS"]/1000
    return volume(size)*RHO*1e-6


def volume(size=16):
    s = SIZE[size]; v = 0.0
    for n, k, p, role in pieces(size):
        if k == "box": v += (p[1] - p[0])*(p[3] - p[2])*(p[5] - p[4])
        elif k == "cyl": v += math.pi*(p[2]**2 - (s["BORE"]/2)**2)*(p[4] - p[3])
        else: v += hull_volume(p)
    return v


def hull_volume(p):
    from scipy.spatial import ConvexHull
    return ConvexHull(np.array(p)).volume


def inertia(size=16):
    """Mass (kg), centre of mass (m) and the diagonal inertia about it (kg m2) of the hollow brick, from its pieces."""
    s = SIZE[size]; M = []
    for n, k, p, role in pieces(size):
        if k == "box": a, b, c = p[1] - p[0], p[3] - p[2], p[5] - p[4]; v = a*b*c; M.append((v, ((p[0] + p[1])/2, (p[2] + p[3])/2, (p[4] + p[5])/2), (v*(b*b + c*c)/12, v*(a*a + c*c)/12, v*(a*a + b*b)/12)))
        elif k == "cyl": R, r, c = p[2], s["BORE"]/2, p[4] - p[3]; v = math.pi*(R*R - r*r)*c; q = v*(3*(R*R + r*r) + c*c)/12; M.append((v, (p[0], p[1], (p[3] + p[4])/2), (q, q, v*(R*R + r*r)/2)))
        else: q = np.array(p); v = hull_volume(p); e = q.max(0) - q.min(0); M.append((v, tuple((q.max(0) + q.min(0))/2), (v*(e[1]**2 + e[2]**2)/12, v*(e[0]**2 + e[2]**2)/12, v*(e[0]**2 + e[1]**2)/12)))
    V = sum(m[0] for m in M); c = sum(m[0]*np.array(m[1]) for m in M)/V; I = np.zeros(3)
    for v, p, i in M: e = np.array(p) - c; I += np.array(i) + v*np.array([e[1]**2 + e[2]**2, e[0]**2 + e[2]**2, e[0]**2 + e[1]**2])
    m = mass_kg(size); return m, c/1000, I*m/V*1e-6


g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def lathe(ro, ri, z0, z1, n=48):
    """A closed ring for the picture: corners and triangles."""
    v = [(r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n), z) for i in range(n) for r, z in ((ro, z0), (ro, z1), (ri, z1), (ri, z0))]; f = []
    for i in range(n):
        for a in range(4): p, q, u, w = 4*i + a, 4*((i + 1) % n) + a, 4*((i + 1) % n) + (a + 1) % 4, 4*i + (a + 1) % 4; f += [(p, q, u), (p, u, w)]
    return v, f


# ---- MuJoCo -----------------------------------------------------------------------------------------------------------------------------------------------
OPT = dict(timestep=0.0005, impratio=100, noslip=0)      # step: at 1 m/s and 1 ms a brick sinks 1.6 mm into what it hits, as much as the roof is thick; at 0.5 ms 0.6 mm. impratio 10: a brick under a steady half load creeps 0.3 mm a second, 100: 0.03. At 1000 the solver pops and grasps let go early
CAL = {16: 0.5, 8: 0.5}                               # MuJoCo puts two points on each line of contact (flag multiccd, set in the file); without the flag the clutch has half the force
P0 = dict(clutch_N=None, clutch_mu=0.20, imp=0.99, zeta=0.2, mu=0.35, solref="0.001 1", solimp="0.99 0.999 0.0001")     # clutch friction: BrickSim, section VII, uses 0.2; body friction [A] 0.35


class Brick:
    """The MJCF of one brick: .assets once per file, .geoms(prefix) in each body."""
    def __init__(b, size=16, shape="true", tubes="ring", delta=None, ramp=1.2, **over):
        """clutch_N sets the pull-off force. ramp sets the press-on force: the length (mm, of the 16 mm size) over which the interference builds up, 1.2 gentle, 0.2 steep."""
        b.size, b.shape = size, shape; b.p = dict(P0, **over); b.s = SIZE[size]; b.set = pieces(size, tubes, delta, ramp=ramp) if shape == "true" else coarse(size, shape); b.m, b.c, b.I = inertia(size)
        b.N = b.p["clutch_N"] or b.s["CLUTCH"]; d = b.s["DELTA"] if delta is None else delta
        i = b.p["imp"]; b.k = CAL[size]*2*b.N/(b.p["clutch_mu"]*24*b.m*(d/1000)*i/(1 - i))     # 24 places hold (8 studs x 3); a contact of two free bricks carries (m/2) k d imp/(1 - imp)

    def assets(b):
        o = []; b.mesh = {}
        for n, k, p, r in b.set:
            if k != "hull": continue
            q = np.array(p); c = (q.max(0) + q.min(0))/2; key = tuple(np.round(q - c, 5).ravel()); m = b.mesh.setdefault(key, (f"s{b.size}_{len(b.mesh)}", [])); m[1].append((n, c))
        b.of = {n: (m, c) for key, (m, u) in b.mesh.items() for n, c in u}
        for key, (m, u) in b.mesh.items(): o.append(f'<mesh name="{m}" inertia="convex" vertex="{g(*(x/1000 for x in key))}"/>')
        if b.shape == "true":
            for n, a in (("stud", (b.s["SD"]/2, max(b.s["BORE"]/2, 0.01), b.s["H"] - 0.05, b.s["H"] + b.s["SH"])), ("tube", (b.s["P"]/math.sqrt(2) - b.s["SD"]/2, b.s["TI"]/2, b.s["TUP"], b.s["H"] - b.s["ROOF"]))):
                v, f = lathe(*a); o.append(f'<mesh name="s{b.size}_look_{n}" vertex="{g(*(x/1000 for w in v for x in w))}" face="{" ".join(str(i) for t in f for i in t)}"/>')
        return "\n    ".join(o)

    def geoms(b, pre="a_", mat="a"):
        o = []; s = b.s
        for n, k, p, r in b.set:
            hid = b.shape == "true" and (r == "stud" or n.startswith("tube")); cls = {"body": "body", "stud": "stud", "clutch": "clutch"}[r]; c = f' class="{cls}{b.size}"' + (' group="3"' if hid else f' material="{mat}"')
            if k == "box": o.append(f'<geom name="{pre}{n}" type="box" size="{g(*((p[i + 1] - p[i])/2000 for i in (0, 2, 4)))}" pos="{g(*((p[i + 1] + p[i])/2000 for i in (0, 2, 4)))}"{c}/>')
            elif k == "cyl": o.append(f'<geom name="{pre}{n}" type="cylinder" size="{g(p[2]/1000, (p[4] - p[3])/2000)}" pos="{g(p[0]/1000, p[1]/1000, (p[3] + p[4])/2000)}"{c}/>')
            else: m, q = b.of[n]; o.append(f'<geom name="{pre}{n}" type="mesh" mesh="{m}" pos="{g(*(q/1000))}"{c}/>')
        if b.shape == "true":                                          # what the eye sees: hollow studs, round tubes
            o += [f'<geom name="{pre}look_{n}" type="mesh" mesh="s{b.size}_look_stud" pos="{g(p[0]/1000, p[1]/1000, 0)}" class="look" material="{mat}"/>' for n, k, p, r in b.set if r == "stud"]
            o += [f'<geom name="{pre}look_tube_{q}" type="mesh" mesh="s{b.size}_look_tube" pos="{g(s["P"]*(q - 1)/1000, 0, 0)}" class="look" material="{mat}"/>' for q in range(3)]
        return "\n      ".join(o)

    def defaults(b):
        p = b.p; hard = f'solref="{p["solref"]}" solimp="{p["solimp"]}"'; f = f'friction="{g(p["mu"], 0.0001, 0.00001)}"'; damp = 2*p["zeta"]*math.sqrt(b.k)
        return f'''<default class="body{b.size}"><geom {f} {hard} condim="3"/></default>
    <default class="stud{b.size}"><geom {f} {hard} condim="3"/></default>
    <default class="clutch{b.size}"><geom priority="1" friction="{g(p["clutch_mu"], 0.0001, 0.00001)}" solref="{g(-b.k, -damp)}" solimp="{p["imp"]} {p["imp"]} 0.001" condim="3"/></default>'''

    def body(b, name="a", pos=(0, 0, 0), euler=(0, 0, 0), mat=None, free=True, extra=""):
        """pos in mm."""
        return f'''<body name="{name}" pos="{g(*(q/1000 for q in pos))}" euler="{g(*euler)}">{f'<freejoint name="{name}"/>' if free else ""}<inertial mass="{b.m:.6g}" pos="{g(*b.c)}" diaginertia="{g(*b.I)}"/>
      {b.geoms(name + "_", mat or ("a" if name == "a" else "b"))}{extra}
    </body>'''


def world(brick, bodies, floor=True, extra="", assets="", opt=None, gravity=True, after=""):
    o = dict(OPT, **(opt or {})); bs = brick if isinstance(brick, (list, tuple)) else [brick]
    return f'''<mujoco model="stud_brick">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{o["timestep"]}" integrator="implicitfast" cone="elliptic" impratio="{o["impratio"]}" noslip_iterations="{o["noslip"]}"{"" if gravity else ' gravity="0 0 0"'}><flag multiccd="enable"{o.get("flags", "")}/></option>
  <default><default class="look"><geom contype="0" conaffinity="0" group="1"/></default>
    {chr(10).join("    " + b.defaults() for b in bs).strip()}</default>
  <asset>
    <material name="a" rgba="{COLOR["a"]}" specular="0.5" shininess="0.6"/><material name="b" rgba="{COLOR["b"]}" specular="0.5" shininess="0.6"/><material name="floor" rgba="0.93 0.93 0.92 1"/><material name="pad" rgba="0.17 0.18 0.20 1"/><material name="jaw" rgba="0.55 0.58 0.62 1"/>
    {chr(10).join("    " + b.assets() for b in bs).strip()}{assets}
  </asset>
  <worldbody>{'<geom name="floor" type="plane" size="0.5 0.5 0.01" material="floor" friction="0.35 0.0001 0.00001" solref="0.001 1" solimp="0.99 0.999 0.0001"/>' if floor else ""}
    {bodies() if callable(bodies) else bodies}{extra}
  </worldbody>{after}
</mujoco>
'''


def pair(size=16, gap=0.0, n=2, **over):
    """n bricks on the floor, one on the other: seated (gap 0) or gap mm above."""
    b = Brick(size, **over); H = SIZE[size]["H"]; return world(b, lambda: "\n    ".join(b.body("abcdefgh"[i], (0, 0, i*H + (gap if i == n - 1 else 0)), mat="ab"[i % 2]) for i in range(n)))


# ---- USD, with the PhysX attributes that Isaac Sim, Isaac Lab and OvPhysX read ---------------------------------------------------------------------------
USD0 = dict(hz=240, pos_it=64, vel_it=1, contact_offset=0.0004)     # with 16 iterations at 120 Hz the clutch creeps and holds only 4 of 10 N
KCAL = {16: 0.6, 8: 1.0}                              # correction found by pulling in OvPhysX (test_ovphysx.py)


def hull_faces(p):
    from scipy.spatial import ConvexHull
    q = np.array(p); h = ConvexHull(q); c = q[h.vertices].mean(0); f = []
    for t, e in zip(h.simplices, h.equations): a, b, d = q[t]; f.append(tuple(int(i) for i in (t if np.dot(np.cross(b - a, d - a), e[:3]) > 0 else t[::-1])))
    return q, f


def usda_brick(name, size=16, pos=(0, 0, 0), color=None, shape="true", clutch_N=None, extra="", quat=(1, 0, 0, 0), ramp=1.2):
    """One brick as a rigid body with its own materials, so that it can be referenced alone: @stud_brick.usda@</World/a>. pos in mm."""
    s = SIZE[size]; m, c, I = inertia(size); d = s["DELTA"]/1000; mu = P0["clutch_mu"]; N = (clutch_N or s["CLUTCH"])/(mu*24); K = KCAL[size]*N/d; D = 2*0.2*math.sqrt(K*m/2)
    col = color or ("0.86, 0.66, 0.12" if name == "a" else "0.72, 0.16, 0.13"); t = lambda v: "(" + ", ".join(f"{x:.6g}" for x in v) + ")"; mm = lambda v: t([x/1000 for x in v]); C, V = [], []
    api = lambda mat, *x: f'(prepend apiSchemas = [{", ".join(chr(34) + a + chr(34) for a in ("PhysicsCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI") + x)}])'
    phys = lambda mat: f'rel material:binding:physics = </World/{name}/{mat}>\n            float physxCollision:contactOffset = {USD0["contact_offset"]}\n            float physxCollision:restOffset = 0'
    # contact shapes stand in millimetres under a scale of 0.001: given in metres, PhysX cuts up to 0.15 mm off ribs and tubes this small
    def mesh(n, v, f, head="", tail="", pad="            "): return f'def Mesh "{n}" {head}\n        {{\n{pad}point3f[] points = [{", ".join((t if head else mm)(q) for q in v)}]\n{pad}int[] faceVertexCounts = [{", ".join("3" for _ in f)}]\n{pad}int[] faceVertexIndices = [{", ".join(str(i) for q in f for i in q)}]\n{pad}uniform token subdivisionScheme = "none"\n{pad}{tail}\n        }}'
    for n, k, p, r in pieces(size, ramp=ramp) if shape == "true" else coarse(size, shape):
        mat = "clutch" if r == "clutch" else "plastic"
        if k == "box":
            body = f'double size = 1\n            double3 xformOp:translate = {mm([(p[i] + p[i + 1])/2 for i in (0, 2, 4)])}\n            float3 xformOp:scale = {mm([p[i + 1] - p[i] for i in (0, 2, 4)])}\n            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]'
            C.append(f'def Cube "{n}" {api(mat)}\n        {{\n            {body}\n            {phys(mat)}\n        }}'); V.append(f'def Cube "{n}"\n        {{\n            {body}\n            color3f[] primvars:displayColor = [({col})]\n        }}')
        elif k == "cyl": C.append(f'def Cylinder "{n}" {api(mat)}\n        {{\n            uniform token axis = "Z"\n            double radius = {p[2]/1000:.6g}\n            double height = {(p[4] - p[3])/1000:.6g}\n            double3 xformOp:translate = {mm((p[0], p[1], (p[3] + p[4])/2))}\n            uniform token[] xformOpOrder = ["xformOp:translate"]\n            {phys(mat)}\n        }}')
        else:
            v, f = hull_faces(p); C.append(mesh(n, v, f, api(mat, "PhysicsMeshCollisionAPI"), f'float3 xformOp:scale = (0.001, 0.001, 0.001)\n            uniform token[] xformOpOrder = ["xformOp:scale"]\n            uniform token physics:approximation = "convexHull"\n            {phys(mat)}'))
            if n.startswith("rib") or shape != "true": V.append(mesh(n, v, f, "", f"color3f[] primvars:displayColor = [({col})]"))
    if shape == "true":
        for n, k, p, r in pieces(size):
            if r == "stud": v, f = lathe(p[2], max(s["BORE"]/2, 0.01), s["H"] - 0.05, p[4]); V.append(mesh(n, [(x + p[0], y + p[1], z) for x, y, z in v], f, "", f"color3f[] primvars:displayColor = [({col})]"))
        for q in range(3): v, f = lathe(s["P"]/math.sqrt(2) - s["SD"]/2, s["TI"]/2, s["TUP"], s["H"] - s["ROOF"]); V.append(mesh(f"tube_{q}", [(x + s["P"]*(q - 1), y, z) for x, y, z in v], f, "", f"color3f[] primvars:displayColor = [({col})]"))
    J = "\n        "; return f'''    def Xform "{name}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"])
    {{
        double3 xformOp:translate = {mm(pos)}
        quatf xformOp:orient = {t(quat)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        float physics:mass = {m:.6g}
        point3f physics:centerOfMass = {t(c)}
        float3 physics:diagonalInertia = {t(I)}
        quatf physics:principalAxes = (1, 0, 0, 0)
        int physxRigidBody:solverPositionIterationCount = {USD0["pos_it"]}
        int physxRigidBody:solverVelocityIterationCount = {USD0["vel_it"]}
        float physxRigidBody:sleepThreshold = 0
        float physxRigidBody:maxDepenetrationVelocity = 1{extra}
        def Material "plastic" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"])
        {{
            float physics:staticFriction = {P0["mu"]}
            float physics:dynamicFriction = {P0["mu"]}
            float physics:restitution = 0
        }}
        def Material "clutch" (
            doc = "Ribs and tubes. The studs are {s["DELTA"]} mm too wide for them; each contact is a spring, and the friction on it is the clutch."
            prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]
        )
        {{
            float physics:staticFriction = {mu}
            float physics:dynamicFriction = {mu}
            float physics:restitution = 0
            uniform token physxMaterial:frictionCombineMode = "min"
            float physxMaterial:compliantContactStiffness = {K:.6g}
            float physxMaterial:compliantContactDamping = {D:.6g}
        }}
        def Xform "collision"
        {{
        uniform token purpose = "guide"
        {J.join(C)}
        }}
        def Xform "visual"
        {{
        {J.join(V)}
        }}
    }}'''


def usda(bricks, extra="", table=True, gravity=9.81, hz=None):
    tb = '''
    def Cube "table" (prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"])
    {
        double size = 1
        double3 xformOp:translate = (0, 0, -0.01)
        float3 xformOp:scale = (0.6, 0.6, 0.02)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [(0.9, 0.9, 0.89)]
    }''' if table else ""; J = "\n"
    return f'''#usda 1.0
(
    defaultPrim = "World"
    doc = "stud_brick: plain 2x4 studded toy bricks with studs, cavity, tubes and ribs in the collision shape. CC0. Metres, kilograms."
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{{
    def PhysicsScene "physics" (prepend apiSchemas = ["PhysxSceneAPI"])
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = {gravity}
        uint physxScene:timeStepsPerSecond = {hz or USD0["hz"]}
        uniform token physxScene:solverType = "TGS"
    }}{tb}
{J.join(bricks)}{extra}
}}
'''


def usda_pair(size=16, **k): return usda([usda_brick("a", size, **k), usda_brick("b", size, (0, 0, SIZE[size]["H"]), **k)])


if __name__ == "__main__":
    open("stud_brick.xml", "w").write(pair(16)); open("stud_brick_8mm.xml", "w").write(pair(8)); open("stud_brick.usda", "w").write(usda_pair(16))
