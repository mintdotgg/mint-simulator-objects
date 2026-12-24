"""solar_clamp.py: one framed utility-scale solar module and the piece of single-axis tracker that carries it: round torque tube, two saddle rails,
two mid clamps shared with the neighbour module, two end clamps, each closed by a turning M8 bolt.   python solar_clamp.py  writes solar_clamp.xml and solar_clamp.usda

Millimetres here, metres in the files. x runs along the torque tube, y along the rails and the long side of the module, z up. z = 0 is the top of the
rails, x = y = 0 the middle of the seated module. The joints of clamps and bolts are zero when a clamp just touches a seated frame.

Sources, with the page of the PDF file:
[DS] module data sheet CS7N-TB-AG, V1.91_F43M_L4A_TX, May 2026, p. 2   canadiansolar.com/wp-content/uploads/sites/3/2026/05/CS-Datasheet-TOPBiHiKu7_CS7N-TB-AG_v1.91_F43M_L4A_TX.pdf
[IM] installation manual of the same maker, US 3.3, July 2026          canadiansolar.com/wp-content/uploads/sites/3/2026/07/CS_Installation-Manual_PV-Modules_US-v3.3-EN.pdf
[AR] structural calculation of a tracker, Connecticut Siting Council, petition 1652, 2025, "Summary of DuraTrack HZ Solar Tracker"   portal.ct.gov
[NX] bifacial webinar of a tracker maker, 2020, slide 14               osti.gov/servlets/purl/1820397
(e)  not published: my estimate, a number to change"""
import math
import numpy as np

S = dict(
    # the module
    L=2384.0, W=1303.0, H=35.0, MASS=37.9,      # [DS] 2384 x 1303 x 35 mm, 37.9 kg
    FLANGE=30.0,                                # [DS] frame cross section A-A: 30 wide, 35 high
    T_FLANGE=1.8, T_WALL=1.2, CHAMBER=10.4,     # [DS] read off the same drawing, which is a vector drawing: +-0.2
    SHELF=25.5, GLASS_TOP=31.7, LIP=11.0, LIP_FLAT=6.0,  # [DS] the same: the front lip reaches 11.0 inwards, flat for 6, and ends on the glass, 3.3 under its top
    GLASS=2.0, FILL=0.9,                        # [DS] glass 2.0 in front, 2.0 behind; 0.9 of film and cells between them (e)
    HOLE_X=1262.0, HOLES=((400, 10, 7), (790, 10, 7), (1400, 14, 9)),  # [DS] mounting holes: spacing along y, length, width
    JBOX=(100.0, 27.0, 14.0), JBOX_X=(-415.0, 15.0, 415.0), PLUS=1,    # [DS] three split boxes on the middle line, read off the rear view; depth 14 and the side of the plus lead (e)
    # the tracker
    GAP=14.5,                                   # [AR] p. 3: module 51.30 in wide, module and clamp 51.87 in
    TUBE_D=125.0, TUBE_T=3.0,                   # [NX] round tube, 125 mm; wall (e)
    RAIL_W=105.0, RAIL_T=2.0, RAIL_L=460.0,     # [AR] p. 90: rail 432 x 105 x 62, pressed from 2.0 mm steel; here as long as clamp spacing plus clamp (e)
    RAIL_H=60.0,                                # [IM] p. 28: 65 +-5 between tube and frame; p. 29: rail height 50 +-10. 60 meets both
    PAD=90.0, DIP=16.0,                         # flat end of the rail that carries the frame, and how far the middle lies lower (e)
    # the clamps
    B=400.0, C=60.0,                            # [IM] p. 29: clamps at least 400 apart and 40 long; p. 24: 60 long on short rails
    REACH=11.5, PLATE=5.0,                      # [IM] p. 22: clamp reaches 11.5 over the frame, p. 19: at least 10 needed; at least 3 thick
    LEG=15.0, LEG_T=2.5, FOOT=12.0,             # leg in the gap between the frames; foot of the end clamp, distance from the bolt (e)
    LIFT=8.0, PARK=90.0,                        # how far an open clamp stands up, and how far out an end clamp waits before it is fitted (e)
    HOOK=0.0,                                   # 0 = flat clamp. 4.5 = a clamp with a hook that is too deep for this frame: it lands on the glass
    D=8.0, PITCH=1.25, TORQUE=18.0,             # [IM] p. 16: M8 with 16 to 20 Nm, p. 28: M8 x 1.25
    K=0.25,                                     # [AR] p. 68: torque = K x diameter x force, K = 0.25 for galvanized bolts
    MU=0.30,                                    # [AR] p. 99: 0.3 for galvanized steel; taken for steel on aluminium too (e)
)
FRAME = [(0.4, 0.1), (1, 0), (29.5, 0), (30, .4), (30, 1.4), (29.5, 1.8), (11.4, 1.8), (10.4, 2.8), (10.4, 23.6), (10.9, 24.1), (11.5, 24.1), (12, 24.6), (12, 25), (11.5, 25.5), (5.7, 25.5), (2.1, 25.2), (1.5, 25.8), (1.5, 31.6), (2.1, 32.2),
         (6, 31.8), (6.3, 32), (6.2, 32.3), (4.3, 33), (4, 33.5), (4.4, 33.8), (6.9, 33.6), (9.3, 32.9), (9.8, 32.5), (10, 31.9), (10.1, 31.7), (10.8, 31.7), (11, 32.2), (10.85, 32.95), (10.4, 33.6), (9.7, 34.05), (7.9, 34.6), (6, 34.92), (4.2, 35), (1, 35), (.3, 34.7), (0, 34), (0, 1)]
HOLLOW = [(1.2, 1.6), (9.2, 1.6), (9.2, 23.9), (1.2, 23.9)]         # the section of the frame, inwards and up: [DS] frame cross section A-A
CLAMPS = {1: (-1, -1), 2: (-1, 1), 3: (1, -1), 4: (1, 1)}           # number: side of the module (-1 mid clamp, 1 end clamp), end of the rail
SIDES = dict(left=(0, -1), right=(0, 1), near=(1, -1), far=(1, 1))
COLORS = dict(alu=(.80, .81, .82), glass=(.035, .055, .12), line=(.62, .66, .72), steel=(.66, .68, .70), zinc=(.52, .55, .58), clamp=(.90, .91, .92), bolt=(.30, .31, .33), dark=(.07, .07, .08), plus=(.80, .10, .08))


def sizes(**over):
    p = dict(S, **over); assert not set(over) - set(S), f"unknown size: {set(over) - set(S)}"
    p.update(XJ=(p["W"] + p["GAP"])/2, LAM=2*p["GLASS"] + p["FILL"], BACK=p["GLASS_TOP"] - 2*p["GLASS"] - p["FILL"], LEAD=p["PITCH"]/(2*math.pi)); return p


# ------------------------------------------------------------------ shapes. A piece is a dict: name, kind, mat, hit (it touches), and its numbers in mm
def box(name, x0, x1, y0, y1, z0, z1, mat="alu", hit=False, **k): (x0, x1), (y0, y1), (z0, z1) = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1)); return dict(name=name, kind="box", lo=(x0, y0, z0), hi=(x1, y1, z1), mat=mat, hit=hit, **k)
def rod(name, r, a, b, mat="bolt", hit=False, **k): return dict(name=name, kind="rod", r=r, a=a, b=b, mat=mat, hit=hit, **k)
def mesh(name, v, f, mat="alu", hit=False, **k): return dict(name=name, kind="mesh", v=np.asarray(v, float), f=np.asarray(f, int), mat=mat, hit=hit, **k)


def loft(rings, caps=True):
    """Closed skin over rings of equal length; every ring runs the same way round."""
    n = len(rings[0]); v = np.concatenate([np.asarray(r, float) for r in rings]); f = []
    for k in range(len(rings) - 1):
        for i in range(n): a, b = k*n + i, k*n + (i + 1) % n; f += [(a, b, b + n), (a, b + n, a + n)]
    if caps:
        for k, turn in ((0, True), (len(rings) - 1, False)):
            for t in ears(rings[k]): t = [k*n + i for i in t]; f.append(t[::-1] if turn else t)
    return outward(v, np.array(f))


def outward(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; return (v, f) if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() >= 0 else (v, f[:, ::-1])


def ears(ring):
    """Triangles of a flat ring by cutting ears."""
    r = np.asarray(ring, float); u = np.ptp(r, axis=0); keep = [i for i in range(3) if i != int(u.argmin())] if r.shape[1] == 3 else [0, 1]; q = r[:, keep]; idx = list(range(len(q))); cr = lambda a, b, c: (b[0] - a[0])*(c[1] - a[1]) - (b[1] - a[1])*(c[0] - a[0])
    flip = sum(cr((0, 0), q[i], q[(i + 1) % len(q)]) for i in range(len(q))) < 0; idx = idx[::-1] if flip else idx; out = []
    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(q[i], q[j], q[l]) <= 1e-9: continue
            if any(cr(q[i], q[j], q[m]) > -1e-9 and cr(q[j], q[l], q[m]) > -1e-9 and cr(q[l], q[i], q[m]) > -1e-9 for m in idx if m not in (i, j, l) and not any(np.allclose(q[m], q[n]) for n in (i, j, l))): continue
            out.append((i, j, l)); idx.pop(k); break
        else: idx.pop(0)
    out.append(tuple(idx)); return [t[::-1] for t in out] if flip else out


def bar(p, side, y0=None, y1=None, x0=None):
    """The real frame section along one side of the module, mitred; with y0, y1 a straight piece cut square, its section closed."""
    axis, s = SIDES[side]; hw, hl = p["W"]/2, p["L"]/2; V, F = [], []; n0 = 0
    if y0 is not None:                                              # the section with its hollow as one ring, joined by a cut
        k = 1; ring = FRAME[:k + 1] + [HOLLOW[0], HOLLOW[3], HOLLOW[2], HOLLOW[1], HOLLOW[0]] + FRAME[k:]; X = x0 if x0 is not None else s*hw
        return loft([[(X - s*a, y, z) for a, z in ring] for y in (y0, y1)])
    for ring in (FRAME, HOLLOW[::-1]):
        A, B = [], []
        for a, z in ring:
            if axis == 0: A.append((s*(hw - a), -(hl - a), z)); B.append((s*(hw - a), hl - a, z))
            else: A.append((-(hw - a), s*(hl - a), z)); B.append((hw - a, s*(hl - a), z))
        n = len(ring); V += A + B; F += [q for i in range(n) for q in ((n0 + i, n0 + (i + 1) % n, n0 + n + (i + 1) % n), (n0 + i, n0 + n + (i + 1) % n, n0 + n + i))]; n0 += 2*n
    v, f = np.array(V, float), np.array(F); low = [t for t in f if np.ptp(v[t][:, 2]) < 1e-9 and v[t][0, 2] < 1e-9][0]; a, b, c = v[low]; return v, (f if np.cross(b - a, c - a)[2] < 0 else f[:, ::-1])


def join(meshes):
    V, F, n = [], [], 0
    for v, f in meshes: V.append(v); F.append(np.asarray(f) + n); n += len(v)
    return np.concatenate(V), np.concatenate(F)


def block(x0, x1, y0, y1, z0, z1): return loft([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)] for z in (z0, z1)])


# ------------------------------------------------------------------ the parts
def frame_hits(p, side, x_face=None, length=None):
    """What touches of one frame bar. Every outer face belongs to one piece, the others stay 0.05 behind it, so that no seam catches."""
    axis, s = SIDES[side]; hw, hl = p["W"]/2, p["L"]/2; H = p["H"]; half = (length or p["L"])/2 if axis == 0 else hw - 0.1; face = x_face if x_face is not None else s*(hw if axis == 0 else hl); O = []
    def piece(n, a, b, z0, z1): u = (face - s*a, face - s*b); O.append(box(f"{side}_{n}", *u, -half, half, z0, z1, hit=True) if axis == 0 else box(f"{side}_{n}", -half, half, *u, z0, z1, hit=True))
    piece("flange", .05, p["FLANGE"], 0, p["T_FLANGE"]); piece("wall", 0, 1.5, .05, H - .05); piece("chamber", .05, p["CHAMBER"], .05, p["SHELF"]); piece("lip", .05, p["LIP_FLAT"], p["GLASS_TOP"], H)
    ring = [(6, 31.7), (6, 34.85), (7.9, 34.55), (9.7, 34), (10.85, 32.9), (11, 32.2), (11, 31.7)]; at = lambda a, u, z: (face - s*a, u, z) if axis == 0 else (u, face - s*a, z)
    O.append(mesh(f"{side}_bead", *loft([[at(a, u, z) for a, z in ring] for u in (-half, half)]), hit=True)); return O


def holes(p): return {f"hole_{gap}_{k}": (sx*p["HOLE_X"]/2, sy*gap/2, long, wide) for gap, long, wide in p["HOLES"] for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)), 1)}      # 4 of 14 x 9 and 8 of 10 x 7 mm


def slot(x, y, long, wide, z0, z1): r = wide/2; e = long/2 - r; ring = [(x + r*math.cos(a), y + math.copysign(e, math.sin(a)) + r*math.sin(a)) for a in np.linspace(.01, 2*math.pi + .01, 24, endpoint=False)]; return loft([[(a, b, z) for a, b in ring] for z in (z0, z1)])


def module_parts(p):
    hw, hl = p["W"]/2, p["L"]/2; P = [q for s in SIDES for q in frame_hits(p, s)]; P += [mesh("frame_look", *join([bar(p, s) for s in SIDES])), mesh("holes_look", *join([slot(*h, *z) for h in holes(p).values() for z in ((-.05, 0), (p["T_FLANGE"], p["T_FLANGE"] + .05))]), "dark")]
    P.append(box("glass", -hw + 2, hw - 2, -hl + 2, hl - 2, p["BACK"], p["GLASS_TOP"], "glass", True)); lines = []   # the pane: two sheets of glass and what lies between
    for z in (p["GLASS_TOP"], p["BACK"]):                             # gaps between the 132 half cells: 6 across, 2 x 11 along [DS]
        a, b = (z, z + .06) if z > 30 else (z - .06, z); lines += [block(x - 1, x + 1, -hl + 15, hl - 15, a, b) for x in (-424, -212, 0, 212, 424)] + [block(-hw + 16, hw - 16, y - t, y + t, a, b) for y, t in [(0, 7)] + [(s*(7 + 106.2*k), .7) for s in (-1, 1) for k in range(1, 11)]]
    P.append(mesh("cell_lines", *join(lines), "line")); bx, by, bz = p["JBOX"]
    for n, x in zip(("box_minus", "box_middle", "box_plus") if p["PLUS"] > 0 else ("box_plus", "box_middle", "box_minus"), p["JBOX_X"]): P.append(box(n, x - bx/2, x + bx/2, -by/2, by/2, p["BACK"] - bz, p["BACK"], "dark", True))
    z = p["BACK"] - 8
    for n, s, l in (("minus", -p["PLUS"], 200), ("plus", p["PLUS"], 360)):   # leads: 360 plus, 200 minus [DS]; only to look at
        x0 = s*(p["JBOX_X"][2] + bx/2); P += [rod(f"lead_{n}", 3, (x0, 0, z), (x0 + s*(l - 45)*.55, 0, z), "dark"), rod(f"plug_{n}", 8, (x0 + s*(l - 45)*.55, 0, z), (x0 + s*((l - 45)*.55 + 45), 0, z), "plus" if n == "plus" else "dark")]
    return P


def weigh(p):
    """Mass, centre of mass and inertia of the module. Glass and frame from their volume, the film and the cells take what is missing to the 37.9 kg of the data sheet."""
    area = lambda r: abs(sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(r, r[1:] + r[:1])))/2; cz = lambda r: sum((a[1] + b[1])*(a[0]*b[1] - b[0]*a[1]) for a, b in zip(r, r[1:] + r[:1]))/6/(sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(r, r[1:] + r[:1]))/2)
    A = area(FRAME) - area(HOLLOW); zc = (area(FRAME)*cz(FRAME) - area(HOLLOW)*cz(HOLLOW))/A; al = 2.70e-6; gw, gl = p["W"] - 4, p["L"] - 4; q = 9.0; parts = []
    for s in (-1, 1): parts += [(A*al*(p["L"] - 2*q), (s*(p["W"]/2 - q), 0, zc), (12, p["L"] - 2*q, 26)), (A*al*(p["W"] - 2*q), (0, s*(p["L"]/2 - q), zc), (p["W"] - 2*q, 12, 26))]
    frame = sum(m for m, _, _ in parts); glass = 2*p["GLASS"]*gw*gl*2.5e-6; bx, by, bz = p["JBOX"]; boxes = 0.10*3 + 0.15; parts += [(boxes/3, (x, 0, p["BACK"] - bz/2), p["JBOX"]) for x in p["JBOX_X"]]
    fill = p["MASS"] - frame - glass - boxes; parts.append((glass + fill, (0, 0, (p["BACK"] + p["GLASS_TOP"])/2), (gw, gl, p["LAM"]))); m = sum(q[0] for q in parts); c = sum(q[0]*np.array(q[1]) for q in parts)/m; I = np.zeros((3, 3))
    for q, at, size in parts: a, b, h = np.array(size)/1e3; r = (np.array(at) - c)/1e3; I += q*(np.diag([b*b + h*h, a*a + h*h, a*a + b*b])/12 + (r@r)*np.eye(3) - np.outer(r, r))
    return dict(mass=m, com=c, inertia=I, frame=frame, glass=glass, fill=fill, boxes=boxes, section=A)


def rail_look(p, x, y0=None):
    """The pressed rail: flat ends, dipped middle, skirts that sit on the round tube, and its strap."""
    R = p["TUBE_D"]/2; zt = -p["RAIL_H"] - R; t = p["RAIL_T"]; e = p["RAIL_L"]/2; sm = lambda a, b, u: (lambda w: w*w*(3 - 2*w))(min(max((u - a)/(b - a), 0), 1)); rings = []
    for y in np.unique(np.concatenate([np.linspace(-e, e, 47), np.linspace(-62, 62, 25), [] if y0 is None else [y0]])):
        if y0 is not None and y < y0: continue
        u = abs(y); w = 40 + (p["RAIL_W"]/2 - 40)*sm(40, 135, u); top = -p["DIP"]*(1 - sm(55, e - p["PAD"], u)); low = zt + math.sqrt(R*R - u*u) if u < 56 else zt + math.sqrt(R*R - 56*56) + (-22 - zt - math.sqrt(R*R - 56*56))*sm(72, 190, u); c = 5.0; o = []
        for sx, w_, t_, r in ((1, w, top, c), (0, w - t, top - t, c - t)):
            arc = [(w_ - r + r*math.sin(a), t_ - r + r*math.cos(a)) for a in np.linspace(0, math.pi/2, 4)]; q = [(-w_, low)] + [(-a, b) for a, b in arc[::-1]] + arc + [(w_, low)]; o += q if sx else q[::-1]
        rings.append([(x + a, y, b) for a, b in o])
    out = [loft(rings)]; th = np.radians(np.linspace(22, -202, 40)); out.append(loft([[(x + a, r*math.cos(q), zt + r*math.sin(q)) for a, r in ((-16.7, R + .2), (16.7, R + .2), (16.7, R + 3.3), (-16.7, R + 3.3))] for q in th])); return join(out)


def tracker_parts(p):
    P, xj = [], p["XJ"]; e = p["RAIL_L"]/2; w = p["RAIL_W"]/2; R = p["TUBE_D"]/2; zt = -p["RAIL_H"] - R; n = 48; ring = lambda x, r: [(x, r*math.cos(a), zt + r*math.sin(a)) for a in np.linspace(0, 2*math.pi, n, endpoint=False)]; X = 1150
    P.append(rod("tube", R, (-X, 0, zt), (X, 0, zt), "steel", True, look=False)); a, b, c, d = ring(-X, R), ring(X, R), ring(X, R - p["TUBE_T"]), ring(-X, R - p["TUBE_T"]); P.append(mesh("tube_look", *loft([a, b, c, d, a], caps=False), "steel"))
    for s, name in ((-1, "rail_left"), (1, "rail_right")):
        x = s*xj; P += [box(f"{name}_{q}", x - w, x + w, sorted((r*e, r*(e - p["PAD"])))[0], sorted((r*e, r*(e - p["PAD"])))[1], -10, 0, "zinc", True) for q, r in (("near", -1), ("far", 1))]
        P += [box(f"{name}_middle", x - 40, x + 40, -e + p["PAD"], e - p["PAD"], -p["DIP"] - 10, -p["DIP"], "zinc", True), mesh(f"{name}_look", *rail_look(p, x), "zinc"), mesh(f"{name}_slots", *join([slot(x + a*(p["GAP"] + p["W"] - p["HOLE_X"])/2, r*200, 16, 8, 0, .05) for a in (-1, 1) for r in (-1, 1)]), "dark")]      # slots for bolts from below, over the 400 mm holes (e)
        for r in (-1, 1): P += [mesh(f"{name}_strapbolt_{'near' if r < 0 else 'far'}", *hexagon(x - 26, 7.5, 52, "x", r*(R + 1.6)*math.cos(math.radians(20)), zt + (R + 1.6)*math.sin(math.radians(20))), "bolt")]
    face = -xj - p["GAP"]/2 - .1                                      # the long side of the module that lies there already
    for q in frame_hits(p, "right", x_face=face): q["name"] = q["name"].replace("right_", "neighbour_"); P.append(q)
    P += [mesh("neighbour_look", *bar(p, "right", -p["L"]/2, p["L"]/2, x0=face)), box("neighbour_glass", face - 220, face - 2, -p["L"]/2 + 2, p["L"]/2 - 2, p["BACK"], p["GLASS_TOP"], "glass", True)]; return P


def hexagon(x, r, h, axis="z", y=0.0, z=0.0, turn=0.0):
    pts = [(r*math.cos(turn + k*math.pi/3), r*math.sin(turn + k*math.pi/3)) for k in range(6)]; return loft([[(x + a, y + b, z + u) for a, b in pts] if axis == "z" else [(x + u, y + a, z + b) for a, b in pts] for u in (0, h)])


def clamp_parts(p, i):
    """Clamp i in its own frame: the bolt axis is x = y = 0, z = 0 the top of the frame it holds."""
    s = CLAMPS[i][0]; n = f"clamp_{i}"; c = p["C"]/2; g2 = p["GAP"]/2; t = p["LEG_T"]; tip = g2 + p["REACH"]; H = p["H"]; T = p["PLATE"]
    if s < 0: P = [box(n + "_plate", -tip, tip, -c, c, 0, T, "clamp", True), box(n + "_leg", g2 - t, g2, -c, c, -p["LEG"], 0, "clamp", True), box(n + "_leg_b", -g2 + .1, -g2 + .1 + t, -c, c, -p["LEG"], 0, "clamp", True)]
    else: P = [box(n + "_plate", -tip, p["FOOT"] + t/2, -c, c, 0, T, "clamp", True), box(n + "_leg", -g2, -g2 + t, -c, c, -p["LEG"], 0, "clamp", True), box(n + "_foot", p["FOOT"] - t/2, p["FOOT"] + t/2, -c, c, -H, 0, "clamp", True)]
    if p["HOOK"]: P.append(box(n + "_hook", -s*tip, -s*(tip + 2), -c, c, -p["HOOK"], T, "clamp", True))
    return P


def bolt_parts(p, i):
    """Bolt i in its own frame: z = 0 is the underside of its head. The head presses on the clamp through one point, _seat, that carries the friction of head and thread."""
    n = f"bolt_{i}"; b = -p["PLATE"] - p["H"] - 14; f = lambda r, z0, z1: loft([[(r*math.cos(a), r*math.sin(a), z) for a in np.linspace(0, 2*math.pi, 24, endpoint=False)] for z in (z0, z1)])
    look = join([f(8.9, 0, 1.6), hexagon(0, 13/math.sqrt(3), 6.5, z=1.6), f(4, b, 0)]); return [mesh(n + "_look", *look, "bolt"), rod(n + "_head", 8.9, (0, 0, .1), (0, 0, 8.1), "bolt", True, look=False), rod(n + "_shank", 4, (0, 0, b + 14), (0, 0, 0), "bolt", True, look=False), dict(name=n + "_seat", kind="ball", r=5, at=(0, 0, 5), mat="bolt", hit=False, seat=True)]


def holds(p):
    """Places to hold the module by, in its own frame: two on one long side of the frame, four on the glass for suction cups (e)."""
    return dict(edge_a=(p["W"]/2 - 5, -600, 17), edge_b=(p["W"]/2 - 5, 600, 17), **{f"cup_{k}": (x, y, p["GLASS_TOP"]) for k, (x, y) in enumerate(((-400, -500), (400, -500), (400, 500), (-400, 500)), 1)})


# ------------------------------------------------------------------ MuJoCo
g = lambda *v: " ".join(f"{x:.7g}" for x in v)
mm = lambda v: g(*(np.asarray(v, float).ravel()/1e3))


def geom(q, off=(0, 0, 0)):
    o = np.array(off, float); c = "hit" if q["hit"] else "look"; look = q.get("look", q["kind"] != "mesh" and not q["name"].startswith(tuple(f"{s}_" for s in SIDES) + ("neighbour_flange", "neighbour_wall", "neighbour_chamber", "neighbour_lip", "rail_"))); m = f'material="{q["mat"]}"'
    if q.get("seat"): return f'<geom name="{q["name"]}" class="look" type="sphere" size="{mm(q["r"])}" pos="{mm(q["at"] + o)}" group="4" {m}/>'
    grp = ' group="3"' if q["hit"] and not look or (q["hit"] and q["kind"] == "mesh") else ""
    if q["kind"] == "box": lo, hi = np.array(q["lo"]), np.array(q["hi"]); return f'<geom name="{q["name"]}" class="{c}" type="box" size="{mm((hi - lo)/2)}" pos="{mm((lo + hi)/2 + o)}" {m}{grp}/>'
    if q["kind"] == "rod": return f'<geom name="{q["name"]}" class="{c}" type="{"cylinder" if q["hit"] or q["r"] > 5 else "capsule"}" size="{mm(q["r"])}" fromto="{mm(q["a"] + o)} {mm(q["b"] + o)}" {m}{grp}/>'
    return f'<geom name="{q["name"]}" class="{c}" type="mesh" mesh="{q["name"]}" pos="{mm(o)}" {m}{grp}/>'


def mjcf(dt=0.001, module=(0, 0, 0, 0), extra="", world="", keys="", **over):
    """The scene as MJCF text. dt: time step; the contacts are set to twice that. module: where the module starts, in mm and degrees of yaw from its seated place. over: any size of S."""
    p = sizes(**over); W = weigh(p); I = W["inertia"]; M, T = module_parts(p), tracker_parts(p); cl = {i: (clamp_parts(p, i), bolt_parts(p, i)) for i in CLAMPS}; J = "\n        "; tc = 2*dt; sol = f'solref="{tc:g} 1" solimp="0.99 0.9995 0.00005"'; hard = sol.replace("0.9995", "0.9999") if dt < .0015 else sol
    assets = [f'<mesh name="{q["name"]}" vertex="{mm(q["v"])}" face="{" ".join(map(str, q["f"].ravel()))}"{"" if q["hit"] else chr(32) + "inertia=" + chr(34) + "shell" + chr(34)}/>' for q in M + T + [r for a, b in cl.values() for r in a + b] if q["kind"] == "mesh"]
    mats = "".join(f'<material name="{n}" rgba="{g(*c, 1)}" specular="{.7 if n in ("alu", "clamp", "steel", "zinc") else .5}" shininess="{.75 if n == "glass" else .5}"{" reflectance=" + chr(34) + "0.12" + chr(34) if n == "glass" else ""}/>' for n, c in COLORS.items()); bodies = ""
    for i, (s, r) in CLAMPS.items():
        x, y = s*p["XJ"], r*p["B"]/2; a, b = cl[i]; up = p["LIFT"] + 4; pos = lambda z: f'pos="{mm((0, 0, z))}"' if s > 0 else f'pos="{mm((x, y, z))}"'
        two = f'''<body name="clamp_{i}" {pos(p["H"])}><inertial mass="0.045" pos="0 0 0" diaginertia="2e-5 2e-5 3e-5"/><joint name="clamp_{i}" type="slide" axis="0 0 1" range="{mm((-p["H"] - 1, up))}" stiffness="60" springref="0.09" damping="4" armature="0.5" solreflimit="{tc:g} 1"/>
          {(J + "  ").join(geom(q) for q in a)}</body>
        <body name="bolt_{i}" {pos(p["H"] + p["PLATE"])}><inertial mass="0.045" pos="0 0 -0.02" diaginertia="2.5e-5 2.5e-5 8e-7"/><joint name="bolt_{i}_down" type="slide" axis="0 0 1" range="{mm((-p["H"] - 1, up))}" armature="0.5" solreflimit="{tc:g} 1"/><joint name="bolt_{i}" type="hinge" axis="0 0 1" armature="{.002*max(1, dt/1e-3)**2:g}" damping="0.002" frictionloss="0.2" limited="false"/>
          {(J + "  ").join(geom(q) for q in b)}</body>'''
        bodies += J + (two if s < 0 else f'<body name="holder_{i}" pos="{mm((x, y, 0))}"><inertial mass="0.03" pos="0 0 -0.01" diaginertia="1e-6 1e-6 1e-6"/><joint name="holder_{i}" type="slide" axis="1 0 0" range="{mm((-15, p["PARK"] + 5))}" damping="20" frictionloss="10" armature="0.2"/>\n        {two}</body>')
    seat = p["K"]*p["D"] - p["LEAD"]; no = "".join(f'<exclude body1="clamp_{i}" body2="bolt_{i}"/><exclude body1="tracker" body2="bolt_{i}"/>' for i in CLAMPS); x, y, z, yaw = module; h = math.radians(yaw)/2
    return f'''<mujoco model="solar_clamp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt:g}" integrator="implicitfast" cone="elliptic" impratio="100"/>
  <default>
    <default class="hit"><geom condim="3" friction="{p["MU"]:g} 0.002 0.0001" {sol}/></default>
    <default class="look"><geom contype="0" conaffinity="0" group="1"/></default>
  </default>
  <asset>
    {mats}
    {(chr(10) + "    ").join(assets)}
  </asset>
  <worldbody>
    <body name="tracker">
        {J.join(geom(q) for q in T)}{bodies}
    </body>
    <body name="module" pos="{mm((x, y, z))}" quat="{g(math.cos(h), 0, 0, math.sin(h))}">
        <freejoint name="module"/><inertial mass="{W["mass"]:.6g}" pos="{mm(W["com"])}" fullinertia="{g(I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])}"/>
        {J.join(geom(q) for q in M)}
        {J.join(f'<site name="{n}" pos="{mm(v)}" size="0.004" group="4"/>' for n, v in dict(holds(p), **{n: (x, y, 0) for n, (x, y, _, _) in holes(p).items()}).items())}
    </body>{world}
  </worldbody>
  <contact>
    {"".join(f'<pair name="seat_{i}" geom1="bolt_{i}_seat" geom2="clamp_{i}_plate" condim="4" friction="{seat/1e3:.6g} {seat/1e3:.6g} {seat/1e3:.6g} 0.0001 0.0001" {hard}/>' for i in CLAMPS)}
    {no}
  </contact>
  <tendon>
    {"".join(f'<fixed name="thread_{i}"><joint joint="bolt_{i}_down" coef="1"/><joint joint="bolt_{i}" coef="{-p["LEAD"]/1e3:.9g}"/></fixed>' for i in CLAMPS)}
  </tendon>
  <equality>
    {"".join(f'<tendon name="thread_{i}" tendon1="thread_{i}" {hard}/>' for i in CLAMPS)}{extra}
  </equality>
  <actuator>
    {"".join(f'<velocity name="driver_{i}" joint="bolt_{i}" kv="5" ctrlrange="-60 60" forcerange="{-p["TORQUE"]:g} {p["TORQUE"]:g}"/>' for i in CLAMPS)}
  </actuator>
  <keyframe>{keys}</keyframe>
</mujoco>
'''


def set_clamps(m, d, lift=None, park=None, which=(1, 2, 3, 4), **over):
    """Puts the clamps where you want them: lift mm over the frame (default: open), the end clamps park mm away from it (default: not fitted yet)."""
    p = sizes(**over); lift = p["LIFT"] if lift is None else lift; park = p["PARK"] if park is None else park; q = lambda n, v: d.qpos.__setitem__(m.joint(n).qposadr[0], v)
    for i in which: q(f"clamp_{i}", lift/1e3); q(f"bolt_{i}_down", lift/1e3); q(f"bolt_{i}", lift/p["LEAD"]); i > 2 and q(f"holder_{i}", park/1e3)


# ------------------------------------------------------------------ USD for Isaac Sim, plain UsdPhysics with a few PhysX settings. Written as text, no USD library needed
def usda(lift=0.0, target=-10.0, park=0.0, module=(0, 0, 0, 0), hz=500, scene=True, LINK=20.0, **over):
    """The same parts, masses and touching shapes. The bolts are drives: a clamp pulls with at most TORQUE / (K x D) = 9,000 N towards its target. target -10 mm = closed, +8 = open.
    A clamp link weighs LINK = 20 kg here: PhysX passes only about 1,000 N through a light part that stands between a drive and the 38 kg module. The clamps ride on the tracker, the robot does not feel it.
    lift, park: where clamps and end clamps stand at the start, in mm. The tracker is one articulation with six joints: clamp_1 .. clamp_4, holder_3, holder_4. The module is a free body."""
    p = sizes(**over); W = weigh(p); root = "/solar_clamp"; t3 = lambda v: "(" + ", ".join(f"{x:.7g}" for x in v) + ")"; m3 = lambda v: t3([x/1e3 for x in v]); ind = lambda s: s.replace("\n", "\n    "); force = p["TORQUE"]/(p["K"]*p["D"])*1e3
    def prim(q, off=(0, 0, 0)):
        o = np.array(off, float); hidden = q["hit"] and (q["kind"] == "mesh" or q.get("look") is False or q["name"].startswith(tuple(f"{s}_" for s in SIDES) + ("neighbour_flange", "neighbour_wall", "neighbour_chamber", "neighbour_lip", "rail_"))); api = ["MaterialBindingAPI"] + (["PhysicsCollisionAPI", "PhysxCollisionAPI"] if q["hit"] else []) + (["PhysicsMeshCollisionAPI"] if q["hit"] and q["kind"] == "mesh" else [])
        head = f'"{q["name"]}" (prepend apiSchemas = [{", ".join(chr(34) + a + chr(34) for a in api)}])'; tail = f'\n    rel material:binding = <{root}/materials/{q["mat"]}>' + (f'\n    rel material:binding:physics = <{root}/materials/contact>\n    float physxCollision:contactOffset = 0.002\n    float physxCollision:restOffset = 0' if q["hit"] else "") + ('\n    uniform token purpose = "guide"' if hidden else "")
        if q["kind"] == "box": lo, hi = np.array(q["lo"]), np.array(q["hi"]); return f'def Cube {head}\n{{\n    double size = 1\n    double3 xformOp:translate = {m3((lo + hi)/2 + o)}\n    float3 xformOp:scale = {m3(hi - lo)}\n    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]{tail}\n}}'
        if q["kind"] == "rod": a, b = np.array(q["a"], float), np.array(q["b"], float); return f'def Cylinder {head}\n{{\n    uniform token axis = "{"XYZ"[int(np.abs(b - a).argmax())]}"\n    double radius = {q["r"]/1e3:.7g}\n    double height = {np.abs(b - a).max()/1e3:.7g}\n    double3 xformOp:translate = {m3((a + b)/2 + o)}\n    uniform token[] xformOpOrder = ["xformOp:translate"]{tail}\n}}'
        return f'def Mesh {head}\n{{\n    point3f[] points = [{", ".join(m3(v + o) for v in q["v"])}]\n    int[] faceVertexCounts = [{", ".join("3" for _ in q["f"])}]\n    int[] faceVertexIndices = [{", ".join(map(str, q["f"].ravel()))}]\n    uniform token subdivisionScheme = "none"' + ('\n    uniform token physics:approximation = "convexHull"' if q["hit"] else "") + f"{tail}\n}}"
    def body(name, at, mass, com, I, prims, yaw=0.0):
        w, V = np.linalg.eigh(I); V = V*np.sign(np.linalg.det(V)); k = 0.5*math.sqrt(max(1 + np.trace(V), 1e-12)); q = (k, (V[2, 1] - V[1, 2])/(4*k), (V[0, 2] - V[2, 0])/(4*k), (V[1, 0] - V[0, 1])/(4*k))
        if 1 + np.trace(V) < 1e-3:                                   # half a turn: take the axis from the diagonal
            a = np.sqrt(np.maximum((np.diag(V) + 1)/2, 0)); i = int(a.argmax()); a = V[:, i] + np.eye(3)[i]; a /= np.linalg.norm(a); q = (0, *a)
        h = math.radians(yaw)/2; J = "\n".join(prims); return f'def Xform "{name}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"])\n{{\n    double3 xformOp:translate = {m3(at)}\n    quatf xformOp:orient = {t3((math.cos(h), 0, 0, math.sin(h)))}\n    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]\n    float physics:mass = {mass:.6g}\n    point3f physics:centerOfMass = {m3(com)}\n    float3 physics:diagonalInertia = {t3(w)}\n    quatf physics:principalAxes = {t3(q)}\n    int physxRigidBody:solverPositionIterationCount = 64\n    float physxRigidBody:sleepThreshold = 0\n    float physxRigidBody:maxDepenetrationVelocity = 0.5\n    {ind(J)}\n}}'
    def slide(name, a, b, axis, at, lo, hi, k, c, f, to):
        return f'def PhysicsPrismaticJoint "{name}" (prepend apiSchemas = ["PhysicsDriveAPI:linear"])\n{{\n    rel physics:body0 = <{root}/tracker/{a}>\n    rel physics:body1 = <{root}/tracker/{b}>\n    uniform token physics:axis = "{axis}"\n    point3f physics:localPos0 = {m3(at)}\n    quatf physics:localRot0 = (1, 0, 0, 0)\n    point3f physics:localPos1 = (0, 0, 0)\n    quatf physics:localRot1 = (1, 0, 0, 0)\n    float physics:lowerLimit = {lo/1e3:g}\n    float physics:upperLimit = {hi/1e3:g}\n    bool physics:collisionEnabled = 1\n    uniform token drive:linear:physics:type = "force"\n    float drive:linear:physics:stiffness = {k:g}\n    float drive:linear:physics:damping = {c:g}\n    float drive:linear:physics:maxForce = {f:g}\n    float drive:linear:physics:targetPosition = {to/1e3:g}\n}}'
    small = np.diag([5e-4, 5e-4, 4e-4])*LINK; links = [body("base", (0, 0, 0), 60, (0, 0, -122), np.diag([20.0, 20, 20]), [prim(q) for q in tracker_parts(p)])]; joints = [f'def PhysicsFixedJoint "to_world"\n{{\n    rel physics:body1 = <{root}/tracker/base>\n    point3f physics:localPos0 = (0, 0, 0)\n    quatf physics:localRot0 = (1, 0, 0, 0)\n    point3f physics:localPos1 = (0, 0, 0)\n    quatf physics:localRot1 = (1, 0, 0, 0)\n}}']; up = p["LIFT"] + 4
    for i, (s, r) in CLAMPS.items():
        x, y = s*p["XJ"], r*p["B"]/2; a = "base"; at = (x, y, p["H"])
        if s > 0: links.append(body(f"holder_{i}", (x + park, y, 0), LINK, (0, 0, -10), small, [])); joints.append(slide(f"holder_{i}", "base", f"holder_{i}", "X", (x, y, 0), -15, p["PARK"] + 5, 2e4, 400, 30, -5 if park < 1 else park)); a = f"holder_{i}"; at = (0, 0, p["H"])
        links.append(body(f"clamp_{i}", (x + (park if s > 0 else 0), y, p["H"] + lift), LINK, (0, 0, 0), small, [prim(q) for q in clamp_parts(p, i)] + [prim(q, (0, 0, p["PLATE"])) for q in bolt_parts(p, i) if q["kind"] != "ball" and not q["name"].endswith("_shank")])); joints.append(slide(f"clamp_{i}", a, f"clamp_{i}", "Z", at, -p["H"] - 1, up, 2e6, 4e4, force, target))
    x, y, z, yaw = module; mats = "\n".join(f'def Material "{n}"\n{{\n    token outputs:surface.connect = <{root}/materials/{n}/s.outputs:surface>\n    def Shader "s"\n    {{\n        uniform token info:id = "UsdPreviewSurface"\n        color3f inputs:diffuseColor = {t3(c)}\n        float inputs:metallic = {.6 if n in ("alu", "clamp", "steel", "zinc") else 0}\n        float inputs:roughness = {.12 if n == "glass" else .45}\n        token outputs:surface\n    }}\n}}' for n, c in COLORS.items())
    mats += f'\ndef Material "contact" (prepend apiSchemas = ["PhysicsMaterialAPI"])\n{{\n    float physics:staticFriction = {p["MU"]}\n    float physics:dynamicFriction = {p["MU"]}\n    float physics:restitution = 0\n}}'; Q = "\n".join(links); J = "\n".join(joints)
    world = f'def PhysicsScene "physicsScene" (prepend apiSchemas = ["PhysxSceneAPI"])\n{{\n    vector3f physics:gravityDirection = (0, 0, -1)\n    float physics:gravityMagnitude = 9.81\n    uint physxScene:timeStepsPerSecond = {hz}\n    uniform token physxScene:solverType = "TGS"\n}}\n' if scene else ""
    return f'''#usda 1.0
(
    defaultPrim = "solar_clamp"
    doc = "One framed solar module on a piece of single-axis tracker: tube, two rails, two mid clamps, two end clamps. Metres, kilograms. Made by solar_clamp.py. CC0."
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)
{world}def Xform "solar_clamp"
{{
    def Scope "materials"
    {{
        {ind(ind(mats))}
    }}
    def Xform "tracker" (prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"])
    {{
        bool physxArticulation:enabledSelfCollisions = 1
        int physxArticulation:solverPositionIterationCount = 64
        {ind(ind(Q))}
        def Scope "joints"
        {{
            {ind(ind(ind(J)))}
        }}
    }}
    {ind(body("module", (x, y, z), W["mass"], W["com"], W["inertia"], [prim(q) for q in module_parts(p)], yaw))}
}}
'''


# ------------------------------------------------------------------ is it mounted right? For a reward, a success check or a check before the next step
def check_mount(m, d, need_force=2000.0, forces=True, **over):
    """Looks at the module and the four clamps and says what is wrong. Returns dict(ok, faults, clamps, holes_off); faults are (name, clamp number or 0, words). Lengths in mm, forces in N.
    holes_off: how far the worst of the four 400 mm holes stands beside its slot in the rail, along the tube and along the rail, for trackers that bolt from below."""
    import mujoco as mj
    p = sizes(**over); b = m.body("module").id; t = m.body("tracker").id; Rt = d.xmat[t].reshape(3, 3); R = Rt.T@d.xmat[b].reshape(3, 3); o = Rt.T@(d.xpos[b] - d.xpos[t])*1e3; at = lambda *q: o + R@np.array(q, float); F, C = [], {}; add = lambda n, i, w: F.append((n, i, w)); load = {i: [0.0, 0.0] for i in CLAMPS}
    if forces:
        f = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]; n = [m.geom(int(q)).name for q in c.geom]; b2 = [m.geom_bodyid[int(q)] for q in c.geom]
            if b not in b2: continue
            w = n[1 - b2.index(b)]
            if w.startswith("clamp_"): mj.mj_contactForce(m, d, k, f); load[int(w[6])][n[b2.index(b)] == "glass"] += abs(f[0])*(abs(c.frame[2]) > .7 or n[b2.index(b)] == "glass")
    if R[2, 2] < .8: add("upside_down", 0, "the glass looks down")
    turned = (R[0, 0] < 0); s_ = -1 if turned else 1
    if turned: add("turned", 0, "turned by 180 degrees: the plus lead comes out on the wrong side")
    for i, (s, r) in CLAMPS.items():
        q = d.xpos[m.body(f"clamp_{i}").id]; q = Rt.T@(q - d.xpos[t])*1e3; bolt = Rt.T@(d.xpos[m.body(f"bolt_{i}").id] - d.xpos[t])*1e3; y = [s_*(q[1] + u - o[1]) for u in (-p["C"]/2, p["C"]/2)]; edge = [at(s*s_*p["W"]/2, v, p["H"]) for v in y]; low = at(s*s_*p["W"]/2, s_*(r*(p["RAIL_L"] - p["PAD"])/2 - o[1]), 0)
        tip = q[0] - s*(p["GAP"]/2 + p["REACH"]); over_ = min(-s*(tip - e[0]) for e in edge); air = q[2] - max(e[2] for e in edge); x0, x1 = sorted((low[0], low[0] - s*p["FLANGE"])); rail = min(x1, s*p["XJ"] + p["RAIL_W"]/2) - max(x0, s*p["XJ"] - p["RAIL_W"]/2); top = max(q[2] + p["PLATE"], bolt[2] + 8.1 if x0 - 9 < bolt[0] < x1 + 9 else -99)
        c = C[i] = dict(overlap=over_, air=air, height=low[2], support=rail, force=load[i][0], on_glass=load[i][1]); under = q[0] + p["GAP"]/2 + p["REACH"] > x0 and q[0] - p["GAP"]/2 - p["REACH"] < x1 if s < 0 else q[0] - p["GAP"]/2 - p["REACH"] < x1
        if low[2] > 2 and under and q[2] < low[2] + 1: add("frame_on_clamp", i, f"the frame lies on the clamp, {low[2]:.0f} mm over the rail"); continue
        if low[2] < -2 or rail < 0: add("off_rail", i, "the frame has slipped off the rail"); continue
        if low[2] > .6: add("not_down", i, f"the frame stands {low[2]:.1f} mm over the rail")
        if rail < 15: add("little_rail", i, f"only {rail:.0f} mm of the frame lie on the rail, 15 needed")
        if load[i][1] > 1 or (p["HOOK"] and over_ > p["LIP"] - .5 and air > .3 and air < p["HOOK"] - 1): add("clamp_on_glass", i, f"the clamp presses on the glass with {load[i][1]:.0f} N"); continue
        if over_ < -30: add("clamp_not_fitted", i, "no clamp there yet"); continue
        if over_ <= 0: add("clamp_missed", i, "the clamp does not reach the frame"); continue
        if over_ < 10: add("not_home", i, f"the clamp holds {over_:.1f} mm of the frame, 10 needed")
        if air > .3 or (forces and load[i][0] < need_force): add("clamp_open", i, f"the clamp is not tight: {air:.1f} mm of air, {load[i][0]:.0f} N")
    slots = [(s*p["XJ"] - s*(p["GAP"] + p["W"] - p["HOLE_X"])/2, r*200.0) for s in (-1, 1) for r in (-1, 1)]; off = [min((at(x, y, 0)[:2] - np.array(q) for q in slots), key=lambda v: float(v@v)) for n, (x, y, _, _) in holes(p).items() if "_400_" in n]; off = max(off, key=lambda v: float(v@v))
    lies = [q for q in F if q[0] in ("upside_down", "turned", "off_rail", "frame_on_clamp")]
    if any(q[0] in ("off_rail", "frame_on_clamp") for q in lies): F = lies    # it does not lie on the rails: the clamps cannot be judged
    return dict(ok=not F, faults=F, clamps=C, holes_off=tuple(off.round(2)))


def keyframes(m, p):
    """Three places to start from: over the tracker with the clamps open, let down with the clamps open, and tight."""
    import mujoco as mj
    d = mj.MjData(m); a = m.joint("module").qposadr[0]; K = []; key = lambda n: K.append(f'<key name="{n}" qpos="{" ".join(f"{v:.10g}" for v in d.qpos)}"/>'); set_clamps(m, d); d.qpos[a:a + 3] = [.020, 0, .075]; key("above"); d.qpos[a:a + 3] = 0; key("placed"); mj.mj_resetData(m, d); set_clamps(m, d, 0.0, 0.0)
    for k in range(3000): d.ctrl[:] = -4; mj.mj_step(m, d)
    d.ctrl[:] = 0
    for k in range(300): mj.mj_step(m, d)
    key("tight"); return "".join(K)


if __name__ == "__main__":
    w = weigh(sizes()); print(f"frame section {w['section']:.0f} mm2, frame {w['frame']:.2f} kg, glass {w['glass']:.2f} kg, film and cells {w['fill']:.2f} kg, boxes and leads {w['boxes']:.2f} kg, together {w['mass']:.2f} kg; centre of mass {w['com'].round(2)} mm; inertia {np.diag(w['inertia']).round(3)} kg m2")
    import mujoco as mj
    open("solar_clamp.xml", "w").write(mjcf(keys=keyframes(mj.MjModel.from_xml_string(mjcf()), sizes()))); open("solar_clamp.usda", "w").write(usda())
