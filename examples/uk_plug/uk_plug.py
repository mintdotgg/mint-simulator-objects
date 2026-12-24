"""uk_plug.py: a UK three-pin mains plug (type G) and a single wall socket with safety shutters, as MJCF for MuJoCo and USD for Isaac Sim. CC0.
A SIMULATION OBJECT, NOT AN ELECTRICAL PRODUCT: never make a real plug or socket from these numbers.

What moves: one shutter plate and six sprung contacts. The lower edge of the long earth pin runs down a ramp and pushes the shutters off the line and
neutral holes, then the pins spread the contacts. Nothing snaps into place by a rule; every force comes from contact.

Frame, for the plug and for the socket: x goes into the wall, z is up, y is to the left for somebody who faces the wall. The face of the socket is x = 0,
the origin is the middle between the earth pin and the line through the other two. When the plug is fully in, both frames are the same.
Sizes here in mm, the files in metres.

    python uk_plug.py            writes uk_plug.xml and uk_plug.usda (the plug lies on a table in front of the socket, pins up) and uk_plug_in.xml (plugged in)
    python hand.py               writes uk_plug_hand.xml (a soft hand holds the plug; its slider pushes it in)

    left_mm(p, R)                millimetres left to go, 0 when the plug is fully in: the reward-like signal
    status(m, d)                 the same for MuJoCo in one line: "IN: 0.0 mm left, shutters 100 % open, touching earth, line, neutral"
    random_plug(rng), random_socket(rng)       another plug or socket from the range that is allowed

Sources (the standard is sold by BSI; these public papers quote its limits):
 [1] GlobTek R-UK-3, report WTX23D10218935Z002, PDF p. 4, 10, 11        https://www.globtek.info/certs/R-Blades/R-UK-3%20WTX23D10218935Z002-Report%E6%AD%A3%E6%9C%AC_exp_1931.pdf
 [2] Report SP2207110P01, table p. 8 and 10, drawing p. 11, gauge p. 4  https://m.media-amazon.com/images/I/81WHNKZzftL.pdf
 [3] Report ATSP211209711, PDF p. 9, 10                                https://m.media-amazon.com/images/I/A1t8o-Y4CtL.pdf
 [4] Legrand socket, report ARLI-ESH-P25061450, PDF p. 10, 11, 21       https://assets.legrand.com/pim/Certif/LGHJKTBFRA.PDF
 [5] Legrand socket, report 200302309SHA-001, PDF p. 12, 13, 14, 28     https://assets.legrand.com/general/mediagrp/certif/lgqsazgzll.pdf
 [6] FatallyFlawed, submission to the IET, PDF p. 7, 10, 17             https://www.fatallyflawed.org.uk/IET_submission.pdf
 [7] FatallyFlawed, references (a real socket measured)                https://www.fatallyflawed.org.uk/html/references.html
"""
import math
from types import SimpleNamespace as Part
import numpy as np

# ---------------------------------------------------------------- PLUG: limits of BS 1363-1, clause 12.2, as printed in [1] [2] [3]; [6] p. 17 has the same for the pins
LIMITS = dict(                  # the letters are those of the drawing in [2] p. 11. The model takes the middle; random_plug() draws from the whole range
    E=(11.05, 11.18),           # line and neutral pin: sideways from the middle of the earth pin
    F=(22.10, 22.36),           # earth pin: above the line and neutral pins
    G=(6.22, 6.48),             # line, neutral: width
    N=(3.90, 4.05),             # line, neutral: thickness
    O=(17.20, 18.20),           # line, neutral: length from the face
    H=(3.90, 4.05),             # earth: thickness
    K=(7.80, 8.05),             # earth: height
    I=(22.23, 23.23),           # earth: length from the face, so 5 mm longer than the others
    J=(1.35, 1.85),             # length of the chamfers at the pin ends (J, P, S)
    R=(1.20, 2.00))             # thickness left at the very end
SLEEVE = 9.0                    # insulated sleeve of line and neutral: at most 9.5; 8.7 to 9.2 measured in [1] [2] [3]
SIDE, TOP, FOOT = 24.4, 22.8, 24.1      # body: half width (at most 25.37), top and bottom edge from the origin (top at most 34.6 over the line pins; here 33.9). Measured in [1] [2] [3]: 20.1 to 24.5 and 30.0 to 33.9
CORNER = (15.0, 8.0)            # radius of the upper corners (at least 15) and of the lower ones (own; the edge stays 9.5 or more from the pins)
BASE = 9.0                      # thickness of the wide part (own; at least 6.35)
GRIP = (15.0, -17.0, 16.0, 24.0)        # the part a gripper holds: half width, bottom, top, back (own). Flat and parallel, 30 mm wide, 15 mm deep

# ---------------------------------------------------------------- SOCKET
HOLES = dict(line=(7.1, 4.7), earth=(4.6, 8.6))         # openings, width and height: at most 7.2 x 4.8 and 4.8 x 8.8; measured 7.1 x 4.7 and 4.6 x 8.6 in [4] p. 10
HOLE_RANGE = dict(line=((7.0, 7.2), (4.4, 4.8)), earth=((4.6, 4.8), (8.5, 8.8)))         # smallest measured in [4] [5] (7.0: ours) up to the limit
PLATE, PLATE_T = 86.0, 9.0      # face plate: at least 82.5, measured 85 to 86 in [4] [5]; thickness own
SCREWS = 60.3                   # fixing screws, middle to middle [4] p. 11, [5] p. 13
TOUCH, FLAT = 12.1, 14.8        # line and neutral contacts of one real socket [7]: first touch and full grip, behind the face. Allowed for the first touch: 9.6 to 12.2 [7], at least 9.6 [4] [5]
FLAT_E = 16.0                   # full grip of the earth contact (own): it must touch before line and neutral do, [4] p. 10, clause 10.1

# ---------------------------------------------------------------- NOT PUBLISHED, our choice. The mechanism is the common one of [6] p. 7: the lower surface of the earth pin depresses a cam that is connected to the shutters
WALL, TUNNEL = 3.0, 5.0         # thickness of the face at the earth hole, and round the line and neutral holes
SHUTTER = (5.1, 7.1)            # the shutters lie this deep
OPEN = 5.6                      # travel of the shutters, down
RAMP, NOSE = (3.1, 7.8), 1.2    # the ramp under the earth hole begins this deep, its round nose has its top this deep; radius of the nose
LAP = 0.75                      # how far the shut shutters reach over the upper edge of the line and neutral holes
TABLE = 150.0                   # the table of uk_plug.xml and uk_plug.usda, this far under the socket
SQUEEZE = 0.5                   # how far a middle pin pushes each contact back
P0 = dict(
    pull_N=25.0,                # the pull that takes the plug out: six contacts, each pressing with pull_N/(6 grip_mu) = 16.7 N. Allowed at most 36 N; one real socket stayed under 30 N [5] p. 28
    grip_mu=0.25,               # friction, brass on brass
    wall_mu=0.25,               # friction, pins on the plastic face
    shutter_N=2.0,              # spring of the shutters when shut; half as much more when open
    shutter_mu=0.20,            # friction, earth pin on the ramp
    plug_kg=0.075)              # a real plug weighs 45 to 100 g without its cord [6] p. 10
RANGE = dict(pull_N=(12.0, 34.0), grip_mu=(0.20, 0.30), wall_mu=(0.15, 0.35), shutter_N=(1.0, 4.0), shutter_mu=(0.15, 0.30), plug_kg=(0.045, 0.100))      # plausible values for training; only the top of pull_N, which keeps the pull under 36 N, and plug_kg have a source

MID = {k: (a + b)/2 for k, (a, b) in LIMITS.items()}
ZE, ZL, YL = MID["F"]/2, -MID["F"]/2, MID["E"]          # middle of the earth hole, of the other two holes, and their distance sideways: line at -y, neutral at +y
ENDS = np.array([[MID["I"], 0, ZE], [MID["O"], -YL, ZL], [MID["O"], YL, ZL]])          # ends of the pins earth, line, neutral of the middle plug
NAMES = ("earth", "line", "neutral")


# ================================================================ is it in?
def left_mm(p, R):
    """Millimetres left to go. p: place of the plug in the frame of the socket in mm, R: its rotation matrix there. The farthest pin counts; 0.5 mm of play sideways is free.
    0: fully in. 3.2: straight in its holes and 3.2 mm short. Upside down it stays above 30. No jumps, so it can serve as a reward."""
    e = (np.asarray(p) + ENDS@np.asarray(R).T) - ENDS
    return float(np.hypot(np.maximum(-e[:, 0], 0), np.maximum(np.hypot(e[:, 1], e[:, 2]) - 0.5, 0)).max())


def pose(m, d):
    """Place (mm) and rotation of the plug in the frame of the socket."""
    s, q = d.body("socket"), d.body("plug"); S = s.xmat.reshape(3, 3)
    return S.T@(q.xpos - s.xpos)*1000, S.T@q.xmat.reshape(3, 3)


def is_in(m, d, within=0.5): return left_mm(*pose(m, d)) < within
def shutter_mm(m, d): return float(d.joint("shutter").qpos[0])*1000
def touching(m, d): return [n for n in NAMES if any(d.joint(f"{n}_{s}").qpos[0] > 1e-5 for s in "ab")]


def status(m, d):
    left = left_mm(*pose(m, d)); s = min(100, max(0, 100*shutter_mm(m, d)/OPEN))
    return f"{'IN' if left < 0.5 else 'NOT IN'}: {left:.1f} mm left, shutters {s:.0f} % open, touching {', '.join(touching(m, d)) or 'nothing'}"


def random_plug(rng): return {k: float(rng.uniform(*v)) for k, v in LIMITS.items()}
def random_socket(rng): return {k: tuple(float(rng.uniform(*r)) for r in v) for k, v in HOLE_RANGE.items()}
def random_forces(rng): return {k: float(rng.uniform(*v)) for k, v in RANGE.items()}


# ================================================================ shapes: one description for both file formats
def box(n, x, y, z, **k): return Part(kind="box", name=n, lim=(x, y, z), **k)
def hull(n, P, **k): return Part(kind="hull", name=n, P=np.array(P, float), **k)
def bar(n, a, b, r, **k): return Part(kind="bar", name=n, a=np.array(a, float), b=np.array(b, float), r=r, **k)
def surface(n, V, F, **k): return Part(kind="surface", name=n, V=np.array(V, float), F=np.array(F, int), **k)


def pins(s):
    """The three pins: name, middle (y, z), half sizes (y, z), length, and half sizes of the end behind the 60 degree chamfer."""
    c = s["J"]*math.tan(math.radians(30)); zl = ZE - s["F"]; r = s["R"]/2
    return [("earth", 0.0, ZE, s["H"]/2, s["K"]/2, s["I"], r, s["K"]/2 - c), ("line", -s["E"], zl, s["G"]/2, s["N"]/2, s["O"], s["G"]/2 - c, r), ("neutral", s["E"], zl, s["G"]/2, s["N"]/2, s["O"], s["G"]/2 - c, r)]


def pin_points(y, z, hy, hz, L, ty, tz, J):
    """One convex piece per pin, end chamfers included. As two pieces, a box and its end, the hidden faces between them caught on the ramp."""
    return [(x, y + a*u, z + b*v) for x, u, v in ((-1.0, hy, hz), (L - J, hy, hz), (L, ty, tz)) for a in (-1, 1) for b in (-1, 1)]


def outline(hw, z0, z1, rt, rb, n=8):
    """A rectangle with round corners, as points (y, z)."""
    return np.array([(cy + r*math.cos(a), cz + r*math.sin(a)) for cy, cz, r, a0 in ((hw - rb, z0 + rb, rb, -90), (hw - rt, z1 - rt, rt, 0), (rt - hw, z1 - rt, rt, 90), (rb - hw, z0 + rb, rb, 180)) for a in (math.radians(a0 + 90*i/n) for i in range(n + 1))])


def body_outline(inset=0.0, n=8): return outline(SIDE - inset, -FOOT + inset, TOP - inset, CORNER[0] - inset, CORNER[1] - inset, n)
def grip_outline(inset=0.0, n=8): return outline(GRIP[0] - inset, GRIP[1] + inset, GRIP[2] - inset, 5 - inset, 5 - inset, n)
def at_x(x, P): return np.c_[np.full(len(P), x), P]


def loft(rings, caps=True):
    """A closed skin over rings with the same number of points."""
    n = len(rings[0]); V = np.concatenate(rings); F = []
    for k in range(len(rings) - 1):
        for i in range(n): a, b = k*n + i, k*n + (i + 1) % n; F += [(a, b, b + n), (a, b + n, a + n)]
    if caps:
        for k, w in ((0, 1), (len(rings) - 1, -1)): c = len(V); V = np.r_[V, [rings[k].mean(0)]]; F += [(c, k*n + (i + 1) % n, k*n + i)[::w] for i in range(n)]
    F = np.array(F); t = V[F]
    return V, F if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() > 0 else F[:, ::-1]


def tube(path, r, n=16):
    path = np.array(path, float); T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; R = []
    for p, t, q in zip(path, T, r): u = np.array([0, 1.0, 0]); w = np.cross(t, u); R.append([p + q*(math.cos(a)*u + math.sin(a)*w) for a in np.arange(n)*2*math.pi/n])
    return loft([np.array(q) for q in R])


def leaf(r, s, earth, half):
    """Looks of a contact: a bent strip that follows the round bar of the collision shape. Local frame, the bar's middle is the origin."""
    A = [math.radians(a) for a in range(-35, 31, 5)]; C = [(r*math.sin(a), -r*math.cos(a)) for a in A] + [(5.5, -r + 1.6), (9.0, -r + 1.9)]; O = [(x, y + 0.7) for x, y in C]; V = []; n = len(C); F = []
    for w in (-half, half): V += [(x, s*y, w) for x, y in C + O]
    m = 2*n
    for i in range(n - 1): F += [(i, i + 1, m + i + 1), (i, m + i + 1, m + i), (n + i, m + n + i + 1, n + i + 1), (n + i, m + n + i, m + n + i + 1), (i, n + i + 1, i + 1), (i, n + i, n + i + 1), (m + i, m + i + 1, m + n + i + 1), (m + i, m + n + i + 1, m + n + i)]
    F += [(0, m, m + n), (0, m + n, n), (n - 1, 2*n - 1, m + 2*n - 1), (n - 1, m + 2*n - 1, m + n - 1)]; V = np.array(V); F = np.array(F)
    if s < 0: F = F[:, ::-1]
    return (V, F) if earth else (V[:, [0, 2, 1]], F[:, ::-1])


def contact_bar(hole=HOLES["line"]):
    """The contacts are round bars. Their radius follows from the two depths of [7]: a pin that lies against the edge of its hole meets the bar at TOUCH, its flat side meets the crest at FLAT."""
    gap = MID["N"]/2 - SQUEEZE; a = HOLES["line"][1]/2 - gap; return (a*a + (FLAT - TOUCH)**2)/(2*a), gap


def face_boxes(holes=HOLES, edge=PLATE/2):
    """The face plate round its three holes."""
    P = edge; w, h = (v/2 for v in holes["line"]); we, he = (v/2 for v in holes["earth"]); m = -2.0
    return [("top", (0, WALL), (-P, P), (ZE + he, P)), ("earth_l", (0, WALL), (we, P), (ZE - he, ZE + he)), ("earth_r", (0, WALL), (-P, -we), (ZE - he, ZE + he)), ("middle", (0, WALL), (-P, P), (m, ZE - he)), ("over", (0, TUNNEL), (-P, P), (ZL + h, m)),
            ("between", (0, TUNNEL), (-YL + w, YL - w), (ZL - h, ZL + h)), ("side_l", (0, TUNNEL), (YL + w, P), (ZL - h, ZL + h)), ("side_r", (0, TUNNEL), (-P, -YL - w), (ZL - h, ZL + h)), ("under", (0, TUNNEL), (-P, P), (-P, ZL - h))]


def cam():
    """The ramp: a sloped plate that begins under the edge of the earth hole and runs into a round nose, so high that the earth pin has to push it down by OPEN.
    Plain shapes on purpose: a wedge as a convex hull works in MuJoCo, but PhysX rebuilt its 0.6 mm crest as a sharp edge and the pin got caught on it."""
    lo, hi = ZE - HOLES["earth"][1]/2 - 0.25, ZE + OPEN - MID["K"]/2; (a, b), r = RAMP, NOSE; c = np.array([b, hi - r]); u, w = b - a, lo - c[1]
    t = math.asin(r/math.hypot(u, w)) - math.atan2(w, u); n = np.array([-math.sin(t), math.cos(t)]); e = c + r*n; s = np.array([a, lo])          # t: the slope; n: across it, towards the pin; from s to e the plate is flat
    m = (s + e)/2 - 0.6*n; L = float(np.hypot(*(e - s))); arc = [tuple(c + r*np.array([-math.sin(q), math.cos(q)])) for q in np.linspace(t, -math.pi/2, 9)]
    plate = Part(kind="box", name="ramp", lim=((m[0] - L/2, m[0] + L/2), (-2.8, 2.8), (m[1] - 0.6, m[1] + 0.6)), turn=-math.degrees(t)); nose = bar("ramp_nose", (b, -1.6, c[1]), (b, 1.6, c[1]), r)
    return plate, nose, [(x, y, z) for x, z in [(a, lo)] + arc + [(b + r, ZE - 6.5), (a, ZE - 6.5)] for y in (-2.8, 2.8)]


def plug_body(size=None, with_pins=NAMES, p=P0, looks=True):
    s = size or MID; mu = p["wall_mu"]; kg = p["plug_kg"]; G = []
    for q in pins(s):
        if q[0] in with_pins: G.append(hull("pin_" + q[0], pin_points(*q[1:], s["J"]), mu=mu, mat="brass"))
    G += [hull("base", np.r_[at_x(-BASE, body_outline(0, 3)), at_x(-0.03, body_outline(0, 3))], mu=0.4, mat="body"), box("grip", (-GRIP[3], -BASE), (-GRIP[0], GRIP[0]), GRIP[1:3], mu=0.6, mat="body")]
    G += [Part(kind="ball", name=f"foot_{i}", at=(-1.5, y, z), r=1.5, mu=mu, mat="body") for i, (y, z) in enumerate(((-18, -17), (18, -17), (-14, 17), (14, 17)))]          # the face of the plug rests on four points, 0.03 mm proud: 4 contacts instead of 40
    G.append(bar("cord", (-12, 0, -26), (-12, 0, -35), 4.0, mu=0.4, mat="body"))
    if looks:
        V, F = loft([at_x(x, P) for x, P in ((-24.0, grip_outline(1.6)), (-23.3, grip_outline(0.5)), (-22.2, grip_outline()), (-BASE, grip_outline()), (-BASE, body_outline(1.8)), (-BASE + 0.6, body_outline(0.6)), (-BASE + 1.8, body_outline()), (-0.7, body_outline()), (0.0, body_outline(0.7)))]); G.append(surface("look_body", V, F, mat="body", look=1))
        V, F = tube([(-12, 0, z) for z in (-23, -27, -31, -36, -36.5)] + [(-12 - 0.004*(z + 37)**2, 0, z) for z in range(-37, -72, -5)], [4.6, 4.4, 4.1, 3.7, 3.2] + [3.2]*7); G.append(surface("look_cord", V, F, mat="body", look=1))
        for q in pins(s):
            if q[0] in with_pins: G.append(hull("look_" + q[0], pin_points(*q[1:], s["J"]), mat="brass", look=1))
            if q[0] in with_pins and q[0] != "earth": n, y, z, hy, hz = q[:5]; G.append(box("sleeve_" + n, (-0.5, SLEEVE), (y - hy - 0.03, y + hy + 0.03), (z - hz - 0.03, z + hz + 0.03), mat="sleeve", look=1))
    I = lambda a, b: kg*(a*a + b*b)/12e6; W, H, D = 2*SIDE*0.8, (TOP + FOOT)*0.85, 22.0
    sites = [("plug", (0, 0, 0)), ("hold", (-(BASE + GRIP[3])/2, 0, (GRIP[1] + GRIP[2])/2))] + [("end_" + n, tuple(e)) for n, e in zip(NAMES, ENDS)]
    return Part(name="plug", at=(0, 0, 0), kg=kg, com=(-8, 0, -1), I=(I(W, H), I(D, H), I(D, W)), joint=None, geoms=G, sites=sites)


def socket_bodies(p=P0, holes=None, looks=True):
    """The fixed face plate, the shutters and the six contacts."""
    holes = holes or HOLES; mu = p["wall_mu"]; e = 3.5; G = [box("face_" + n, *b, mu=mu, mat="plate") for n, *b in face_boxes(holes)]; P = PLATE/2
    G += [box("edge_" + n, (WALL, PLATE_T), y, z, mu=mu, mat="plate") for n, y, z in (("t", (-P, P), (P - 6, P)), ("b", (-P, P), (-P, -P + 6)), ("l", (P - 6, P), (-P + 6, P - 6)), ("r", (-P, -P + 6), (-P + 6, P - 6)))]
    if looks:
        G += [box("look_" + n, *b, mat="plate", look=1) for n, *b in face_boxes(holes, P - e)]; o = lambda i, r: outline(P - i, -P + i, P - i, r, r, 6)
        V, F = loft([at_x(x, q) for x, q in ((WALL, o(e, 0.6)), (0.0, o(e, 0.6)), (0.15, o(1.7, 2.2)), (0.7, o(0.65, 3.2)), (1.7, o(0.1, 3.8)), (2.4, o(0.0, 4.0)), (PLATE_T, o(0.0, 4.0)), (PLATE_T, o(e, 0.6)), (WALL, o(e, 0.6)))], caps=False); G.append(surface("look_rim", V, F, mat="plate", look=1))
        for y in (-SCREWS/2, SCREWS/2): G += [Part(kind="disc", name=f"screw_{'r' if y < 0 else 'l'}", x=(-0.25, 1.0), at=(y, 0.0), r=3.3, mat="steel", look=1), box(f"slot_{'r' if y < 0 else 'l'}", (-0.28, 0.0), (y - 2.7, y + 2.7), (-0.45, 0.45), mat="dark", look=1)]
        G += [box(f"box_{n}", x, y, z, mat="glass", look=1) for n, x, y, z in (("back", (28, 29), (-36, 36), (-36, 36)), ("t", (PLATE_T, 28), (-36, 36), (35, 36)), ("b", (PLATE_T, 28), (-36, 36), (-36, -35)), ("l", (PLATE_T, 28), (35, 36), (-35, 35)), ("r", (PLATE_T, 28), (-36, -35), (-35, 35)))]
        G += [box("post_" + n, (23.0, 28.0), (y - (5.2 if n == "earth" else 2.6), y + (5.2 if n == "earth" else 2.6)), (z - (2.6 if n == "earth" else 5.2), z + (2.6 if n == "earth" else 5.2)), mat="brass", look=1) for n, (_, y, z) in zip(NAMES, ENDS)]
    B = [Part(name="socket", at=(0, 0, 0), kg=0.12, com=(8, 0, 0), I=(1.5e-4, 8e-5, 8e-5), joint=None, geoms=G, sites=[("socket", (0, 0, 0))])]
    a = p["shutter_N"]; k = 0.5*a/(OPEN/1e3); w, h = (v/2 for v in HOLES["line"]); lo, hi, w = ZL - h - 0.8, ZL + h + LAP, w + LAP; m = p["shutter_mu"]
    plate, nose, side = cam(); S = [Part(**vars(plate), mu=m, mat="shutter"), Part(**vars(nose), mu=m, mat="shutter"), box("shutter_line", SHUTTER, (-YL - w, -YL + w), (lo, hi), mu=m, mat="shutter"), box("shutter_neutral", SHUTTER, (YL - w, YL + w), (lo, hi), mu=m, mat="shutter")]
    if looks: S += [hull("look_ramp", side, mat="shutter", look=1), box("look_shutter", SHUTTER, (-YL - w, YL + w), (lo, hi), mat="shutter", look=1), box("look_stem", SHUTTER, (-2.8, 2.8), (hi - 1, ZE - 6), mat="shutter", look=1)]
    B.append(Part(name="shutter", at=(0, 0, 0), kg=0.003, com=(6, 0, -4), I=(4e-7, 3e-7, 5e-7), joint=dict(axis=(0, 0, -1), top=OPEN + 0.8, k=k, rest=-a/k*1e3, damping=1.0, armature=0.01), geoms=S, sites=[]))
    r, gap = contact_bar(); N = p["pull_N"]/(6*p["grip_mu"]); K = N/(2*SQUEEZE/1e3)
    for n, (_, y, z) in zip(NAMES, ENDS):                       # two sprung bars per pin; at rest the springs are already half loaded
        E = n == "earth"; half = 2.6 if E else 2.4; reach = 1.9 if E else 1.75
        for s, t in ((1, "a"), (-1, "b")):
            c = s*(gap + r); at = (FLAT_E, c, z) if E else (FLAT, y, z + c); d = np.array((0, 0, reach) if E else (0, reach, 0)); C = [bar(f"{n}_{t}", -d, d, r, mu=p["grip_mu"], mat="brass")]
            if looks: C.append(surface(f"look_{n}_{t}", *leaf(r, s, E, half), mat="brass", look=1))
            B.append(Part(name=f"{n}_{t}", at=at, kg=0.002, com=(0, 0, 0), I=(3e-8, 3e-8, 3e-8), joint=dict(axis=(0, s, 0) if E else (0, 0, s), top=1.4, k=K, rest=-SQUEEZE, damping=12.0, armature=0.04), geoms=C, sites=[]))
    return B


# ================================================================ MuJoCo
g = lambda *v: " ".join(f"{x:.6g}" for x in v)
COLORS = dict(body=(0.17, 0.18, 0.20), brass=(0.87, 0.68, 0.30), sleeve=(0.07, 0.07, 0.08), plate=(0.93, 0.93, 0.91), shutter=(0.93, 0.45, 0.12), steel=(0.72, 0.74, 0.76), dark=(0.20, 0.21, 0.22), glass=(0.62, 0.70, 0.76))


def normals(V, F, crease=38.0):
    """Splits points at sharp edges, so that round faces look round and edges stay edges."""
    t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ok = np.linalg.norm(n, axis=1) > 1e-9; F, n = F[ok], n[ok]; u = n/np.linalg.norm(n, axis=1)[:, None]; at = {}; c = math.cos(math.radians(crease)); K = {tuple(np.round(v, 4)): i for i, v in enumerate(V)}; same = [K[tuple(np.round(v, 4))] for v in V]
    for i, f in enumerate(F):
        for v in f: at.setdefault(same[v], []).append(i)
    P, N, Q, seen = [], [], [], {}
    for i, f in enumerate(F):
        q = []
        for v in f:
            j = at[same[v]]; w = n[[k for k in j if u[k]@u[i] > c]].sum(0); w = w/np.linalg.norm(w); key = (same[v],) + tuple(np.round(w, 2))
            if key not in seen: seen[key] = len(P); P.append(V[v]); N.append(w)
            q.append(seen[key])
        Q.append(q)
    return np.array(P), np.array(N), np.array(Q)


def xml_geom(q, assets):
    cls = "look" if getattr(q, "look", 0) else "hit"; tail = f' material="{q.mat}"' + (f' friction="{q.mu:g} 0.002 0.0001"' if cls == "hit" else "") + (' priority="1"' if cls == "hit" and q.mat in ("shutter", "brass") and not q.name.startswith("pin_") else "") + "/>"; o = f'<geom name="{q.name}" class="{cls}" '
    if q.kind == "box": return o + f'type="box" size="{g(*((b - a)/2e3 for a, b in q.lim))}" pos="{g(*((a + b)/2e3 for a, b in q.lim))}"' + (f' euler="0 {math.radians(q.turn):.6g} 0"' if getattr(q, "turn", 0) else "") + tail
    if q.kind == "ball": return o + f'type="sphere" size="{q.r/1e3:g}" pos="{g(*(v/1e3 for v in q.at))}"' + tail
    if q.kind == "bar": return o + f'type="capsule" size="{q.r/1e3:.6g}" fromto="{g(*(q.a/1e3), *(q.b/1e3))}"' + tail
    if q.kind == "disc": return o + f'type="cylinder" size="{q.r/1e3:g}" fromto="{g(q.x[0]/1e3, *(v/1e3 for v in q.at), q.x[1]/1e3, *(v/1e3 for v in q.at))}"' + tail
    f = lambda A, k: " ".join(f"{v:.{k}f}".rstrip("0").rstrip(".") if "." in f"{v:.{k}f}" else f"{v}" for v in np.asarray(A).ravel())
    if q.kind == "hull": assets.append(f'<mesh name="{q.name}" scale="0.001 0.001 0.001" vertex="{f(q.P, 4)}"/>')
    else: V, N, F = normals(q.V, q.F); assets.append(f'<mesh name="{q.name}" scale="0.001 0.001 0.001" vertex="{f(V, 2)}" normal="{f(N, 2)}" face="{" ".join(map(str, F.ravel()))}"/>')
    return o + f'type="mesh" mesh="{q.name}"' + tail


def xml_body(b, assets, ind, attr="", free="", inner="", start=0.0):
    j = b.joint; R = [f'<inertial mass="{b.kg:g}" pos="{g(*(v/1e3 for v in b.com))}" diaginertia="{g(*b.I)}"/>'] + ([free] if free else [])
    if j: R.append(f'<joint name="{b.name}" type="slide" axis="{g(*j["axis"])}" range="0 {j["top"]/1e3:g}"{f""" ref="{start/1e3:g}" """.rstrip() if start else ""} stiffness="{j["k"]:.6g}" springref="{j["rest"]/1e3:.6g}" damping="{j["damping"]:g}" armature="{j["armature"]:g}"/>')
    R += [xml_geom(q, assets) for q in b.geoms] + [f'<site name="{n}" pos="{g(*(v/1e3 for v in a))}" size="0.0005" group="4"/>' for n, a in b.sites]
    return f'{ind}<body name="{b.name}"{attr}>\n' + "\n".join(ind + "  " + r for r in R) + ("\n" + inner if inner else "") + f"\n{ind}</body>"


def opened(b): return OPEN if b.name == "shutter" else SQUEEZE                 # where the pins of a plug that is in hold the moving parts, mm


LYING = ((-90.0, 0.0, GRIP[3] - TABLE), (0, 0.70710678, 0, 0.70710678))        # on its back, pins up, cord away from the wall: place in mm and quaternion


def mjcf(x=-40.0, size=None, holes=None, with_pins=NAMES, holder=None, dt=0.0002, more="", looks=True, lying=False, scene=False, **over):
    """The scene. x: the plug starts this far from being in, in mm. lying: it starts on a table instead. scene: with a lamp, a light background and a first view. size, holes: from random_plug() and random_socket(). with_pins: leave a pin out to try the shutters. over: any value of P0.
    holder: XML with {plug} in it, which takes the place of the free joint (hand.py uses it)."""
    p = dict(P0, **over); assert set(p) == set(P0), set(p) - set(P0); A = []; S, *moving = socket_bodies(p, holes, looks); go = {b.name: opened(b) if x > -1 and not holder and not lying else 0.0 for b in moving}
    def at(b): v = np.array(b.at, float) + go[b.name]*np.array(b.joint["axis"]); return f' pos="{g(*(v/1e3))}"' if v.any() else ""
    so = xml_body(S, A, "    ", inner="\n".join(xml_body(b, A, "      ", at(b), start=go[b.name]) for b in moving)); q = plug_body(size, with_pins, p, looks)
    where = f' pos="{g(*(v/1e3 for v in LYING[0]))}" quat="{g(*LYING[1])}"' if lying else f' pos="{x/1e3:g} 0 0"'
    pl = xml_body(q, A, "    ", ' gravcomp="1"') if holder else xml_body(q, A, "    ", where, '<freejoint name="plug"/>') + (f'\n    <geom name="table" type="box" size="0.25 0.25 0.01" pos="-0.25 0 {-TABLE/1e3 - 0.01:g}" rgba="0.82 0.84 0.87 1"/>' if lying else ""); a = max(0.0006, 2*dt); nl = "\n    "; view = ""; lamp = ""
    if scene:
        view = f'''
  <statistic center="{"-0.035 0 -0.055" if lying else "-0.012 0 -0.012" if holder else "0 0 -0.012"}" extent="{0.215 if lying else 0.115}"/>
  <visual><global azimuth="55" elevation="-20"/><map znear="0.02"/><headlight ambient="0.40 0.40 0.40" diffuse="0.40 0.40 0.40" specular="0.1 0.1 0.1"/></visual>'''
        A.insert(0, '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.97" rgb2="0.78 0.82 0.87" width="64" height="384"/>'); lamp = '\n    <light pos="-0.35 -0.30 0.50" dir="0.5 0.45 -0.75" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" castshadow="false"/>'
    return f'''<mujoco model="uk_plug">
  <!-- A simulation object, not an electrical product. x goes into the wall, z is up; the face of the socket is x = 0. Made by uk_plug.py. CC0 -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt:g}" integrator="implicitfast" cone="elliptic" impratio="10"/>{view}
  <default>
    <joint solreflimit="{a:g} 1" solimplimit="0.99 0.9995 0.0001"/>
    <default class="hit"><geom group="3" condim="4" solref="{a:g} 1" solimp="0.99 0.9995 0.00005"/></default>
    <default class="look"><geom group="2" contype="0" conaffinity="0"/></default>
  </default>
  <asset>
    {nl.join(f'<material name="{n}" rgba="{g(*c)} {0.22 if n == "glass" else 1}" specular="{0.8 if n in ("brass", "steel") else 0.25}" shininess="{0.7 if n in ("brass", "steel") else 0.35}"/>' for n, c in COLORS.items())}
    {nl.join(A)}
  </asset>
  <worldbody>{lamp}
{so}
{holder.replace("{plug}", pl) if holder else pl}
  </worldbody>
  <contact>{"".join(f'<exclude body1="socket" body2="{b.name}"/>' for b in moving)}</contact>{more}
</mujoco>
'''


# ================================================================ USD, for Isaac Sim and other PhysX tools
def faces(P):
    """Faces of the convex body round a few points, as polygons."""
    from itertools import combinations
    F = {}; c = P.mean(0); S = np.ptp(P, axis=0).max()
    for t in combinations(range(len(P)), 3):
        n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]); L = np.linalg.norm(n)
        if L < 1e-9*S*S: continue
        n = n/L; h = (P - P[t[0]])@n
        if h.max() > 1e-6*S and h.min() < -1e-6*S: continue
        if h.max() > 1e-6*S: n = -n
        on = np.where(np.abs(h) < 1e-6*S)[0]; F.setdefault(tuple(on), n)
    out = []
    for on, n in F.items():
        q = P[list(on)]; m = q.mean(0); u = q[0] - m; u = u/np.linalg.norm(u); v = np.cross(n, u); a = np.arctan2((q - m)@v, (q - m)@u); out.append([on[i] for i in np.argsort(a)])
    return out


def usda(x=-40.0, size=None, holes=None, with_pins=NAMES, looks=True, hz=500, extra="", lying=False, **over):
    """The same scene as a USD text file. The socket is an articulation fixed to the world, its springs are joint drives; the plug is a rigid body. Reference </uk_plug> to get it without the physics scene and the table."""
    p = dict(P0, **over); S, *moving = socket_bodies(p, holes, looks); q = plug_body(size, with_pins, p, looks); v3 = lambda v: "(" + ", ".join(f"{t:.7g}" for t in v) + ")"; mm = lambda v: v3(np.asarray(v, float)/1e3); mus = set(); T = []
    def put(ind, *L): T.extend("    "*ind + s for s in L)
    def skin(i, V, F, N=None):
        put(i, f"point3f[] points = [{', '.join(mm(v) for v in V)}]", f"int[] faceVertexCounts = [{', '.join(str(len(f)) for f in F)}]", f"int[] faceVertexIndices = [{', '.join(str(k) for f in F for k in f)}]", 'uniform token subdivisionScheme = "none"')
        if N is not None: put(i, f"normal3f[] normals = [{', '.join(v3(np.round(n, 3)) for n in N)}] (", '    interpolation = "vertex"', ")")
    def geom(i, a):
        look = getattr(a, "look", 0); api = '["MaterialBindingAPI"]' if look else '["PhysicsCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"' + (', "PhysicsMeshCollisionAPI"' if a.kind == "hull" else "") + "]"
        put(i, f'def {dict(box="Cube", ball="Sphere", bar="Capsule", disc="Cylinder").get(a.kind, "Mesh")} "{a.name}" (', f"    prepend apiSchemas = {api}", ")", "{")
        if a.kind == "box": put(i + 1, "double size = 1", f"double3 xformOp:translate = {mm([(u + w)/2 for u, w in a.lim])}", *([f"float xformOp:rotateY = {a.turn:.6g}"] if getattr(a, "turn", 0) else []), f"float3 xformOp:scale = {mm([w - u for u, w in a.lim])}", f'uniform token[] xformOpOrder = ["xformOp:translate", {chr(34) + "xformOp:rotateY" + chr(34) + ", " if getattr(a, "turn", 0) else ""}"xformOp:scale"]')
        elif a.kind == "ball": put(i + 1, f"double radius = {a.r/1e3:g}", f"double3 xformOp:translate = {mm(a.at)}", 'uniform token[] xformOpOrder = ["xformOp:translate"]')
        elif a.kind == "bar": e = np.abs(a.b - a.a); k = int(e.argmax()); put(i + 1, f"double radius = {a.r/1e3:.6g}", f"double height = {e[k]/1e3:g}", f'uniform token axis = "{"XYZ"[k]}"', f"double3 xformOp:translate = {mm((a.a + a.b)/2)}", 'uniform token[] xformOpOrder = ["xformOp:translate"]')
        elif a.kind == "disc": put(i + 1, f"double radius = {a.r/1e3:g}", f"double height = {(a.x[1] - a.x[0])/1e3:g}", 'uniform token axis = "X"', f"double3 xformOp:translate = {mm((sum(a.x)/2, *a.at))}", 'uniform token[] xformOpOrder = ["xformOp:translate"]')
        elif a.kind == "hull": skin(i + 1, a.P, faces(a.P))
        else: V, N, F = normals(a.V, a.F); skin(i + 1, V, F, N)
        if look: put(i + 1, f"rel material:binding = </uk_plug/looks/{a.mat}>")
        else:
            mus.add(a.mu); put(i + 1, 'uniform token purpose = "guide"', f"rel material:binding:physics = </uk_plug/looks/friction_{round(a.mu*1000):03d}>", "float physxCollision:contactOffset = 0.0003", "float physxCollision:restOffset = 0")
            if a.kind == "hull": put(i + 1, 'uniform token physics:approximation = "convexHull"')
        put(i, "}")
    def body(i, b, at, more=(), turn=(1, 0, 0, 0)):
        put(i, f'def Xform "{b.name}" (', '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]', ")", "{")
        put(i + 1, f"double3 xformOp:translate = {mm(at)}", f"quatd xformOp:orient = {v3(turn)}", 'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]', f"float physics:mass = {b.kg:g}", f"point3f physics:centerOfMass = {mm(b.com)}", f"float3 physics:diagonalInertia = {v3(b.I)}", *more)
        for a in b.geoms: geom(i + 1, a)
        for n, a in b.sites:
            if n != b.name: put(i + 1, f'def Xform "{n}"', "{", f"    double3 xformOp:translate = {mm(a)}", '    uniform token[] xformOpOrder = ["xformOp:translate"]', "}")
        put(i, "}")
    body(1, q, LYING[0] if lying else (x, 0, 0), ("int physxRigidBody:solverPositionIterationCount = 64", "int physxRigidBody:solverVelocityIterationCount = 4", "float physxRigidBody:sleepThreshold = 0"), LYING[1] if lying else (1, 0, 0, 0)); plug = T; T = []; S.name = "face"
    put(1, 'def Xform "socket" (', '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]', ")", "{"); put(2, "bool physxArticulation:enabledSelfCollisions = false", "int physxArticulation:solverPositionIterationCount = 64", "int physxArticulation:solverVelocityIterationCount = 4", "float physxArticulation:sleepThreshold = 0"); body(2, S, S.at)
    put(2, 'def PhysicsFixedJoint "held_by_the_wall"', "{", "    rel physics:body1 = </uk_plug/socket/face>", "}")
    for b in moving:
        j = b.joint; k = int(np.abs(j["axis"]).argmax()); s = j["axis"][k]; o = opened(b) if x > -1 and not lying else 0.0; body(2, b, np.array(b.at, float) + o*np.array(j["axis"])); lo, hi = sorted((0.0, s*j["top"]/1e3))
        put(2, f'def PhysicsPrismaticJoint "{b.name}_joint" (', '    prepend apiSchemas = ["PhysicsDriveAPI:linear", "PhysxJointAPI", "PhysicsJointStateAPI:linear"]', ")", "{")
        put(3, "rel physics:body0 = </uk_plug/socket/face>", f"rel physics:body1 = </uk_plug/socket/{b.name}>", f'uniform token physics:axis = "{"XYZ"[k]}"', f"point3f physics:localPos0 = {mm(b.at)}", "quatf physics:localRot0 = (1, 0, 0, 0)", "point3f physics:localPos1 = (0, 0, 0)", "quatf physics:localRot1 = (1, 0, 0, 0)", f"float physics:lowerLimit = {lo:g}", f"float physics:upperLimit = {hi:g}",
            'uniform token drive:linear:physics:type = "force"', f"float drive:linear:physics:stiffness = {j['k']:.6g}", f"float drive:linear:physics:damping = {j['damping']:g}", f"float drive:linear:physics:targetPosition = {s*j['rest']/1e3:.6g}", f"float physxJoint:armature = {j['armature']:g}", f"float state:linear:physics:position = {s*o/1e3:g}"); put(2, "}")
    put(1, "}"); sock = T; T = []
    for n, c in COLORS.items(): put(2, f'def Material "{n}"', "{", f"    token outputs:surface.connect = </uk_plug/looks/{n}/surface.outputs:surface>", '    def Shader "surface"', "    {", '        uniform token info:id = "UsdPreviewSurface"', f"        color3f inputs:diffuseColor = {v3(c)}", f"        float inputs:metallic = {0.9 if n in ('brass', 'steel') else 0}", f"        float inputs:roughness = {0.3 if n in ('brass', 'steel') else 0.5}", f"        float inputs:opacity = {0.22 if n == 'glass' else 1}", "        token outputs:surface", "    }", "}")
    for u in sorted(mus): put(2, f'def Material "friction_{round(u*1000):03d}" (', '    prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]', ")", "{", f"    float physics:staticFriction = {u:g}", f"    float physics:dynamicFriction = {u:g}", "    float physics:restitution = 0", '    uniform token physxMaterial:frictionCombineMode = "min"', "}")
    if lying: extra += f'''
def Cube "table" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    double size = 1
    color3f[] primvars:displayColor = [(0.82, 0.84, 0.87)]
    double3 xformOp:translate = (-0.25, 0, {-TABLE/1e3 - 0.01:g})
    float3 xformOp:scale = (0.5, 0.5, 0.02)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}}
'''
    nl = "\n"
    return f'''#usda 1.0
(
    defaultPrim = "uk_plug"
    doc = "UK three-pin mains plug and wall socket for robot simulation. Not an electrical product. x goes into the wall, z is up; the face of the socket is x = 0. Made by uk_plug.py. CC0"
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)

def PhysicsScene "physics" (
    prepend apiSchemas = ["PhysxSceneAPI"]
)
{{
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 9.81
    uint physxScene:timeStepsPerSecond = {hz}
    uniform token physxScene:solverType = "TGS"
}}

def Xform "uk_plug"
{{
    def Scope "looks"
    {{
{nl.join(T)}
    }}
{nl.join(sock)}
{nl.join(plug)}
}}
{extra}'''


if __name__ == "__main__":
    open("uk_plug.xml", "w").write(mjcf(lying=True, scene=True)); open("uk_plug_in.xml", "w").write(mjcf(0, scene=True)); open("uk_plug.usda", "w").write(usda(lying=True))
