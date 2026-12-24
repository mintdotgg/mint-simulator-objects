"""cable_arm.py: a 1U cable management arm, its two rail tabs, its support bar and stop bracket, and the rear of the server, as MJCF (MuJoCo) and USD (Isaac Sim / Isaac Lab).

CC0 1.0 (public domain): copy, change and ship it without asking. No file, mesh or picture of another project is in here.

One parts list below makes both files, so the numbers cannot drift apart. Everything is written in mm, in the frame of the benchmark task
"fit-the-cable-management-arm-to-its-rails": x away from the robot, y to the robot's left, z up, bench top at z = 0. The files are in metres.

What moves, and what makes it hold:
  clips     each end of the arm carries a bracket on its own vertical hinge. A sprung catch in the bracket rides over a fixed tooth on the rail tab
            and drops behind it. Its yellow finger tab, pressed down, lifts the catch out.
  elbow     both baskets turn on one vertical hinge with dry drag.
  bar       hangs on a pin in the left rail, swings in, and a sprung plunger in the right rail jumps up into its slot.
  stop      the blue stop bracket is pressed down 3 mm, turned, and springs up again: a key under the foot plate sits in a cross-shaped groove.
  server    slides 650 mm out of the rack and takes the inner tab with it. Its two front latches (equality "front_latches") hold it in while the arm is fitted:
            without them the push on the inner clip, 27 N, slides the whole server out at the front. Open them (data.eq_active = 0) before it is pulled out.

    python cable_arm.py            writes cable_arm.xml and cable_arm.usda
"""
import math
import numpy as np

# ---------------------------------------------------------------- sizes, mm --------------------------------------------------------------------
# [T] = printed in the task's task.json; [G] = the same task's list of plain sizes (fixture/geometry.json); [M] = maker's guide SP47A24965; [E] = our estimate
SERVER_W, SERVER_H, SERVER_X, SERVER_Z = 434.4, 43.0, 480.0, 58.0           # [T] width, height, rear face, underside
SERVER_D = 240.0                                                            # [G] only the rear 240 mm is drawn; the real one is 750 mm deep
POST_X, POST_Y, POST_H = (455.0, 475.0), (231.0, 251.0), 240.0              # [T] rear posts, 20 x 20 x 240
TAB_L, TAB_W, TAB_T, TAB_TOP = 30.0, 20.0, 2.0, 90.0                        # [T] steel rail tab 30 x 20 x 2, top face 90 above the bench
INNER_STOP, INNER_Y = 437.0, 188.0                                          # [T] inner tab x 407-437, y 178-198: its stop face and middle
OUTER_STOP, OUTER_Y = 387.0, 218.0                                          # [T] outer tab x 357-387, y 208-228
TOOTH_BACK, TOOTH_W, TOOTH_H = 10.0, 16.0, 2.5                              # [T] tooth 10 in front of the stop face, 16 wide, 2.5 proud
BAR_X, BAR_T, BAR_TOP = (375.0, 405.0), 5.0, 57.0                           # [T] support bar 30 x 5, top 57 above the bench
STOP_AXIS, STOP_L, STOP_T, STOP_H = (336.0, -220.0), 43.0, 6.0, 36.0        # [T] stop bracket 43 x 6 x 36 on a hinge at x 336, y -220
ELBOW, ELBOW_START, OPEN_START = (389.5, -205.0), (239.5, -205.0), 15.0     # [G] hinge axis when fitted; [T] hinge axis at the start, outer arm 15 degrees open
BASKET_W, BASKET_H, INNER_L, OUTER_L = 45.0, 40.0, 372.0, 399.0             # [T] baskets 45 x 372 x 40 and 45 x 399 x 40
LEVEL = 60.0                                                                # [T] underside of the level baskets, 3 above the bar
WALL = 2.5                                                                  # [E] wall and floor of the baskets
END_Y = -199.0                                                              # [E] where the baskets begin, 6 from the elbow axis
INNER_PIVOT, OUTER_PIVOT = (396.0, 188.0), (346.0, 218.0)                   # [E] vertical hinge of each clip bracket: in line with its tab, 41 behind the clip's front, the same part on both sides. That they are hinged: [M] page 4,
#                                                                             "Rotate the CMA mounting brackets by 180 degrees". The two hinges must not come closer in depth: at 14 mm instead of 50, play in the clips lets the elbow wander 3.5 times as far
SIDE_GAP, MOUTH_GAP, UP_GAP, LEAD = 0.40, 2.4, 0.15, 6.0                    # [E] clip round the tab: clearance each side at its back and at its mouth, above and below; length of the lead-in above and below.
#                                                                             The outer clip arrives on an arc about the elbow and is still 1.1 mm off to the side 24 mm before home, so the channel tapers over its whole length
CATCH_AXIS, CATCH_FACE, CATCH_LOW = (-21.5, 0.8), -9.6, 0.35                # [E] catch: its axis and its holding face, from the clip's front and the tab's top (0.4 play behind the tooth); its tip stays 0.35 over the tab, so that it never rubs on it
CATCH_W, NOSE_W = 12.0, 16.0                                                # [E] width of the catch, and of the part of the clip that meets the stop face: both narrow, so that a clip turned by 1.5 degrees still snaps in
TOOTH_RAMP = 3.6                                                            # [E] length of the ramp on the tooth, 35 degrees
BAR_PIN = (390.0, 222.0)                                                    # [E] pin of the support bar in the left rail ([M] page 5: pin down into the slot, then swing the other end in)
KEY_H, PRESS = 2.5, 3.0                                                     # [E] stop bracket: height of its key, travel when pressed ([M] page 6: "Press down the stop bracket ... and rotate it")

# ------------------------------------------------------------- forces and masses ---------------------------------------------------------------
# Use a time step of 1 ms or less: the clips latch and hold 100 N from 0.2 to 1 ms (the push to snap them on reads 19 % lower at 1 ms); at 2 ms they jam on the tooth.
P0 = dict(
    arm_kg=1.10,          # published: HPE 1U arm P26489-B21, 2.43 lb = 1.10 kg; RackSolutions 1UCMA-137, 2.50 lb = 1.13 kg. The task's own estimate is 0.85
    hinge_drag=0.10,      # N m, dry, at the elbow and at each bracket hinge. ESTIMATE, plausible 0.02 to 0.25
    catch_N=25.0,         # N at the catch's tip when it is lifted over the tooth. ESTIMATE, set so that the clip goes on with about 25 N
    clip_mu=0.20,         # friction of the clip, tab and tooth. ESTIMATE, 0.10 to 0.30 for steel and nylon
    server_kg=15.35,      # published: ThinkSystem SR630, 11.9 to 18.8 kg; the middle of the two
    rail_drag=6.0,        # N, dry, of the ball-bearing slides. ESTIMATE, 2 to 15
    bar_N=7.0,            # N at the bar's plunger when it is pushed down. ESTIMATE
    stop_N=8.0,           # N to press the stop bracket down. ESTIMATE
)
HOLD_N = 50.0             # stated hold of one clip, tested at twice this. HellermannTyton names about 50 to 150 N for its edge clips and at most 30 N to push one on

MATS = dict(black=(0.17, 0.18, 0.20), dark=(0.10, 0.11, 0.12), steel=(0.72, 0.74, 0.77), rail=(0.60, 0.63, 0.67), case=(0.34, 0.36, 0.39), panel=(0.52, 0.54, 0.57),
            blue=(0.10, 0.36, 0.78), yellow=(0.98, 0.76, 0.10), bench=(0.90, 0.90, 0.89), post=(0.13, 0.14, 0.15), green=(0.20, 0.62, 0.35))


class Shape:
    """One shape in assembled coordinates. kind: box (half sizes), cyl (radius, half length, axis z), hull (convex hull of points)."""
    def __init__(s, name, kind, size, pos, mat, hit, mu=None, pts=None): s.name, s.kind, s.size, s.pos, s.mat, s.hit, s.mu, s.pts = name, kind, size, np.array(pos, float), mat, hit, mu, pts


class Body:
    """A part. origin is where its joint sits when everything is fitted; no part is turned in that pose."""
    def __init__(s, name, parent, origin, joint, kg): s.name, s.parent, s.origin, s.joint, s.kg, s.shapes = name, parent, np.array(origin, float), joint, kg, []

    def box(s, n, x0, x1, y0, y1, z0, z1, mat="black", hit=False, mu=None):
        a, b = np.array([min(x0, x1), min(y0, y1), min(z0, z1)]), np.array([max(x0, x1), max(y0, y1), max(z0, z1)]); s.shapes.append(Shape(f"{s.name}_{n}", "box", (b - a)/2, (a + b)/2, mat, hit, mu)); return s

    def cyl(s, n, x, y, r, z0, z1, mat="black", hit=False, mu=None): s.shapes.append(Shape(f"{s.name}_{n}", "cyl", (r, (z1 - z0)/2), (x, y, (z0 + z1)/2), mat, hit, mu)); return s

    def hull(s, n, pts, mat="black", hit=False, mu=None):
        p = np.array(pts, float); c = (p.min(0) + p.max(0))/2; s.shapes.append(Shape(f"{s.name}_{n}", "hull", (p.max(0) - p.min(0))/2, c, mat, hit, mu, p - c)); return s

    def xz(s, n, poly, y0, y1, mat="black", hit=False, mu=None): return s.hull(n, [(x, y, z) for x, z in poly for y in (y0, y1)], mat, hit, mu)
    def xy(s, n, poly, z0, z1, mat="black", hit=False, mu=None): return s.hull(n, [(x, y, z) for x, y in poly for z in (z0, z1)], mat, hit, mu)

    def inertia(s):
        """Centre of mass and inertia for the part's mass spread evenly over its solid shapes (hulls as boxes of half the volume)."""
        S = [q for q in s.shapes if q.hit] or s.shapes; V = np.array([8*np.prod(q.size) if q.kind == "box" else 4*np.prod(q.size) if q.kind == "hull" else math.pi*q.size[0]**2*2*q.size[1] for q in S]); m = s.kg*V/V.sum()
        c = sum(k*q.pos for k, q in zip(m, S))/s.kg; I = np.zeros((3, 3))
        for k, q in zip(m, S):
            h = np.array(q.size) if q.kind != "cyl" else np.array([q.size[0]*0.866, q.size[0]*0.866, q.size[1]]); d = q.pos - c
            I += k*np.diag([h[1]**2 + h[2]**2, h[0]**2 + h[2]**2, h[0]**2 + h[1]**2])/3 + k*(d@d*np.eye(3) - np.outer(d, d))
        return c, I*1e-6 + np.eye(3)*1e-9


def tab(b, name, stop, y, mu):
    """A rail tab with its fixed tooth. The free end is thinned so that the clip's mouth finds it."""
    x0 = stop - TAB_L; z1 = TAB_TOP; z0 = z1 - TAB_T; w = TAB_W/2; k = stop - TOOTH_BACK
    b.box(name, x0 + 2, stop, y - w, y + w, z0, z1, "steel", True, mu)
    b.hull(name + "_end", [(x0 + 2, y + s*w, z) for s in (-1, 1) for z in (z0, z1)] + [(x0, y + s*(w - 2), z) for s in (-1, 1) for z in (z0 + 0.6, z1 - 0.6)], "steel", True, mu)
    b.xz(name + "_tooth", [(k - 1 - TOOTH_RAMP, z1), (k - 1.0, z1 + TOOTH_H), (k, z1 + TOOTH_H), (k, z1)], y - TOOTH_W/2, y + TOOTH_W/2, "steel", True, mu)


def clip(b, c, stop, y, pivot, mu):
    """b: the bracket, a C-shaped channel round the tab with a flared mouth, on a hinge barrel. c: the sprung catch. u from the clip's front, v sideways, w above the tab."""
    X, Y, Z = lambda u: stop + u, lambda v: y + v, lambda w: TAB_TOP + w; h, L, lo = TAB_W/2, -LEAD, -(TAB_T + UP_GAP); out = h + 4.0
    b.box("floor", X(-TAB_L), X(L), Y(-out), Y(out), Z(-4.4), Z(lo), hit=True, mu=mu)
    b.xz("floor_lip", [(X(L), Z(lo)), (X(-1), Z(lo - 1.9)), (X(-1), Z(-5.6)), (X(L), Z(-4.4))], Y(-out), Y(out), hit=True, mu=mu); b.box("nose", X(-3), X(0), Y(-NOSE_W/2), Y(NOSE_W/2), Z(-6), Z(lo - 2.2), hit=True, mu=mu)
    for s, n in ((1, "l"), (-1, "r")):
        b.xy("side_" + n, [(X(-TAB_L), Y(s*(h + SIDE_GAP))), (X(-26), Y(s*(h + SIDE_GAP))), (X(-1), Y(s*(h + MOUTH_GAP))), (X(-1), Y(s*out)), (X(-TAB_L), Y(s*(out - 1.2)))], Z(-4.4), Z(4.5), hit=True, mu=mu)
    b.box("roof", X(-TAB_L), X(-18.5), Y(-h - 2.4), Y(h + 2.4), Z(UP_GAP), Z(1.65), hit=True, mu=mu)                        # a full roof behind the tooth. Two narrow strips beside the tooth do not work: the clip arrives up to 1.4 mm to the side, one strip drops off the tab's edge and wedges it
    b.xz("roof_lip", [(X(-18.5), Z(UP_GAP)), (X(-15.2), Z(1.4)), (X(-15.2), Z(1.65)), (X(-18.5), Z(1.65))], Y(-h - 2.4), Y(h + 2.4), hit=True, mu=mu)
    px, py = pivot; b.cyl("barrel", px, py, 4.0, LEVEL + 2, Z(-6), hit=True); b.box("arm", min(px - 4, X(-TAB_L)), X(L), Y(-out), Y(out), Z(-6), Z(-4.4), hit=True)
    f = CATCH_FACE
    c.xz("hook", [(X(f), Z(CATCH_LOW)), (X(f + 1.2), Z(CATCH_LOW)), (X(f + 4.5), Z(3.6)), (X(f + 4.5), Z(5)), (X(f), Z(5))], Y(-CATCH_W/2), Y(CATCH_W/2), "yellow", True, mu)
    c.box("plate", X(-26), X(f), Y(-CATCH_W/2), Y(CATCH_W/2), Z(3), Z(5), "yellow", True, mu)
    c.xz("riser", [(X(-26), Z(3)), (X(-26), Z(5)), (X(-33), Z(10)), (X(-33), Z(8))], Y(-6), Y(6), "yellow", True)
    c.box("finger_tab", X(-44), X(-33), Y(-6), Y(6), Z(8), Z(10), "yellow", True)                        # 6 mm short of the outer basket: a longer one catches its wall and leaves the outer clip 0.7 mm open


def basket(b, x0, length, end, cut_rear=0.0, low=None):
    """A trough of 45 x 40 mm with bevelled lower edges, so that an arm that hangs a little low climbs back onto the bar. end: outline of the free end, from the front wall round to the rear wall, as (x, y).
    low: height of the walls of that end if it must pass under its own clip. cut_rear: corner of the elbow end left out, mm. Shapes named hit_ are for contact only; the punched walls are for the eye."""
    x1, y0, y1, z0, z1 = x0 + BASKET_W, END_Y, END_Y + length, LEVEL, LEVEL + BASKET_H; t, v = WALL, 4.0; ya = end[0][1]; zt = low or z1; n = 8; p = (length - 30)/n
    ribs = [y0 + 15 + i*p for i in range(n + 1)]; b.box("hit_floor", x0 + v, x1 - v, y0, ya, z0, z0 + t, hit=True); poly = [(x0 + v, ya), (min(end[0][0], x1 - v), ya)] + [(min(x, x1 - v), y) for x, y in end[1:]] + [(x0 + v, y1)]; b.xy("hit_floor_end", poly, z0, z0 + t, hit=True); b.xy("f_end", poly, z0, z0 + t)
    for n_, xa, xb, s, y2 in (("rear", x0, x0 + t, 1, ya), ("front", x1 - t, x1, -1, ya)):
        yb = y0 + (cut_rear if n_ == "rear" else 0); e = xa if s > 0 else xb; bev = [(e, z0 + v), (e + s*v, z0), (e + s*v, z0 + t), (e + s*t, z0 + v)]; b.box("hit_" + n_, xa, xb, yb, y2, z0 + v, z1, hit=True); b.xz("hit_bevel_" + n_, bev, yb, y2, hit=True)
        b.xz(n_ + "_bevel", bev, yb, y2); b.box(n_ + "_low", xa, xb, yb, y2, z0 + v, z0 + 12); b.box(n_ + "_top", xa, xb, yb, y2, z1 - 7, z1)
        for i, y in enumerate(ribs):
            if y - 6 < y2: b.box(f"{n_}_post{i}", xa, xb, max(yb, y - 6), min(y2, y + 6), z0 + 12, z1 - 7)
    for tag, hit in (("hit_", True), ("", False)):                                                       # the free end: rear wall, then the outline
        b.box(tag + "rear_end", x0, x0 + t, ya, y1, z0 + v, zt, hit=hit); b.xz(tag + "rear_end_bevel", [(x0, z0 + v), (x0 + v, z0), (x0 + v, z0 + t), (x0 + t, z0 + v)], ya, y1, hit=hit)
        for i, (P, Q) in enumerate(zip(end, end[1:] + [(x0, y1)])):
            d = np.array(Q) - P; k = np.array([-d[1], d[0]])/max(np.linalg.norm(d), 1e-9)*t; b.xy(f"{tag}end{i}", [P, Q, tuple(Q + k), tuple(P + k)], z0 + t, zt if low else z1, hit=hit)
        if low: b.box(tag + "step", x0, min(end[1][0], x1), ya - t, ya, zt, z1, hit=hit)                       # closes the high walls above the low end
        b.box(tag + "near", x0 + (cut_rear or t), x1 - t, y0, y0 + t, z0 + t, z1, hit=hit)
        if cut_rear: b.xy(tag + "near_cut", [(x0, y0 + cut_rear), (x0 + cut_rear, y0), (x0 + cut_rear, y0 + t), (x0 + t, y0 + cut_rear + t/2)], z0 + v, z1, hit=hit)
    b.box("f_a", x0 + v, x0 + v + 9, y0, ya, z0, z0 + t); b.box("f_b", x1 - v - 9, x1 - v, y0, ya, z0, z0 + t)
    for i, y in enumerate(ribs):
        if y - 7 < ya: b.box(f"f_rib{i}", x0 + v, x1 - v, y - 7, min(ya, y + 7), z0 + 0.15, z0 + t - 0.15)
    for i in (1, 3, 5, 7): y = ribs[i]; b.box(f"loop{i}", x0 + 1, x1 - 1, y - 6.5, y + 6.5, z1 - 2.4, z1 - 0.3, "dark"); b.box(f"loop_grip{i}", x0 + 1, x0 + 5, y - 4, y + 4, z1 - 0.3, z1 + 0.5, "case")


def parts(**over):
    """The parts list: bodies in order, each with its shapes, its joint and its mass."""
    p = dict(P0, **over); mu = p["clip_mu"]; B = {}; new = lambda n, parent, origin, joint=None, kg=1.0: B.setdefault(n, Body(n, parent, origin, joint, kg)); deg = math.radians
    drag = p["hinge_drag"]; hinge = lambda lo, hi, fr=drag, **k: dict(type="hinge", axis=(0, 0, 1), range=(deg(lo), deg(hi)), friction=fr, damping=0.004, **k)

    # ---- fixed: posts, outer rails, the outer tab, the lug for the bar's pin, the fork for the bar's other end
    r = new("rack", None, (0, 0, 0))
    r.box("bench", -80, 760, -400, 400, -20, 0, "bench", True)
    for s, n in ((1, "l"), (-1, "r")):
        r.box("post_" + n, *POST_X, s*POST_Y[0], s*POST_Y[1], 0, POST_H, "post", True)
        for i in range(14): z = 14 + i*15.875; r.box(f"hole_{n}{i}", POST_X[0] - 0.2, POST_X[0] + 0.3, s*241 - 4.7, s*241 + 4.7, z - 4.7, z + 4.7, "bench")
        r.box("rail_" + n, 455, 720, s*221.6, s*227.6, 70, 98, "rail", True); r.box("rail_end_" + n, 387.0 if s < 0 else 391.5, 455, s*224.5, s*230.5, 77, 101, "rail", True)
    r.box("outer_stop", OUTER_STOP, OUTER_STOP + 4.5, 208, 230.5, 77, 101, "rail", True); tab(r, "outer_tab", OUTER_STOP, OUTER_Y, mu)
    r.box("lug_drop", 380.3, 399.7, 226.5, 230.3, 46.2, 100.6, "rail"); r.box("lug", 380, 400, 214, 230.6, 46, 51.6, "rail")
    r.box("fork_floor", 372, 409, -231, -213, 49, 51.7, "rail", True); r.box("fork_roof", 382, 409, -231, -213, BAR_TOP + 0.3, 59.8, "rail", True); r.box("fork_stop", BAR_X[1] + 0.1, 409, -231, -213, 49, 59.8, "rail", True)
    r.box("fork_web", 398, 409, -230.5, -226.5, 57, 80, "rail"); r.box("plunger_guide", 383.5, 400.5, -227, -214, 47.2, 49, "rail")

    # ---- the server with its inner rail members and the inner tab
    s = new("server", "rack", (SERVER_X, 0, SERVER_Z + SERVER_H/2), dict(type="slide", axis=(1, 0, 0), range=(0, 0.65), friction=p["rail_drag"], damping=15.0), p["server_kg"]); w = SERVER_W/2; x = SERVER_X; z = SERVER_Z
    s.box("case", x, x + SERVER_D, -w, w, z, z + SERVER_H, "case", True)
    for q, n in ((1, "l"), (-1, "r")): s.box("member_" + n, x, x + SERVER_D, q*w, q*(w + 4.2), 70, 98, "steel", True)
    s.box("inner_bracket", INNER_STOP, x, 175.5, w, 77, 101, "rail", True); tab(s, "inner_tab", INNER_STOP, INNER_Y, mu)
    s.box("frame", x - 0.8, x, -w + 1.5, w - 1.5, z + 1, z + SERVER_H - 1, "panel")
    for i, yc in enumerate((-170.0, -85.0)):                                       # two power supplies: grille, inlet, handle
        s.box(f"psu{i}", x - 2.5, x, yc - 40, yc + 40, z + 4, z + 39, "case")
        for j in range(6): s.box(f"psu{i}_slit{j}", x - 2.8, x - 2.3, yc - 34, yc + 6, z + 8 + j*5, z + 10.6 + j*5, "dark")
        s.box(f"psu{i}_inlet", x - 2.9, x - 2.3, yc + 12, yc + 34, z + 8, z + 26, "dark"); s.box(f"psu{i}_led", x - 3.0, x - 2.3, yc + 30, yc + 34, z + 31, z + 34, "green")
    for i, yc in enumerate((20, 40, 66, 86, 106)): s.box(f"port{i}", x - 1.6, x - 0.6, yc - 7, yc + 7, z + 6, z + 18, "dark")
    for i, yc in enumerate((35, 105)): s.box(f"card{i}", x - 1.8, x - 0.6, yc - 32, yc + 32, z + 23, z + 38, "steel"); s.box(f"card{i}_port", x - 2.4, x - 1.6, yc - 20, yc + 6, z + 26, z + 35, "dark")
    for j in range(5): s.box(f"vent{j}", x - 1.4, x - 0.6, 145, 210, z + 6 + j*5, z + 8.4 + j*5, "dark")

    # ---- the support bar, its plunger, the stop bracket. The bar's hinge ends where the fork stops it, 0.1 mm past home: in PhysX joined parts never touch, so the fork alone would not stop it
    b = new("bar", "rack", (*BAR_PIN, BAR_TOP - BAR_T/2), hinge(-28, 0.013, fr=0.15), 0.40); x0, x1 = BAR_X; z0, z1 = BAR_TOP - BAR_T, BAR_TOP
    b.box("long", x0, x1, -205, 212, z0, z1, "steel", True); b.box("end_front", 397.4, x1, -224.5, -205, z0, z1, "steel", True); b.box("end_rear", x0, 386.5, -224.5, -205, z0, z1, "steel", True)
    b.box("foot", 328, x0, -224.5, -168, z0, z1 - 0.4, "steel", True);                # 0.4 lower than the bar: at a flush seam the sliding arm catches, most of all in PhysX
    b.box("tongue", 383, 397, 212, 226, z0, z1, "steel"); b.cyl("pin", *BAR_PIN, 3, 45, z0, "steel"); b.box("lip", x0, x0 + 1.6, -160, 205, z0 - 4, z0, "steel"); b.box("lip2", x1 - 1.6, x1, -200, 205, z0 - 4, z0, "steel")
    ax, ay = STOP_AXIS
    for i, (a, c) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))): b.box(f"groove{i}", ax + a*1.8, ax + a*7.4, ay + c*1.8, ay + c*7.4, z0 - KEY_H - 0.1, z0, "steel", True, 0.15)
    kp = (p["bar_N"]*0.5)/0.0042
    q = new("plunger", "rack", (393, -220.5, 50), dict(type="slide", axis=(0, 0, 1), range=(-0.0055, 0), stiffness=kp, springref=p["bar_N"]*0.5/kp, travel=(0, -0.0042), damping=2.0, armature=0.01), 0.02)
    q.xz("head", [(387.4, 50.8), (393.4, 55.4), (396.9, 55.4), (396.9, 46), (387.4, 46)], -224, -217, "yellow", True, 0.15); q.box("yoke", 388.3, 395.7, -235.7, -217, 44.2, 45.8, "yellow"); q.box("finger_tab", 345, 396, -236, -227.5, 44, 46, "yellow", True)
    ks = (p["stop_N"]*0.5)/(PRESS/1e3)
    g = new("stop_slide", "bar", (ax, ay, 60), dict(type="slide", axis=(0, 0, 1), range=(-PRESS/1e3, 0), stiffness=ks, springref=p["stop_N"]*0.5/ks, travel=(0, -PRESS/1e3), damping=1.0, armature=0.004), 0.008); g.cyl("post", ax, ay, 2.4, z1, 60 + STOP_H + 1, "steel")
    k = new("stop_bracket", "stop_slide", (ax, ay, 60), hinge(-1.5, 91.5, fr=0.012), 0.045)
    k.box("plate", ax - STOP_T/2, ax + STOP_T/2, ay, ay + STOP_L, 60.2, 60.2 + STOP_H, "blue", True); k.cyl("barrel", ax, ay, 4.6, 60.2, 60.2 + STOP_H, "blue")
    for n, c in (("a", 1), ("b", -1)): k.box("key_" + n, ax - 1.5, ax + 1.5, ay + c*3.0, ay + c*8.0, z0 - KEY_H - 0.1, z0 - 0.1, "blue", True, 0.15)

    # ---- the arm: inner basket (free), elbow, outer basket, and at each free end a hinged clip with its catch
    sh = p["arm_kg"]/1.10; ex, ey = ELBOW; mid = LEVEL + BASKET_H/2
    i = new("inner_basket", None, (ex, ey, mid), dict(type="free"), 0.50*sh); basket(i, 392.0, INNER_L, [(437.0, 159.0), (423.0, 173.0)]); i.cyl("elbow", ex, ey, 6.0, LEVEL + 1.5, LEVEL + BASKET_H, "case", True); i.box("elbow_lug", ex, 396, ey, END_Y + 1, LEVEL + 6, LEVEL + BASKET_H - 6)
    for j, zz in enumerate((LEVEL + 3, 76)): i.box(f"lug{j}", 392, 400, 172, 192, zz - 2, zz + 2)
    o = new("outer_basket", "inner_basket", (ex, ey, mid), hinge(-1.0, 170), 0.48*sh); basket(o, 342.0, OUTER_L, [(387.0, 172.0), (358.0, 172.0), (350.0, 200.0)], cut_rear=12.0, low=LEVEL + 21); o.box("elbow_lug", 383, ex, ey, END_Y + 1, LEVEL + 6, LEVEL + BASKET_H - 6)
    for j, zz in enumerate((LEVEL + 3, 76)): o.box(f"lug{j}", 342, 350, 199, 222, zz - 2, zz + 2)
    F1, F0 = p["catch_N"], 0.55*p["catch_N"]; arm = (CATCH_FACE - CATCH_AXIS[0])/1e3; lift = (TOOTH_H - CATCH_LOW + 0.05)/1e3/arm; kc = (F1 - F0)*arm/lift
    catch = dict(type="hinge", axis=(0, -1, 0), range=(0, 0.30), stiffness=kc, springref=-F0*arm/kc, travel=(0, lift), damping=0.0006, armature=2e-6)
    for side, parent, stop, y, piv, lim in (("inner", "inner_basket", INNER_STOP, INNER_Y, INNER_PIVOT, (-5, 100)), ("outer", "outer_basket", OUTER_STOP, OUTER_Y, OUTER_PIVOT, (-100, 7))):
        e = new(side + "_clip", parent, (*piv, 75), hinge(*lim), 0.055*sh); c = new(side + "_catch", side + "_clip", (stop + CATCH_AXIS[0], y, TAB_TOP + CATCH_AXIS[1]), dict(catch), 0.005*sh); clip(e, c, stop, y, piv, mu)
    return list(B.values())


NOHIT = [("rack", "server"), ("rack", "plunger"), ("inner_basket", "inner_catch"), ("outer_basket", "outer_catch")]     # joined or sliding in each other: never tested for contact by the solver
g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def mjcf(keys="", extra="", tail="", eq="", timestep=0.0002, **over):
    """The MuJoCo file. Joint zero is the fitted pose; the keyframes hold the start and the finished state. extra, tail, eq: more XML for the world, the end and the equalities (robot hands)."""
    B = parts(**over); by = {b.name: b for b in B}; kids = {}; [kids.setdefault(b.parent, []).append(b) for b in B]; mesh = []

    def shape(q, o):
        c = "hit" if "_hit_" in q.name else "part" if q.hit else "look"; a = f'<geom name="{q.name}" class="{c}" pos="{g(*(q.pos - o)/1e3)}" material="{q.mat}"' + (f' friction="{q.mu:g} 0.001 0.0001"' if q.mu and q.hit else "")
        if q.kind == "hull": mesh.append(f'<mesh name="{q.name}" vertex="{"  ".join(g(*v/1e3) for v in q.pts)}"/>'); return a + f' type="mesh" mesh="{q.name}"/>'
        return a + (f' type="box" size="{g(*q.size/1e3)}"/>' if q.kind == "box" else f' type="cylinder" size="{g(q.size[0]/1e3, q.size[1]/1e3)}"/>')

    def body(b, pad="    "):                                            # solreffriction, solimpfriction: with MuJoCo's defaults a hinge that carries only a 60 g clip slips at a fraction of its set drag
        o = by[b.parent].origin if b.parent else np.zeros(3); L = [f'{pad}<body name="{b.name}" pos="{g(*(b.origin - o)/1e3)}">']; j = b.joint; c, I = b.inertia()
        if j and j["type"] == "free": L.append(f'{pad}  <freejoint name="arm"/>')
        elif j:
            lim = ' solreflimit="0.0006 1" solimplimit="0.99 0.9995 0.0001"' + (' solreffriction="0.0004 1" solimpfriction="0.9999 0.9999 0.001"' if j.get("friction") else ""); L.append(f'{pad}  <joint name="{b.name}" type="{j["type"]}" axis="{g(*j["axis"])}" range="{g(*j["range"])}" damping="{j.get("damping", 0):g}" frictionloss="{j.get("friction", 0):g}" stiffness="{j.get("stiffness", 0):.6g}" springref="{j.get("springref", 0):.6g}" armature="{j.get("armature", 1e-5):g}"{lim}/>')
        if j: L.append(f'{pad}  <inertial pos="{g(*(c - b.origin)/1e3)}" mass="{b.kg:.5g}" fullinertia="{g(I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])}"/>')
        L += [f"{pad}  {shape(q, b.origin)}" for q in b.shapes]
        for k in kids.get(b.name, []): L += body(k, pad + "  ")
        return L + [f"{pad}</body>"]

    W = [x for b in kids[None] for x in body(b)]
    mats = "".join(f'<material name="{n}" rgba="{g(*c)} 1" specular="0.45" shininess="0.5"/>' for n, c in MATS.items()); nl = "\n    "
    return f'''<!-- 1U cable management arm with rail tabs, support bar, stop bracket and server rear. CC0 1.0, public domain. Made by cable_arm.py; change numbers there.
     Metres, kilograms, seconds. x away from the robot, y to its left, z up, bench top z = 0. Joint zero = everything fitted. Keyframes: start, task, finished. -->
<mujoco model="cable_arm">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:g}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>
  <statistic center="0.4 0 0.08" extent="0.7"/>
  <visual><global offwidth="2000" offheight="1500"/><quality shadowsize="8192"/><map znear="0.02"/></visual>
  <default>
    <default class="part"><geom group="1" condim="4" friction="0.25 0.001 0.0001" solref="0.0006 1" solimp="0.99 0.9995 0.00005"/></default>
    <default class="hit"><geom group="3" condim="4" friction="0.25 0.001 0.0001" solref="0.0006 1" solimp="0.99 0.9995 0.00005"/></default>
    <default class="look"><geom group="2" contype="0" conaffinity="0"/></default>
  </default>
  <asset>
    {mats}
    {nl.join(mesh)}
  </asset>
  <worldbody>
    <light pos="-0.4 -0.5 1.4" dir="0.5 0.45 -1" diffuse="0.6 0.6 0.6"/><geom name="ground" type="plane" size="3 3 0.1" pos="0 0 -0.75" rgba="0.95 0.95 0.95 1"/>
{chr(10).join(W)}{extra}
  </worldbody>
  <contact>
    {nl.join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in NOHIT)}
  </contact>
  <equality><joint name="front_latches" joint1="server" polycoef="0 0 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>{eq}</equality>
{tail}{keys}</mujoco>
'''


# ------------------------------------------------------------------- states --------------------------------------------------------------------
def put(m, d, elbow_xy=ELBOW, z=None, yaw=0.0, open_deg=0.0, bar_deg=0.0, stop_deg=0.0, server=0.0, quat=None, **joints):
    """Sets the parts by hand: hinge axis of the arm in mm, turns in degrees, server travel in mm, any other joint by name in rad or m."""
    import mujoco as mj
    q = d.qpos; a = m.joint("arm").qposadr[0]; h = math.radians(yaw)/2; z = LEVEL + BASKET_H/2 if z is None else z
    q[a:a + 3] = np.array([*elbow_xy, z])/1e3; q[a + 3:a + 7] = quat if quat is not None else (math.cos(h), 0, 0, math.sin(h)); J = dict(outer_basket=math.radians(open_deg), bar=-math.radians(bar_deg), stop_bracket=math.radians(stop_deg), server=server/1e3); J.update(joints)
    for n, v in J.items(): q[m.joint(n).qposadr[0]] = v
    d.qvel[:] = 0; mj.mj_forward(m, d)


START = dict(elbow_xy=ELBOW_START, z=BASKET_H/2 + 0.05, open_deg=OPEN_START, bar_deg=20.0)       # the arm on the bench, the bar swung out on its pin, the stop bracket shut
TASK = dict(START, bar_deg=0.0)                                                                  # exactly the task's published start: the bar already in place


def keyframes(**over):
    import mujoco as mj
    m = mj.MjModel.from_xml_string(mjcf(**over)); d = mj.MjData(m); K = []
    for n, s in (("start", START), ("task", TASK), ("finished", {})):
        mj.mj_resetData(m, d); put(m, d, **s)
        for _ in range(3000): mj.mj_step(m, d)
        K.append(f'    <key name="{n}" qpos="{" ".join(f"{v:.7g}" for v in d.qpos)}"/>')
    return "  <keyframe>\n" + "\n".join(K) + "\n  </keyframe>\n"


# -------------------------------------------------------------------- USD ---------------------------------------------------------------------
def usd(path, start=None, latches=True, **over):
    """The Isaac Sim / Isaac Lab file, with plain UsdPhysics joints, drives, masses and friction. Two articulations: fixture (rack, server, bar, plunger, stop bracket) and arm.
    Springs are drives that aim at the closed position and have the spring's force at 70 % of its travel as their limit, so they press with a steady force. (A preloaded spring would aim beyond the joint's stop, and importers treat
    such targets differently: Newton 1.9 moves them to the middle of the range.) The dry drag of a hinge is a drive without stiffness whose limit is the drag.
    For PhysX: overlaps are pushed apart at 0.2 m/s at most, 64 solver passes, a little armature on the light hinges. The parts stand in their start pose; joint zero is the fitted pose, as in the MuJoCo file. The server's front latches are a fixed joint: switch it off (physics:jointEnabled) to pull the server out, or write the file with latches=False."""
    import mujoco as mj
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf
    p = dict(P0, **over); B = parts(**over); by = {b.name: b for b in B}; m = mj.MjModel.from_xml_string(mjcf(**over)); d = mj.MjData(m); put(m, d, **(START if start is None else start)); FIX = ("rack", "server", "bar", "plunger", "stop_slide", "stop_bracket")
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdPhysics.SetStageKilogramsPerUnit(st, 1.0); st.SetMetadata("comment", "1U cable management arm with rail tabs, support bar, stop bracket and server rear. CC0 1.0, public domain. Made by cable_arm.py.")
    root = UsdGeom.Xform.Define(st, "/cable_arm"); st.SetDefaultPrim(root.GetPrim()); V3, Q = Gf.Vec3f, lambda q: Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])); num = lambda prim, n, v, t=Sdf.ValueTypeNames.Float: prim.CreateAttribute(n, t).Set(v)
    sc = UsdPhysics.Scene.Define(st, "/PhysicsScene"); sc.CreateGravityDirectionAttr(V3(0, 0, -1)); sc.CreateGravityMagnitudeAttr(9.81); sc.GetPrim().AddAppliedSchema("PhysxSceneAPI"); num(sc.GetPrim(), "physxScene:timeStepsPerSecond", 1000, Sdf.ValueTypeNames.UInt)
    look, phys = {}, {}
    for n, c in MATS.items(): M = look[n] = UsdShade.Material.Define(st, f"/cable_arm/materials/{n}"); s = UsdShade.Shader.Define(st, f"/cable_arm/materials/{n}/s"); s.CreateIdAttr("UsdPreviewSurface"); s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(V3(*c)); s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45); M.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    def friction(mu):
        if mu not in phys: M = UsdShade.Material.Define(st, f"/cable_arm/materials/mu_{round(mu*1000)}"); a = UsdPhysics.MaterialAPI.Apply(M.GetPrim()); a.CreateStaticFrictionAttr(mu); a.CreateDynamicFrictionAttr(mu); a.CreateRestitutionAttr(0.0); phys[mu] = M
        return phys[mu]
    for g_ in ("fixture", "arm"): x = UsdGeom.Xform.Define(st, f"/cable_arm/{g_}").GetPrim(); UsdPhysics.ArticulationRootAPI.Apply(x); x.AddAppliedSchema("PhysxArticulationAPI"); num(x, "physxArticulation:enabledSelfCollisions", True, Sdf.ValueTypeNames.Bool); num(x, "physxArticulation:solverPositionIterationCount", 64, Sdf.ValueTypeNames.Int); num(x, "physxArticulation:solverVelocityIterationCount", 4, Sdf.ValueTypeNames.Int)
    at = lambda n: f"/cable_arm/{'fixture' if n in FIX else 'arm'}/{n}"
    for b in B:
        X = UsdGeom.Xform.Define(st, at(b.name)); X.AddTranslateOp().Set(Gf.Vec3d(*map(float, d.body(b.name).xpos))); X.AddOrientOp().Set(Q(d.body(b.name).xquat)); P = X.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(P); P.AddAppliedSchema("PhysxContactReportAPI"); num(P, "physxContactReport:threshold", 0.0); P.AddAppliedSchema("PhysxRigidBodyAPI"); num(P, "physxRigidBody:maxDepenetrationVelocity", 0.2); c, I = b.inertia(); w, R = np.linalg.eigh(I); R = R if np.linalg.det(R) > 0 else -R; q = np.zeros(4); mj.mju_mat2Quat(q, R.flatten())
        M = UsdPhysics.MassAPI.Apply(P); M.CreateMassAttr(b.kg if b.joint else 60.0); M.CreateCenterOfMassAttr(V3(*map(float, (c - b.origin)/1e3))); M.CreateDiagonalInertiaAttr(V3(*map(float, w))); M.CreatePrincipalAxesAttr(Q(q))
        for s in b.shapes:
            n = f"{at(b.name)}/{s.name[len(b.name) + 1:]}"; pos = (s.pos - b.origin)/1e3
            if s.kind == "box": g_ = UsdGeom.Cube.Define(st, n); g_.CreateSizeAttr(1.0); g_.CreateExtentAttr([V3(-.5, -.5, -.5), V3(.5, .5, .5)])
            elif s.kind == "cyl": g_ = UsdGeom.Cylinder.Define(st, n); r, h = s.size[0]/1e3, s.size[1]/1e3; g_.CreateRadiusAttr(r); g_.CreateHeightAttr(2*h); g_.CreateAxisAttr("Z"); g_.CreateExtentAttr([V3(-r, -r, -h), V3(r, r, h)])
            else:
                from scipy.spatial import ConvexHull
                v = s.pts/1e3; H = ConvexHull(v*1e3); F = [list(f) if np.dot(np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]]), e[:3]) > 0 else list(f[::-1]) for f, e in zip(H.simplices, H.equations)]
                g_ = UsdGeom.Mesh.Define(st, n); g_.CreatePointsAttr([V3(*map(float, a)) for a in v]); g_.CreateFaceVertexCountsAttr([3]*len(F)); g_.CreateFaceVertexIndicesAttr([int(i) for f in F for i in f]); g_.CreateSubdivisionSchemeAttr("none"); g_.CreateExtentAttr([V3(*map(float, v.min(0))), V3(*map(float, v.max(0)))])
            g_.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos))); G = g_.GetPrim()
            if s.kind == "box": g_.AddScaleOp().Set(V3(*map(float, 2*s.size/1e3)))
            UsdShade.MaterialBindingAPI.Apply(G).Bind(look[s.mat])
            if s.hit:
                UsdPhysics.CollisionAPI.Apply(G); G.AddAppliedSchema("PhysxCollisionAPI"); num(G, "physxCollision:contactOffset", 0.0005); num(G, "physxCollision:restOffset", 0.0); UsdShade.MaterialBindingAPI(G).Bind(friction(s.mu or 0.25), UsdShade.Tokens.weakerThanDescendants, "physics")
                if s.kind == "hull": UsdPhysics.MeshCollisionAPI.Apply(G).CreateApproximationAttr("convexHull")
            if "hit_" in s.name: g_.CreatePurposeAttr("guide")
    def fixed(n, a, b_): J = UsdPhysics.FixedJoint.Define(st, f"/cable_arm/fixture/joints/{n}"); a and J.CreateBody0Rel().SetTargets([at(a)]); J.CreateBody1Rel().SetTargets([at(b_)]); return J
    J = fixed("rack_to_world", None, "rack"); J.CreateLocalPos0Attr(V3(0, 0, 0)); J.CreateLocalPos1Attr(V3(0, 0, 0))
    for b in B:
        j = b.joint
        if not j or j["type"] == "free": continue
        turn = j["type"] == "hinge"; k = 180/math.pi if turn else 1.0; J = (UsdPhysics.RevoluteJoint if turn else UsdPhysics.PrismaticJoint).Define(st, f"/cable_arm/{'fixture' if b.name in FIX else 'arm'}/joints/{b.name}"); axis = j["axis"]; ax = "XYZ"[int(np.argmax(np.abs(axis)))]; flip = Gf.Quatf(0, 1, 0, 0) if sum(axis) < 0 else Gf.Quatf(1, 0, 0, 0)
        J.CreateBody0Rel().SetTargets([at(b.parent)]); J.CreateBody1Rel().SetTargets([at(b.name)]); J.CreateLocalPos0Attr(V3(*map(float, (b.origin - by[b.parent].origin)/1e3))); J.CreateLocalPos1Attr(V3(0, 0, 0)); J.CreateLocalRot0Attr(flip); J.CreateLocalRot1Attr(flip)
        J.CreateAxisAttr(ax); J.CreateLowerLimitAttr(j["range"][0]*k); J.CreateUpperLimitAttr(j["range"][1]*k); kind = "angular" if turn else "linear"; D = UsdPhysics.DriveAPI.Apply(J.GetPrim(), kind); D.CreateTypeAttr("force"); spring = j.get("stiffness", 0)
        if spring: F = spring*abs(j["springref"] - 0.7*j["travel"][1]); D.CreateStiffnessAttr(float(10*F/abs(j["travel"][1])/k)); D.CreateDampingAttr(j["damping"]/k); D.CreateMaxForceAttr(float(F)); D.CreateTargetPositionAttr(0.0)
        else: D.CreateStiffnessAttr(0.0); D.CreateDampingAttr((20.0 if turn else 2000.0)/k); D.CreateMaxForceAttr(j["friction"]); D.CreateTargetVelocityAttr(0.0)
        J.GetPrim().AddAppliedSchema("PhysxJointAPI"); num(J.GetPrim(), "physxJoint:armature", {"inner_clip": 1e-4, "outer_clip": 1e-4}.get(b.name, float(j.get("armature", 0))))                   # light parts between heavy ones: a little armature keeps PhysX calm
        q = float(d.qpos[m.joint(b.name).qposadr[0]])*k; J.GetPrim().AddAppliedSchema(f"PhysicsJointStateAPI:{kind}"); num(J.GetPrim(), f"state:{kind}:physics:position", q); num(J.GetPrim(), f"state:{kind}:physics:velocity", 0.0)
    J = fixed("front_latches", "rack", "server"); J.CreateLocalPos0Attr(V3(*map(float, by["server"].origin/1e3))); J.CreateLocalPos1Attr(V3(0, 0, 0)); J.CreateExcludeFromArticulationAttr(True); J.CreateJointEnabledAttr(latches)
    for a, c in NOHIT:
        if by[c].parent != a: UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath(at(a))).CreateFilteredPairsRel().AddTarget(at(c))
    st.GetRootLayer().Export(path); return path


if __name__ == "__main__":
    open("cable_arm.xml", "w").write(mjcf(keyframes())); print("cable_arm.xml")
    try: print(usd("cable_arm.usda"))
    except ImportError as e: print("cable_arm.usda not written, usd-core is missing:", e)
