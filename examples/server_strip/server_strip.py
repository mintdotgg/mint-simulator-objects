"""server_strip.py: a generic 2U rack server that comes apart in five stages, as MJCF for MuJoCo.

    1 air shroud    lifts straight up out of four guide slots
    2 retaining bar held by a press latch at its front end and a quarter-turn knob at its rear plate
    3 riser board   plugged into a sprung connector, two guides keep it from tilting
    4 fan           one of six; a finger latch holds it in the cage, a sprung plug holds it in the board
    5 fan cage      held by two levers, whose hooks reach under studs in the side walls

Nothing is scripted. Every hold is a shape that touches another shape, a spring or friction: no weld, no switch, no callback.
Each part is a free body. X runs from the ears (0) to the rear wall (678.8), Y to the right if you stand behind the server, Z up from its underside.
Sizes are in mm here and in metres in the file.

    python server_strip.py                                   writes server_strip.xml and server_strip_released.xml
    python server_strip.py riser_pull_N=22 riser_guide=0.8   the same with other values of P0
"""
import math
import sys

# ==================================================================================== 1. sizes in mm, each with its source
# [M] owner's manual of a common 2U server (PowerEdge R740xd), table 15, page 26
# [G] outlines of the five parts in a published picture from above, with a 10 cm scale bar
# [R] listing of a parts dealer (the weights were read on the page, the sizes of fan and shroud only in a search result)      [P] scaled from a photograph (manual page 72, or the dealer's)      [E] estimated, a free choice

# chassis
OUT_W, EAR_W, OUT_H = 434.0, 482.0, 86.8      # [M] body width Xb, width over the ears Xa, height Y
DEPTH, FRONT = 678.8, 22.0                    # [M] ears to rear wall Zb, front part before the ears Za without bezel
IN = 214.0                                    # [E] half the clear width, so the side walls are 3 mm
BOARD = 8.0                                   # [E] top of the system board

# 1 air shroud
SHROUD_X = (240.0, 481.0)                     # [G] 234 mm deep in the outline; the first 12 mm here are the lip
SKIRT, TAB_END = 208.7, 213.0                 # [G] half the length over the tabs: 426 here, 430 in the outline; [E] outside of the skirt
SHROUD_TOP, SHROUD_LIP = 68.0, 83.0           # [E] top of the plate, top of the lip over the fans (a dealer lists 50 mm height [R], 53 here)
TABS, TAB_W, TAB_NOSE = (272.0, 428.0), 10.0, 10.0    # [E] where the two tabs of each side stand, their width, height of their tapered end
SHROUD_SEAT, SLOT_TOP, SLOT_LEAD = 30.0, 66.0, 12.0   # [E] the tabs stand at 30, the slots are straight up to 66: 36 mm of guided travel; pointed tips above

# 2 retaining bar
BAR_X, WEB_Y = (436.0, 668.0), (-64.0, -62.0)         # [G] 234 mm along X (the outline 238); [E] its web, 2 mm thick
PLATE_X, PLATE_Y, PLATE_Z = (668.0, 670.0), (-28.0, 208.0), (46.0, 82.0)   # [G] rear plate, 272 mm from the web to its far end; [E] height
FORK_X, FORK_TOP, TONGUE_Z = (476.0, 484.0), 46.0, 34.0       # [E] front guide: where, top of its straight part, lower end of the tongue in it
PLATE_SLOT_Y, PLATE_SLOT_TOP = (-20.0, 174.0), 62.0   # [E] the two slots of the rear plate
LEDGE_Y, LEDGE_Z, BAR_HOOK, BAR_PRESS = -71.5, 36.0, 2.5, 3.4   # [E] edge and underside of the ledge at the front latch, how far its hook reaches under, how far it slides
KNOB, TONGUE_L, KNOB_LEDGE = (654.0, 60.0), 16.0, (647.0, 65.5) # [E] axis of the knob, length of its tongue, edge and underside of its ledge (9 mm of overlap)

# 3 riser board
RISER_X, RISER_Y = (414.0, 675.0), -44.0      # [G] 261 mm long, plane of the board
RISER_T, RISER_Z = 1.6, (20.0, 31.0, 50.0)    # [E] thickness; lower edge of the wide part, of the long strip, top edge ([P] 30 and 19 mm high)
GUIDE_X, GUIDE_TOP = ((416.0, 428.0), (655.0, 666.0)), (43.0, 40.0)        # [E] front and rear guide, top of their straight parts
PLUG_X, PLUG_Y = 499.25, 8.0                  # [P] middle of the connector: 85 mm from the front end, 8 mm beside the board
RISER_PLUG, RISER_NOSE = (15.0, 4.0), 4.0     # [P] length; [E] thickness and tapered end of the blade
RISER_SOCKET, RISER_BITE = (19.0, 16.5), 0.35 # [E] top of the socket, height of its contacts, how far each contact is pushed back

# 4 the fan that comes out
FAN_BAY = 3                                   # [G] it stands beside the middle bracket
FAN_W, FAN_D, FAN_Z = 60.4, 47.0, (19.0, 80.0)        # [P] width; [G] [R] depth; [E] body from 19 to 80 (71 mm with its plug, a dealer lists 75 [R])
FAN_HINGE, FAN_HOOK, STRIKE = 40.0, 2.7, (66.0, 70.0) # [E] hinge height of the finger latch, how far its hook stands out, the strike that holds it
FAN_PLUG_Y, FAN_PLUG, FAN_NOSE = 17.0, (14.0, 3.0), 3.0       # [P] the plug stands off the middle of the fan (about 20 in the photograph); [E] length, thickness, tapered end
FAN_SOCKET, FAN_BITE = (18.0, 15.5), 0.30     # [E] as for the riser

# 5 fan cage
CAGE_X, CAGE_Z = (190.0, 250.0), (10.0, 79.0) # [G] 71 mm deep over the levers, 74 here; [E] height
PITCH, MID = 62.4, 17.6                       # [P] pitch of the bays, width of the middle bracket
RAIL_X, RAIL_TOP, RAIL_IN = (192.0, 200.0), 58.0, 209.0       # [E] rail in each side wall: along X, top of its straight part, inner face
GROOVE_X, GROOVE_TOP = (187.0, 206.0), 72.0   # [E] the groove in the end of the cage that runs on it
PIVOT, STUD_D, STUD_R = (232.0, 62.0), 14.0, 3.0      # [E] lever axis (x, z), stud below it, radius of the stud
LEVER_L = 56.0                                # [P] length of a release lever

# ==================================================================================== 2. what you tune: clearances, friction, forces. All estimated
P0 = dict(
    # clearance in mm on each side
    shroud_slot=0.6, shroud_side=0.8,         # tab in its slot along X; skirt to the slot ribs along Y
    bar_fork=0.6, bar_slot=0.6,               # tongue in the front fork along Y; rear plate in its slots along X
    riser_guide=0.5,                          # board in its two guides along Y
    fan_side=0.5, fan_depth=0.6,              # fan in its bay along Y and X
    cage_rail=0.6, cage_side=2.0,             # groove on its rail along X; ends of the cage to the side walls along Y
    latch_gap=0.5,                            # play of every latch before it holds
    # friction
    mu=0.25, mu_plug=0.30, mu_latch=0.15,     # guides; contacts of the two connectors; sliding faces of the latches
    # forces
    riser_pull_N=30.0, fan_plug_N=12.0,       # pull that frees the riser and the fan's plug, without the weight of the part
    fan_press_N=8.0, bar_press_N=8.0,         # finger force at which the fan latch and the bar's front latch let go
    lever_N=4.0, knob_Nm=0.10,                # force at the tip of a cage lever; torque on the knob
    # masses in kg: a dealer lists 0.45 for the shroud, 0.18 for the riser, 0.60 for the bare cage [R], 0.13 for a fan (search result only); the bar is estimated
    shroud_kg=0.45, bar_kg=0.35, riser_kg=0.18, fan_kg=0.13, cage_kg=0.60,
    # solver
    dt=0.0005, iterations=100)

BAY = [s*(MID/2 + PITCH*(k + 0.5)) for s, k in ((1, 2), (1, 1), (1, 0), (-1, 0), (-1, 1), (-1, 2))]     # middle of bays 1 to 6
FAN_Y = BAY[FAN_BAY - 1]
PARTS = ("shroud", "bar", "riser", "fan", "cage")     # in the order they come out
CENTRE = dict(shroud=(364, 0, 56), bar=(610, 50, 62), riser=(544.5, RISER_Y, 36), fan=(220, FAN_Y, 50), cage=(220, 0, 45))      # origin of each body, seated
GRIP = dict(shroud=(350, 0, 78), bar=(669, 120, 78), riser=(462, RISER_Y, 44), fan=(220, FAN_Y - 1.4, 74), cage=(220, 0, 70))   # where a gripper holds it
HOLD_N = dict(shroud=20.0, bar=40.0, riser=10.0, fan=30.0, cage=75.0)   # stated hold without the release: shroud sideways, the others upwards. The tests pull twice as hard


# ==================================================================================== 3. helpers
g = lambda *v: " ".join(f"{x:.6g}" for x in v)
CUBE = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))


class Part:
    """The shapes of one body. Takes server coordinates in mm, writes metres in the body's own frame.
    Classes: part = seen and solid, hit = solid but hidden, look = seen only, blade = a plug that also meets the sprung contacts."""

    def __init__(s, name, at, assets):
        s.name, s.at, s.out, s.solid, s.assets = name, at, [], [], assets

    def loc(s, *p):
        return [(a - b)/1000 for a, b in zip(p, s.at)]

    def add(s, n, kind, mat, cls, extra):
        s.out.append(f'<geom name="{s.name}_{n}" {kind} material="{mat}" class="{cls}"' + "".join(f' {k}="{v}"' for k, v in extra.items()) + "/>")

    def box(s, n, x, y, z, mat="steel", cls="part", **k):
        q = [sorted(v) for v in (x, y, z)]
        if cls != "look": s.solid.append(q)
        s.add(n, f'type="box" size="{g(*((b - a)/2000 for a, b in q))}" pos="{g(*s.loc(*(sum(v)/2 for v in q)))}"', mat, cls, k)

    def mesh(s, n, pts, mat="steel", cls="part", faces=None, **k):
        """A convex piece from its corner points; with faces, any surface (for looks only)."""
        f = "" if faces is None else f' inertia="shell" face="{" ".join(str(i) for t in faces for i in t)}"'
        s.assets.append(f'<mesh name="{s.name}_{n}" vertex="{"  ".join(g(*s.loc(*p)) for p in pts)}"{f}/>')
        s.add(n, f'type="mesh" mesh="{s.name}_{n}"', mat, cls, k)

    def looks(s, n, surface, mat):
        s.mesh(n, surface[0], mat, "look", surface[1])

    def taper(s, n, low, high, mat="steel", cls="part", **k):
        """A block between two rectangles (x0, x1, y0, y1, z): chamfers and pointed tips."""
        s.mesh(n, [(x, y, r[4]) for r in (low, high) for x in r[:2] for y in r[2:4]], mat, cls, **k)
        s.solid.append([[min(low[0], high[0]), max(low[1], high[1])], [min(low[2], high[2]), max(low[3], high[3])], [low[4], high[4]]])

    def prism(s, n, plane, pts, lo, hi, mat="steel", cls="part", **k):
        """A convex outline in the plane "xz" or "yz", drawn from lo to hi along the third axis."""
        s.mesh(n, [(a, t, b) if plane == "xz" else (t, a, b) for a, b in pts for t in (lo, hi)], mat, cls, **k)

    def rod(s, n, a, b, r, mat="steel", cls="part", kind="cylinder", **k):
        s.add(n, f'type="{kind}" size="{g(r/1000)}" fromto="{g(*s.loc(*a), *s.loc(*b))}"', mat, cls, k)

    def site(s, n, *p):
        s.out.append(f'<site name="{n}" pos="{g(*s.loc(*p))}" size="0.001" rgba="0 0 0 0"/>')

    def inertial(s, mass):
        """Centre of mass and inertia from the solid boxes, all of the same density."""
        V = [math.prod(b - a for a, b in q) for q in s.solid]; T = sum(V)
        c = [sum(v*sum(q[i])/2 for v, q in zip(V, s.solid))/T for i in range(3)]; I = [[0.0]*3 for _ in range(3)]
        for v, q in zip(V, s.solid):
            m = mass*v/T; d = [(sum(q[i])/2 - c[i])/1000 for i in range(3)]; e = [((q[i][1] - q[i][0])/1000)**2/12 for i in range(3)]
            for i in range(3):
                I[i][i] += m*(sum(e) - e[i] + sum(t*t for t in d) - d[i]*d[i])
                for j in range(3):
                    if i != j: I[i][j] -= m*d[i]*d[j]
        return f'<inertial mass="{mass:.6g}" pos="{g(*s.loc(*c))}" fullinertia="{g(I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2])}"/>'

    def body(s, lift, mass, inside=""):
        """The part as a free body; lift: mm above its seat."""
        return f'''
      <body name="{s.name}" pos="{g(s.at[0]/1000, s.at[1]/1000, (s.at[2] + lift)/1000)}">
        <freejoint name="{s.name}"/>
        {s.inertial(mass)}
        {(chr(10) + "        ").join(s.out)}{inside}
      </body>'''

    def limb(s, on, mass, joint, euler=""):
        """A latch, knob or lever that moves on another part."""
        return f'''
        <body name="{s.name}" pos="{g(*on.loc(*s.at))}"{euler}>{s.inertial(mass)}
          {joint}
          {" ".join(s.out)}</body>'''


def blocks(boxes):
    """Corner points and faces of many boxes in one surface: fins, memory modules."""
    P, F = [], []
    for x, y, z in boxes: o = len(P); P += [(a, b, c) for a in x for b in y for c in z]; F += [tuple(o + i for i in t) for t in CUBE]
    return P, F


def ringed(x0, x1, yc, w, z0, z1, r, n=40):
    """A plate across X with one round hole: fan housings and the walls of the cage."""
    zc, h, k = (z0 + z1)/2, (z1 - z0)/2, 2*n; P, F = [], []
    for x in (x0, x1):
        for i in range(n): c, q = math.cos(2*math.pi*i/n), math.sin(2*math.pi*i/n); t = min((w/2)/max(abs(c), 1e-9), h/max(abs(q), 1e-9)); P += [(x, yc + r*c, zc + r*q), (x, yc + t*c, zc + t*q)]
    for i in range(n):
        a, b = 2*i, 2*((i + 1) % n)
        F += [(a, a + 1, b + 1), (a, b + 1, b), (k + a, k + b + 1, k + a + 1), (k + a, k + b, k + b + 1), (a, b, k + b), (a, k + b, k + a), (a + 1, k + b + 1, b + 1), (a + 1, k + a + 1, k + b + 1)]
    return P, F


def impeller(x, yc, zc, r0, r1, n=7):
    P, F = [], []
    for i in range(n):
        o = len(P)
        for r, s in ((r0, 0.35), (r1, 0.62)):
            for dx, da in ((-8.0, -s), (8.0, s)):
                for t in (-0.6, 0.6): a = 2*math.pi*i/n + da*0.6; P.append((x + dx + t*0.7, yc + r*math.cos(a), zc + r*math.sin(a) + t*0.7))
        F += [tuple(o + i for i in t) for t in CUBE]
    return P, F


def fan_looks(q, yc):
    x0, x1, z0, zc = 220 - FAN_D/2, 220 + FAN_D/2, FAN_Z[0], 41.7
    q.looks(f"housing{yc:.0f}", ringed(x0, x1, yc, FAN_W, z0, 64.4, 22.4), "black"); q.looks(f"blades{yc:.0f}", impeller(214, yc, zc, 9.5, 21.6), "dark")
    q.rod(f"hub{yc:.0f}", (204, yc, zc), (236, yc, zc), 9.5, "dark", "look"); q.rod(f"disc{yc:.0f}", (236, yc, zc), (236.6, yc, zc), 8.5, "paper", "look")


# ==================================================================================== 4. the server
def chassis(c, p):
    c.box("floor", (-FRONT, DEPTH), (-OUT_W/2, OUT_W/2), (0, 2)); c.box("face", (-FRONT, 0), (-OUT_W/2, OUT_W/2), (2, OUT_H), "lid"); c.box("drives", (0, 112), (-IN, IN), (2, OUT_H), "lid")
    c.box("board", (182, 676), (-IN + 2, IN - 2), (BOARD - 2, BOARD), "pcb"); c.box("backplane", (112, 115), (-200, 200), (8, 78), "pcb")
    c.box("expander", (120, 164), (-60, 190), (44, 46), "pcb"); c.box("expander_foot", (128, 156), (-50, 180), (2, 44), "dark")
    for s, n in ((1, "r"), (-1, "l")):
        c.box(f"wall_{n}", (0, DEPTH), (s*IN, s*OUT_W/2), (2, OUT_H)); c.box(f"ear_{n}", (-3, 0), (s*OUT_W/2, s*EAR_W/2), (0, OUT_H))
        for i, x in enumerate(TABS):                          # slots for the shroud: two pointed ribs and a stop
            f = SKIRT + p["shroud_side"]; q = TAB_W/2 + p["shroud_slot"]; ys = sorted((s*f, s*IN))
            for e, m in ((-1, "a"), (1, "b")):
                xs = sorted((x + e*q, x + e*(q + 5))); tip = (xs[0], xs[1] - 4) if e < 0 else (xs[0] + 4, xs[1])
                c.box(f"slot_{n}{i}{m}", xs, ys, (2, SLOT_TOP)); c.taper(f"slot_tip_{n}{i}{m}", (*xs, *ys, SLOT_TOP), (*tip, *sorted((s*(IN - 0.9), s*IN)), SLOT_TOP + SLOT_LEAD))
            c.box(f"stop_{n}{i}", (x - TAB_W/2 - 0.3, x + TAB_W/2 + 0.3), (s*(SKIRT - 4), s*IN), (2, SHROUD_SEAT))
        ys = sorted((s*RAIL_IN, s*IN)); r0, r1 = RAIL_X       # rail for the cage, stud for its hook, two ledges it stands on
        c.box(f"rail_{n}", RAIL_X, ys, (2, RAIL_TOP)); c.taper(f"rail_tip_{n}", (r0, r1, *ys, RAIL_TOP), (r0 + 3.4, r1 - 3.4, *ys, RAIL_TOP + 12))
        z = PIVOT[1] - STUD_D; c.rod(f"stud_{n}", (PIVOT[0], s*(IN - 6.5), z), (PIVOT[0], s*IN, z), STUD_R, kind="capsule")
        c.box(f"ledge_front_{n}", (186, 208), (s*203, s*IN), (2, CAGE_Z[0])); c.box(f"ledge_rear_{n}", (241, 252), (s*196, s*IN), (2, CAGE_Z[0]))
        c.box(f"heatsink_{n}", (296, 404), (s*62, s*142), (BOARD, 62), cls="hit")
        c.looks(f"fins_{n}", blocks([((296, 404), (s*62, s*142), (BOARD, 20))] + [((296, 404), (s*102 + d, s*102 + d + 1.2), (20, 62)) for d in range(-40, 40, 5)]), "steel")
        for k, (a, b) in enumerate(((18, 56), (150, 200))):
            c.box(f"memory_{n}{k}", (285, 400), (s*a, s*b), (BOARD, 41), cls="hit"); c.looks(f"dimms_{n}{k}", blocks([((285, 400), (s*(a + 3 + j*8.4), s*(a + 4.6 + j*8.4)), (BOARD, 41)) for j in range(int((b - a)/8.4))]), "dimm")
    c.box("rear", (677.3, DEPTH), (-IN, IN), (2, 46)); c.box("rear_slots", (677.3, DEPTH), (-IN, -72), (46, OUT_H - 1)); c.box("rear_mesh", (676.9, 679.2), (-IN + 14, -82), (50, OUT_H - 6), "mesh", "look")
    c.box("supplies", (470, 677), (30, IN), (2, 46), "lid"); c.box("sill", (655, 677.3), (-28, 30), (40, 46)); c.box("network", (590, 676), (-26, 26), (BOARD, 22), "dark"); c.box("raid", (430, 560), (-196, -110), (BOARD, 30), "dark")
    d = p["bar_slot"]; (a, b), t = PLATE_X, PLATE_SLOT_TOP    # slots for the rear plate of the bar
    for n, y in zip("ab", PLATE_SLOT_Y):
        c.box(f"plate_slot_{n}f", (a - 7 - d, a - d), (y - 4, y + 4), (40, t)); c.taper(f"plate_tip_{n}f", (a - 7 - d, a - d, y - 4, y + 4, t), (a - 7 - d, a - d - 5, y - 4, y + 4, t + 10))
        c.box(f"plate_slot_{n}r", (b + d, 677.3), (y - 4, y + 4), (40, t)); c.taper(f"plate_tip_{n}r", (b + d, 677.3, y - 4, y + 4, t), (b + d + 5, 677.3, y - 4, y + 4, t + 10))
    for e, n in ((-1, "a"), (1, "b")):                        # fork for the front of the bar, two guides for the riser
        y = sum(WEB_Y)/2 + e*(1 + p["bar_fork"]); ys = sorted((y, y + 6*e)); tip = sorted((y + 4.5*e, y + 6*e))
        c.box(f"fork_{n}", FORK_X, ys, (BOARD, FORK_TOP)); c.taper(f"fork_tip_{n}", (*FORK_X, *ys, FORK_TOP), (*FORK_X, *tip, FORK_TOP + 11))
        y = RISER_Y + e*(RISER_T/2 + p["riser_guide"]); ys = sorted((y, y + 6*e)); tip = sorted((y + 5*e, y + 6*e))
        for x, top, m in zip(GUIDE_X, GUIDE_TOP, ("front", "rear")): c.box(f"guide_{m}_{n}", x, ys, (BOARD, top), "dark"); c.taper(f"guide_{m}_tip_{n}", (*x, *ys, top), (*x, *tip, top + 10), "dark")
    for x, m in zip(GUIDE_X, ("front", "rear")): c.box(f"guide_{m}_seat", x, (RISER_Y - 1.2, RISER_Y + 1.2), (BOARD, RISER_Z[1]), "dark")
    ys = (RISER_Y - 6, RISER_Y + 6); c.box("guide_front_end", (408, RISER_X[0] - 1.2), ys, (BOARD, 43), "dark"); c.box("guide_rear_end", (RISER_X[1] + 1.2, 677.3), ys, (BOARD, 46), "dark")
    c.box("latch_post", (436, 464), (-86, LEDGE_Y - 3.5), (BOARD, LEDGE_Z)); c.box("latch_ledge", (436, 464), (-86, LEDGE_Y), (LEDGE_Z, 40))
    c.box("knob_post", (616, 624), (KNOB[1] - 10, KNOB[1] + 10), (46, KNOB_LEDGE[1])); c.box("knob_ledge", (616, KNOB_LEDGE[0]), (KNOB[1] - 10, KNOB[1] + 10), (KNOB_LEDGE[1], KNOB_LEDGE[1] + 4))
    # looks only, nothing below touches anything: drive fronts, label, power supplies, ports, chips
    for i in range(12): y = -208 + 34.8*i; c.box(f"drive{i}", (-FRONT - 1.5, -FRONT), (y, y + 32.6), (8, 80), "dark", "look"); c.box(f"drive_led{i}", (-FRONT - 2, -FRONT), (y + 3, y + 7), (70, 74), "gold", "look")
    c.box("lid_edge", (108, 112), (-IN, IN), (OUT_H, OUT_H + 0.4), "steel", "look"); c.box("lid_label", (22, 92), (-120, 60), (OUT_H, OUT_H + 0.6), "paper", "look")
    for i in range(5): c.box(f"lid_line{i}", (30 + 11*i, 34 + 11*i), (-110, 40 - 18*(i % 3)), (OUT_H + 0.6, OUT_H + 1.0), "steel", "look")
    for i, y in enumerate((52, 134)):
        c.box(f"supply{i}", (DEPTH, DEPTH + 1.5), (y, y + 72), (6, 42), "dark", "look"); c.box(f"supply_tab{i}", (DEPTH, DEPTH + 14), (y + 60, y + 66), (18, 30), "hot", "look")
        c.rod(f"supply_fan{i}", (DEPTH + 1, y + 22, 24), (DEPTH + 2.2, y + 22, 24), 15, "steel", "look"); c.rod(f"supply_hub{i}", (DEPTH + 1, y + 22, 24), (DEPTH + 2.6, y + 22, 24), 6, "dark", "look")
    for i, y in enumerate(((-196, -178), (-170, -152), (-140, -118), (-108, -86), (-60, -42), (-36, -18), (-12, 6), (12, 30))): c.box(f"port{i}", (DEPTH, DEPTH + 1), y, (10, 22), "dark", "look")
    for i, (x, y, a, b, h) in enumerate(((560, -90, 22, 22, 3), (610, -120, 16, 28, 4), (596, -160, 30, 18, 3), (640, -180, 14, 14, 3), (575, -185, 10, 30, 6), (440, -20, 12, 22, 8), (446, 10, 10, 10, 12), (268, -190, 10, 40, 9), (268, 150, 10, 40, 9))): c.box(f"chip{i}", (x, x + a), (y, y + b), (BOARD, BOARD + h), "dark", "look")


def socket(c, tag, x, y, along, blade, heights, pull, bite, p):
    """A connector on the system board: a housing with chamfered ends and two sprung contact bars that the blade pushes apart.
    along: the axis the contact row runs along; blade: its length and thickness; heights: top of the housing, contacts; bite: mm that each bar is pushed back.
    Each bar presses with pull/(2 mu), so that friction on the two together gives the pull."""
    (length, thick), (z_top, z_contact) = blade, heights; zc = z_top - 2.5; u, v = (x, y) if along == "x" else (y, x); e = length/2 + 0.8; h = thick/2 + 3.0; o = h + 3; out = ""
    swap = lambda a, b: (a, b) if along == "x" else (b, a); i = 1 if along == "x" else 0; r = 1.2; k = pull/(2*p["mu_plug"])/(bite/1000); heavy = k/(0.2/p["dt"])**2      # heavy enough for the time step: a bar answers within 5 steps
    for s, m in ((-1, "a"), (1, "b")):
        end, tip, side = sorted((u + s*e, u + s*(e + 4))), sorted((u + s*(e + 2.5), u + s*(e + 4))), (v - o, v + o)
        c.box(f"{tag}_end_{m}", *swap(end, side), (BOARD, zc), "dark"); c.taper(f"{tag}_end_tip_{m}", (*(q for w in swap(end, side) for q in w), zc), (*(q for w in swap(tip, side) for q in w), z_top), "dark"); c.box(f"{tag}_side_{m}", *swap((u - e, u + e), (v + s*h, v + s*o)), (BOARD, z_top), "dark")
        at = [x/1000, y/1000, z_contact/1000]; at[i] += s*(thick/2 - bite + r)/1000; half = (length/2 - 1)/1000; ends = [0.0]*6; ends[1 - i], ends[4 - i] = -half, half; axis = [0, 0, 0]; axis[i] = s; name = f"{tag}_contact_{m}"
        out += f'''
        <body name="{name}" pos="{g(*at)}"><inertial mass="0.002" pos="0 0 0" diaginertia="2e-8 2e-8 2e-8"/>
          <joint name="{name}" type="slide" axis="{g(*axis)}" range="0 0.0012" stiffness="{k:.6g}" damping="{math.sqrt(k*heavy):.4g}" armature="{heavy:.4g}"/>
          <geom name="{name}" type="capsule" size="{r/1000:g}" fromto="{g(*ends)}" material="gold" class="plug" friction="{p["mu_plug"]:.4g} 0.001 0.0001"/></body>'''
    return out


def shroud(b, p):
    e = SKIRT - 3; t = (SHROUD_TOP - 2, SHROUD_TOP); x0, x1 = SHROUD_X
    b.box("plate", (x0 + 14, x1), (-e, e), t, "shroud"); b.box("front", (x0 + 12, x0 + 14), (-190, 190), (t[0], SHROUD_LIP), "shroud"); b.box("lip", (x0, x0 + 12), (-190, 190), (SHROUD_LIP - 2, SHROUD_LIP), "shroud"); b.box("grip", (346, 354), (-40, 40), (SHROUD_TOP, 84), "shroud")
    for s, n in ((1, "r"), (-1, "l")):
        b.box(f"skirt_{n}", (256, 444), (s*e, s*SKIRT), (SHROUD_SEAT + 2, SHROUD_TOP), "shroud"); ys, tip = sorted((s*SKIRT, s*TAB_END)), sorted((s*SKIRT, s*(TAB_END - 3))); z = SHROUD_SEAT + TAB_NOSE
        for i, x in enumerate(TABS): xs = (x - TAB_W/2, x + TAB_W/2); b.box(f"tab_{n}{i}", xs, ys, (z, t[0]), "shroud"); b.taper(f"tab_tip_{n}{i}", (x - 2.2, x + 2.2, *tip, SHROUD_SEAT), (*xs, *ys, z), "shroud")
    for i, y in enumerate((-196, -150, -52, 52, 150, 196)): b.box(f"rib_{i}", (258, 470), (y - 0.8, y + 0.8), (SHROUD_TOP, SHROUD_TOP + 6), "shroud", "look")
    for i, x in enumerate((262, 334, 402, 468)): b.box(f"rung_{i}", (x - 0.8, x + 0.8), (-196, 196), (SHROUD_TOP, SHROUD_TOP + 4), "shroud", "look")
    for n, y in (("l", -101), ("r", 101)): b.box(f"duct_{n}", (268, 392), (y - 38, y + 38), (SHROUD_TOP, SHROUD_TOP + 8), "shroud", "look"); b.box(f"duct_low_{n}", (292, 408), (y - 42, y + 42), (62.5, SHROUD_TOP - 2), "shroud", "look")
    b.box("grip_mark", (345.6, 354.4), (-22, 22), (74, 84.2), "touch", "look"); b.site("grip_shroud", *GRIP["shroud"])


def bar(b, p, slick, released, A):
    x0, x1 = BAR_X; gap = p["latch_gap"]; w = WEB_Y
    b.box("web", (485, x1), w, (54, 80)); b.box("web_front", (464, 485), w, (FORK_TOP, 62)); b.box("holder", (x0, 464), (-79.5, w[1]), (40, 62), "black")
    b.box("tongue", FORK_X, w, (TONGUE_Z + 4, FORK_TOP)); b.taper("tongue_tip", (*FORK_X, w[0] + 0.7, w[1] - 0.7, TONGUE_Z), (*FORK_X, *w, TONGUE_Z + 4))
    for n, x in (("front", 510), ("rear", 618)): b.box(f"finger_{n}", (x, x + 14), (w[1], -37), (RISER_Z[2] + 1, RISER_Z[2] + 3))         # they lie over the riser's top edge
    b.box("corner", PLATE_X, (w[0], PLATE_Y[0]), (54, PLATE_Z[1])); b.box("plate", PLATE_X, PLATE_Y, PLATE_Z); b.box("plate_mesh", (PLATE_X[0] - 0.3, PLATE_X[1] + 0.3), (-14, 164), (52, 78), "mesh", "look")
    b.box("flange", (600, x1), (PLATE_Y[1] - 2, PLATE_Y[1]), PLATE_Z); kx, ky = KNOB; zl = KNOB_LEDGE[1]; b.box("knob_seat", (640, x1), (ky - 14, ky + 14), (zl + 4.5, zl + 6.5)); b.site("grip_bar", *GRIP["bar"]); b.site("web_bar", 450, w[1], 55)
    # front latch: slides towards the web when it is pinched, its hook reaches under the ledge, its ramp lets it click in
    q = Part("bar_latch", (450, -70, 46), A); y0 = LEDGE_Y + 0.5; yh = LEDGE_Y - BAR_HOOK; z = LEDGE_Z - gap; x = (441, 459); stiff = 0.5*p["bar_press_N"]/(BAR_HOOK + 0.5)*1000
    q.box("stem", x, (y0, y0 + 3), (34, 60), "touch", **slick); q.prism("hook", "yz", [(y0 + 3, z), (yh, z), (yh, 34.2), (yh + 4.6, 29.6), (y0 + 3, 29.6)], *x, "touch", **slick)
    q.box("arm", (445, 455), (-81, y0 + 3), (56, 60), "touch"); q.box("tab", x, (-84, -81), (48, 61), "touch"); q.site("press_bar", 450, -84, 55)
    inside = q.limb(b, 0.010, f'<joint name="bar_latch" type="slide" axis="0 1 0" range="0 {BAR_PRESS/1000:g}" stiffness="{stiff:.6g}" springref="{0.010 if released else -(BAR_HOOK + 0.5)/1000:g}" damping="3" armature="0.02"/>')
    # knob: a quarter turn swings its tongue out from under the ledge
    q = Part("bar_knob", (kx, ky, zl + 6.5), A); a = math.pi/2 if released else 0.0
    q.box("tongue", (kx - TONGUE_L, kx + 3), (ky - 3, ky + 3), (zl - 3 - gap, zl - gap)); q.rod("shaft", (kx, ky, zl - 3), (kx, ky, zl + 6.5), 3, cls="look"); q.rod("base", (kx, ky, zl + 6.5), (kx, ky, zl + 9.5), 10, "touch", "look")
    q.box("wing", (kx - 12, kx + 12), (ky - 2.5, ky + 2.5), (zl + 9.5, zl + 19.5), "touch"); q.site("turn_knob", kx - 11, ky, zl + 14.5)
    return inside + q.limb(b, 0.015, f'<joint name="bar_knob" type="hinge" axis="0 0 1" range="0 {math.pi/2:.6g}" ref="{a:.6g}" frictionloss="{p["knob_Nm"]:.4g}" damping="0.001" armature="1e-5"/>', f' euler="0 0 {a:.6g}"' if a else "")


def riser(b, p):
    y0, y1 = RISER_Y - RISER_T/2, RISER_Y + RISER_T/2; za, zb, zt = RISER_Z; (l, t), y, n = RISER_PLUG, RISER_Y + PLUG_Y, 9 + RISER_NOSE
    b.box("strip", RISER_X, (y0, y1), (zb, zt), "pcb"); b.box("wide", (436, 504), (y0, y1), (za, zb), "pcb"); b.box("ear", (418, 434), (y0, y1), (zt, 62), "steel")
    b.box("plug", (PLUG_X - 8.75, PLUG_X + 8.75), (y1, RISER_Y + 17), (za, 42), "dark"); b.box("slot", (525.5, 614.5), (RISER_Y - 12, y0), (33, 41), "dark")
    b.box("blade", (PLUG_X - l/2, PLUG_X + l/2), (y - t/2, y + t/2), (n, za), "gold", "blade"); b.taper("blade_tip", (PLUG_X - l/2 + 1.5, PLUG_X + l/2 - 1.5, y - t/2 + 0.9, y + t/2 - 0.9, 9), (PLUG_X - l/2, PLUG_X + l/2, y - t/2, y + t/2, n), "gold", "blade")
    for m, x in (("front", (RISER_X[0], 436.5)), ("rear", (651, RISER_X[1]))): b.box(f"bracket_{m}", x, (y0 - 0.05, y1 + 0.05), (zb, zt + 0.05), "steel", "look")
    b.rod("capacitor", (640, y1, 40), (640, y1 + 9, 40), 4, "steel", "look"); b.box("label", (446, 466), (y1, y1 + 0.1), (24, 34), "paper", "look"); b.site("grip_riser", *GRIP["riser"]); b.site("push_riser", PLUG_X, RISER_Y, zt)


def fan(b, p, slick, A):
    x0, x1, lo, hi, z0, z1 = 220 - FAN_D/2, 220 + FAN_D/2, FAN_Y - FAN_W/2, FAN_Y + FAN_W/2, *FAN_Z; (l, t), y, n = FAN_PLUG, FAN_Y + FAN_PLUG_Y, 9 + FAN_NOSE
    b.box("body", (x0, x1), (lo, hi), (z0 + 6, 64), cls="hit"); b.taper("foot", (x0 + 3, x1 - 3, lo + 3, hi - 3, z0), (x0, x1, lo, hi, z0 + 6), cls="hit"); b.box("cap", (x0, x1), (lo + 12.2, hi - 4.7), (64, z1), "black")
    for m, x in (("front", (x0, 206)), ("rear", (234, x1))): b.box(f"cap_{m}_r", x, (hi - 4.7, hi), (64, z1), "black"); b.box(f"cap_{m}_l", x, (lo, lo + 12.2), (64, z1), "black")
    b.box("blade", (220 - t/2, 220 + t/2), (y - l/2, y + l/2), (n, z0), "gold", "blade"); b.taper("blade_tip", (219.4, 220.6, y - l/2 + 1.5, y + l/2 - 1.5, 9), (220 - t/2, 220 + t/2, y - l/2, y + l/2, n), "gold", "blade")
    fan_looks(b, FAN_Y); b.box("arrow", (212, 228), (FAN_Y - 4, FAN_Y + 4), (z1, z1 + 0.1), "paper", "look"); b.site("grip_fan", *GRIP["fan"]); b.site("rest_fan", 220, lo + 12.2, 74)
    # finger latch: hinged low, so that its hook moves in when the tab is pinched; the pull on the hook presses it further in, not out
    q = Part("fan_latch", (220, hi - 1, FAN_HINGE), A); z = STRIKE[0] - p["latch_gap"]; free = 2.5/(z - FAN_HINGE); arm = 0.036; stiff = 0.5*p["fan_press_N"]*arm/free
    q.box("lever", (212, 228), (hi - 2.4, hi - 0.4), (FAN_HINGE - 2, 71), "hot"); q.box("tab", (211, 229), (hi - 2.5, hi), (71, z1), "hot"); q.prism("hook", "yz", [(hi - 2, z), (hi + FAN_HOOK, z), (hi + FAN_HOOK, z - 1.5), (hi, z - 5), (hi - 2, z - 5)], 213, 227, "hot", **slick); q.site("press_fan", 220, hi, FAN_HINGE + 36)
    return q.limb(b, 0.004, f'<joint name="fan_latch" type="hinge" axis="1 0 0" range="0 0.12" stiffness="{stiff:.5g}" springref="{-free:.5g}" damping="0.004" armature="2e-5"/>')


def cage(b, p, slick, fans, released, A):
    d, e, k = p["fan_depth"], p["fan_side"], p["cage_rail"]; z0, z1 = CAGE_Z; fi = (220 - FAN_D/2 - d, 220 + FAN_D/2 + d); lo, hi = FAN_Y - FAN_W/2, FAN_Y + FAN_W/2; yp = hi + e; mid = lo - e
    b.box("front", (CAGE_X[0], fi[0]), (-196, 196), (z0, z1), cls="hit"); b.box("rear", (fi[1], CAGE_X[1]), (-196, 196), (z0, z1), cls="hit"); b.box("middle", fi, (-mid, mid), (z0, z1))
    for n, x, foam in (("front", (CAGE_X[0], CAGE_X[0] + 1.2), (CAGE_X[0], CAGE_X[0] + 5.6)), ("rear", (CAGE_X[1] - 1.2, CAGE_X[1]), (CAGE_X[1] - 5.6, CAGE_X[1]))):
        for i, yc in enumerate(BAY): b.looks(f"{n}_wall{i}", ringed(*x, yc, PITCH, z0, z1, 27), "steel")
        b.box(f"{n}_mid", x, (-MID/2, MID/2), (z0, z1), "steel", "look")
        for s in (-1, 1): b.box(f"{n}_foam{s}", foam, (s*12, s*195), (z1 - 1.6, z1), "black", "look")
    # the bay of the fan that comes out: two shelves, a wall with a window for the latch, a gap on top for a finger
    b.box("shelf_front", (fi[0], 207), (mid, yp), (z0, FAN_Z[0])); b.box("shelf_rear", (233, fi[1]), (mid, yp), (z0, FAN_Z[0]))
    b.box("side_low", (205, 235), (yp, yp + 1), (z0, 60)); b.box("side_front", (fi[0], 205), (yp, yp + 1), (z0, z1)); b.box("side_rear", (235, fi[1]), (yp, yp + 1), (z0, z1)); b.box("strike", (207, 233), (yp, yp + 2), STRIKE, **slick)
    for i, y in enumerate((MID/2 + 2*PITCH, -MID/2 - PITCH, -MID/2 - 2*PITCH)): b.box(f"wall{i}", fi, (y - 0.5, y + 0.5), (z0, 66))       # between the other bays
    for i, yc in enumerate(BAY):                              # the fans that stay in the cage
        if i == FAN_BAY - 1 or i + 1 not in fans: continue
        a0, a1, an = yc - FAN_W/2 + (3 if i == FAN_BAY - 2 else 0), yc + FAN_W/2, yc - FAN_W/2 + 16; b.box(f"fan{i + 1}", fi, (a0, a1), (z0 + 9, 62), cls="hit"); b.box(f"fan{i + 1}_cap", fi, (an, a1), (62, FAN_Z[1]), "black")
        for n, x in (("f", (fi[0], 205)), ("r", (235, fi[1]))): b.box(f"fan{i + 1}_cap_{n}", x, (a0, an), (62, FAN_Z[1]), "black")
        b.box(f"fan{i + 1}_tab", (211, 229), (a1 - 2, a1 + 0.2), (71, FAN_Z[1] + 0.2), "hot", "look"); fan_looks(b, yc)
    levers = ""; pf, gb = IN - p["cage_side"], RAIL_IN - p["cage_side"]; g0, g1 = GROOVE_X; px, pz = PIVOT
    for s, n in ((1, "r"), (-1, "l")):                        # each end: a groove for the rail in the side wall, chamfered where it goes in first
        b.box(f"end_{n}", CAGE_X, (s*196, s*197.4), (z0, z1), "black"); b.box(f"groove_{n}", GROOVE_X, (s*(gb - 1.4), s*gb), (z0, GROOVE_TOP), "black")
        for m, x, tip in (("a", (g0, RAIL_X[0] - k), (g0, RAIL_X[0] - k - 3)), ("b", (RAIL_X[1] + k, g1), (RAIL_X[1] + k + 3, g1)), ("c", (244.5, 250), (244.5, 250))):
            y0 = 197.4 if m == "c" else gb; ys, yt = sorted((s*y0, s*pf)), sorted((s*y0, s*(pf - 2.5)))
            b.box(f"groove_{n}{m}", x, ys, (z0 + 6, z1 if m == "c" else GROOVE_TOP), "black"); b.taper(f"groove_tip_{n}{m}", (*tip, *yt, z0), (*x, *ys, z0 + 6), "black")
        # the lever's hook is an arc round its own axis, so that a pull on the cage cannot turn the lever; its open end widens and catches the stud
        q = Part(f"lever_{n}", (px, s*205, pz), A); cs = math.cos(math.radians(10)); Ri = (STUD_D + p["latch_gap"])*cs + STUD_R; Ro = Ri + 3.5; hy = sorted((s*207.6, s*211.6)); pt = lambda r, a: (px - r*math.sin(math.radians(a)), pz - r*math.cos(math.radians(a)))
        for j, a in enumerate((-50, -30, -10, 10)): q.prism(f"hook{j}", "xz", [pt(Ri + 2.4 if a == -50 else Ri/cs, a - 10), pt(Ro/cs, a - 10), pt(Ro/cs, a + 10), pt(Ri/cs, a + 10)], *hy, "touch", **slick)
        q.prism("arm", "xz", [pt(4, 0), pt(Ro/cs, 20), pt(Ro/cs, 36), pt(4, 90)], *hy, "touch"); q.rod("hub", (px, s*198.5, pz), (px, s*211.6, pz), 5, "touch", "look")
        q.box("handle", (px - LEVER_L, px + 5), (s*198.5, s*205), (pz + 4, pz + 11), "touch"); q.site(f"tip_lever_{n}", px - LEVER_L + 3, s*202.5, pz + 7); a = math.pi/2 if released else 0.0
        levers += q.limb(b, 0.020, f'<joint name="lever_{n}" type="hinge" axis="0 1 0" range="0 {math.pi/2:.6g}" ref="{a:.6g}" frictionloss="{p["lever_N"]*(LEVER_L - 3)/1000:.5g}" damping="0.002" armature="2e-5"/>', f' euler="0 {a:.6g} 0"' if a else "")
    b.site("grip_cage", *GRIP["cage"]); return levers


def mjcf(released=False, fans=(1, 2, 3, 4, 5, 6), lift=None, parts=PARTS, **over):
    """The whole server as one MJCF string.
    released: levers up, knob turned, front latch of the bar held open. fans: the bays that are filled; the fan in bay 3 is the one that comes out.
    lift: start heights in mm above the seat, for example dict(shroud=120). parts: which of the five are there. over: any value of P0."""
    if set(over) - set(P0): raise KeyError(f"unknown: {sorted(set(over) - set(P0))}; known: {sorted(P0)}")
    p = dict(P0, **over); lift = lift or {}; A = []; new = lambda n: Part(n, CENTRE[n], A); slick = dict(friction=f'{p["mu_latch"]:.4g} 0.001 0.0001', priority=1); bodies = ""; c = Part("chassis", (0, 0, 0), A)
    chassis(c, p); springs = socket(c, "riser", PLUG_X, RISER_Y + PLUG_Y, "x", RISER_PLUG, RISER_SOCKET, p["riser_pull_N"], RISER_BITE, p) + socket(c, "fan", 220, FAN_Y + FAN_PLUG_Y, "y", FAN_PLUG, FAN_SOCKET, p["fan_plug_N"], FAN_BITE, p)
    if "shroud" in parts: b = new("shroud"); shroud(b, p); bodies += b.body(lift.get("shroud", 0), p["shroud_kg"])
    if "bar" in parts: b = new("bar"); inside = bar(b, p, slick, released, A); bodies += b.body(lift.get("bar", 0), p["bar_kg"] - 0.025, inside)
    if "riser" in parts: b = new("riser"); riser(b, p); bodies += b.body(lift.get("riser", 0), p["riser_kg"])
    if "fan" in parts and FAN_BAY in fans: b = new("fan"); inside = fan(b, p, slick, A); bodies += b.body(lift.get("fan", 0), p["fan_kg"] - 0.004, inside)
    if "cage" in parts: b = new("cage"); inside = cage(b, p, slick, fans, released, A); bodies += b.body(lift.get("cage", 0), p["cage_kg"] - 0.040 + len([i for i in fans if i != FAN_BAY])*p["fan_kg"], inside)
    colour = dict(steel="0.70 0.73 0.76 1", lid="0.60 0.63 0.66 1", black="0.13 0.13 0.14 1", shroud="0.17 0.18 0.20 1", dark="0.22 0.23 0.25 1", pcb="0.06 0.36 0.22 1", dimm="0.10 0.24 0.17 1", touch="0.20 0.45 0.85 1", hot="0.95 0.45 0.10 1", gold="0.88 0.70 0.25 1", paper="0.93 0.93 0.90 1")
    materials = "".join(f'<material name="{k}" rgba="{v}" specular="0.3" shininess="0.4"/>' for k, v in colour.items()); apart = "".join(f'<exclude body1="chassis" body2="{t}_contact_{m}"/>' for t in ("riser", "fan") for m in "ab"); ref = f'{2*p["dt"]:.4g} 1'
    return f'''<mujoco model="server_strip">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p["dt"]:g}" integrator="implicitfast" cone="elliptic" impratio="30" iterations="{int(p["iterations"])}"/>
  <default>
    <geom solref="{ref}" solimp="0.99 0.9995 0.0001" friction="{p["mu"]:.4g} 0.001 0.0001" condim="4"/>
    <joint solreflimit="{ref}" solimplimit="0.99 0.9995 0.0001"/>
    <default class="part"><geom group="1"/></default>
    <default class="hit"><geom group="3"/></default>
    <default class="look"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="blade"><geom contype="3" conaffinity="3" group="1"/></default>
    <default class="plug"><geom contype="2" conaffinity="2" group="1" priority="2" solimp="0.9999 0.9999 0.001"/></default>
  </default>
  <asset>
    <texture name="mesh" type="2d" builtin="checker" rgb1="0.72 0.75 0.78" rgb2="0.16 0.17 0.19" width="64" height="64"/>
    <material name="mesh" texture="mesh" texrepeat="130 130" texuniform="true"/>
    {materials}
    {(chr(10) + "    ").join(A)}
  </asset>
  <worldbody>
    <frame name="server" pos="0 0 0">
      <body name="chassis">
        {(chr(10) + "        ").join(c.out)}{springs}
      </body>{bodies}
    </frame>
  </worldbody>
  <contact>{apart}</contact>
</mujoco>
'''


def moved(m, d):
    """How far each part is from its seat: {part: (mm, degrees)}. For rewards, and to catch a part that moves before its turn."""
    out = {}
    for n in PARTS:
        try: b = m.body(n).id
        except KeyError: continue
        out[n] = (1000*sum((a/1000 - x)**2 for a, x in zip(CENTRE[n], d.xpos[b]))**0.5, math.degrees(2*math.acos(min(1.0, abs(float(d.xquat[b][0]))))))
    return out


if __name__ == "__main__":
    over = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}
    open("server_strip.xml", "w").write(mjcf(**over)); open("server_strip_released.xml", "w").write(mjcf(released=True, fans=(FAN_BAY,), **over)); print("written: server_strip.xml and server_strip_released.xml (levers up, bar loose, one fan)")
