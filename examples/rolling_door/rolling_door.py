"""rolling_door.py: a rolling steel service door, built from the width and height of the opening in the wall, as OpenUSD (Isaac Sim, PhysX) and MJCF (MuJoCo).

How it moves. One sliding joint, `door`, carries the curtain; the bottom bar hangs on it. A real curtain leaves its guides and winds onto a barrel; here the solid curtain is a
stack of thin panels that telescope behind the lintel. Panel k follows the bar with the fixed ratio r_k = 1 - k*step/travel, so every panel reaches the top
together with the bar, the curtain has no gap at any height, and nothing ever sticks out of the hood. A fixed ratio is a plain mimic joint in PhysX and a
joint equality in MuJoCo: no script, no contact between slats. The slats that you see are separate bodies without collision. They run with the bar at full
speed and stop inside the hood. The counterbalance spring cancels the weight; what a hand feels is friction, damping and the inertia of the whole curtain.

Frame: metres in the files, millimetres here. X along the wall, middle of the opening = 0. Y = 0 is the face of the wall, the hood is on the -Y side.
Z = 0 is the floor. Sources: [B] = rolling service door brochure, 24 pages, theoverheaddoorco.com; [U] = UFGS 08 33 23, US federal guide specification;
[E] = our estimate, a parameter to change. See README.md."""
import math
import numpy as np

IN, G9 = 25.4, 9.81
# ---- slats: pitch, depth [B p.3, p.10]; dev = sheet length per pitch, measured on the drawings of p.3; prof = (depth 0..1 from the room side, height 0..1 of one pitch)
_CURVE = [(.10, -.075), (.0, -.02), (.02, .05), (.16, .10), (.05, .15), (.02, .185), (.30, .235), (.68, .315), (.90, .42), (.97, .56), (.90, .70), (.70, .79), (.40, .86), (.18, .90)]
_FLAT = [(.20, -.075), (.0, -.03), (.02, .05), (.22, .10), (.12, .15), (.20, .19), (.88, .215), (.97, .25), (.97, .55), (.97, .83), (.88, .865), (.30, .90)]
SLATS = {"curved48": dict(p=47.6, d=13.5, dev=1.82, prof=_CURVE, wmax=4674),        # the brochure prints 1 7/32" for the depth; its own drawing measures 17/32" = 13.5 mm
         "curved70": dict(p=69.9, d=22.2, dev=2.07, prof=_CURVE, wmax=9144),
         "flat67": dict(p=66.7, d=15.9, dev=2.04, prof=_FLAT, wmax=9144)}
# ---- clearances [B p.11], inches; A = size of the coil box by opening height (feet), one column per largest opening width
_A = {"curved48": ([15.334], [(6, 14), (11, 14), (18, 16), (21, 18), (30, 24)]),
      "curved70": ([20, 24, 30], [(6, 14, 14, 18), (8, 16, 16, 18), (9, 16, 18, 20), (11, 16, 18, 20), (13, 18, 18, 20), (16, 18, 20, 22), (18, 20, 22, 24), (21, 22, 22, 24), (23, 22, 24, 24), (25, 24, 24, 26), (28, 24, 24, 26), (30, 26, 26, 28)]),
      "flat67": ([20, 24, 30], [(6, 16, 16, 18), (8, 18, 18, 20), (9, 18, 18, 20), (11, 18, 18, 20), (13, 20, 20, 20), (16, 20, 20, 22), (18, 20, 22, 24), (21, 22, 24, 24), (23, 22, 24, 24), (25, 24, 24, 26), (28, 26, 26, 26), (30, 26, 26, 28)])}
_GD = {"curved48": [(8, 3, 4.5), (15.334, 3.5, 4.5)], "curved70": [(9, 3, 4.5), (15, 3.5, 5.5), (20, 4, 5), (30, 4.5, 6)]}; _GD["flat67"] = _GD["curved70"]     # width in feet: G = guide beyond the opening, D = guide off the wall
_GAUGE = {"curved48": [(4674, 22)], "curved70": [(5588, 22), (7722, 20), (9246, 18)], "flat67": [(5588, 22), (7722, 20), (9246, 18)]}                          # [B p.10]
SHEET = {22: 0.853, 20: 1.006, 18: 1.311}                             # galvanized sheet gauge, mm
STEEL, ALU = 7850e-9, 2700e-9                                         # kg/mm3
PIPES = [(114.3, 6.02), (141.3, 6.55), (168.3, 7.11), (219.1, 8.18), (273.1, 9.27)]      # barrel: standard pipe, the smallest that bends less than 2.5 mm per metre [U 2.2.3.2]
HEADROOM, SIDE_JAMB, HOOD_BACK, PLATE = 3*IN, 3*IN, 0.5*IN, 6.35      # A + 3" over the opening, G + 3" beside it between jambs, A + 1/2" off the wall [B p.11]; head plate 1/4" [U 2.2.3.1]
LIP = 64.0                                                            # underside of the hood over the clear opening, measured on the section drawing [B p.11]
ANG, ANG_T = 50.8, 4.8                                                # bottom bar: two angles 2" x 2" x 3/16" [U 2.2.1.4]; aluminium to 4674 mm, steel above [B p.10]
Z1 = 80.0                                                             # lower end of the visible slats, between the two angles of the bar
SEAL, SEAL_W, GAP = 30.0, 50.0, 3.0                                   # rubber edge: height, width; gap to the floor when shut [E]
PUSH_UP_MAX = 84*0.3048**2                                            # up to 84 sq ft by hand at the bar, above that a hand chain [B p.10]
P0 = dict(friction=0.045,                                             # running friction as a part of the hanging weight, plus guide_friction [E, plausible 0.03 to 0.08; chosen so that the largest push-up door stays under the 110 N of U 2.2.3.2]
          guide_friction=10.0, damping=45.0,                          # N; N s/m [E]
          endlock=0.11,                                               # kg per cast end piece, one at each end of every second slat [U 2.2.1.6 for the rule, mass E]
          edge_k=20000.0, edge_c=250.0, edge_stroke=25.0, edge_kg=0.6,  # rubber edge or sensing edge: N/m, N s/m, mm, kg/m [E]
          slack_N=220.0, slack_k=500.0, slack_c=100.0, slack=60.0,    # the bar hangs on the curtain; pushed up with more than slack_N it moves up to 60 mm by itself while the slats above come to rest [E]
          motor_speed=0.20, motor_push=60.0,                          # m/s [B p.23: 8 inches a second]; N that the motor adds to friction [E]
          chain_ratio=3, wheel_r=110.0,                               # hand chain: at least 3 to 1 [U 2.2.4.2]; pocket wheel radius, mm [E]
          steel_mu=0.40, rubber_mu=0.80)                              # contact friction [E]


def _pick(rows, x): return next((r for r in rows if x <= r[0] + 1e-6), None)


class Door:
    """Door(3048, 3048).mjcf() is a string; .usd("door.usda") writes a file. width, height: the opening in the wall, mm, as a scan gives it."""

    def __init__(s, width, height, mount="face", slat="auto", operate="auto", spring="ok", opened=0.0, **over):
        s.W, s.H, s.mount, s.spring, s.opened = float(width), float(height), mount, spring, float(opened); s.p = dict(P0, **over)
        if mount not in ("face", "jambs"): raise ValueError("mount: face (on the face of the wall) or jambs (between the jambs)")
        if not (900 <= s.W <= 9144 and 1200 <= s.H <= 8636): raise ValueError(f"opening {width:g} x {height:g} mm: the tables cover 900 to 9144 mm wide and 1200 to 8636 mm high")
        if slat == "auto": slat = "curved48" if s.W <= 3658 and s.H <= 3353 else "curved70"
        s.slat = slat; S = SLATS[slat]; s.pitch, s.depth = S["p"], S["d"]
        if s.W > S["wmax"]: raise ValueError(f"slat {slat} ends at {S['wmax']} mm, use curved70 or flat67")
        ft = lambda mm: mm/304.8; cols, rows = _A[slat]; c = next(i for i, w in enumerate(cols) if ft(s.W) <= w + 1e-6); s.A = _pick(rows, ft(s.H))[1 + c]*IN
        _, gi, di = _pick(_GD[slat], ft(s.W)); s.G, s.D = gi*IN, di*IN; s.gauge = _pick(_GAUGE[slat], s.W)[1]; s.sheet = SHEET[s.gauge]
        s.w, s.h, s.Y0 = (s.W, s.H, 0.0) if mount == "face" else (s.W - 2*(s.G + SIDE_JAMB), s.H - (s.A + HEADROOM), (s.A + HOOD_BACK)/2)       # clear opening; between jambs the unit sits half under the lintel
        if s.w < 600 or s.h < 900: raise ValueError("between jambs this opening leaves less than 600 x 900 mm clear")
        s.area = s.w*s.h/1e6; s.operate = operate if operate != "auto" else ("push" if s.area <= PUSH_UP_MAX else "chain")
        # ---- places
        s.slot = s.depth + 12.0                                       # guide slot [E: from the proportions of the section drawing]
        s.yc = s.Y0 - (s.D - ANG_T - s.slot/2); s.yf = s.Y0 - (s.A + HOOD_BACK); s.ya = s.Y0 - (s.A + HOOD_BACK)/2                              # curtain plane, front of the hood, barrel axis
        s.zt = s.h + s.A + HEADROOM; s.zb = s.h + LIP; s.za = (s.h + 34 + s.zt)/2                                                             # top and underside of the hood, barrel axis
        s.x0 = s.w/2; s.end = s.x0 + s.G - PLATE - 10                 # edge of the clear opening; half length of the curtain in its guides
        s.S = s.h                                                     # travel: the rubber edge ends 3 mm above the clear height
        s.bar0 = GAP + SEAL                                           # underside of the bar when shut
        # ---- weights
        s.kg_m2 = S["dev"]*s.sheet*STEEL*1e6; s.L = 2*s.end; s.mu = s.kg_m2*s.L/1e3 + s.p["endlock"]*1000/s.pitch                               # kg per metre of height
        lb = 2*(s.x0 - 8); s.bar_len = lb; s.bar_kg = 2*(2*ANG - ANG_T)*ANG_T*(ALU if s.W <= 4674 else STEEL)*lb + 1.0
        s.pipe = next((q for q in PIPES if s._sag(*q) <= 2.5*s.L/1000), PIPES[-1]); s.Rb = s.pipe[0]/2 + s.depth/2; s.wrap0 = 2*math.pi*s.Rb           # one turn stays on the barrel [E]
        s.Lt0 = s._tangent(s.R(s.wrap0))[1]; s.len = (s.zb - Z1) + s.Lt0 + s.wrap0; s.cur_kg = s.mu*s.len/1000
        pk = math.pi*(s.pipe[0] - s.pipe[1])*s.pipe[1]*STEEL*s.L; s.pipe_kg = pk; s.Rm = (s.R(s.wrap0) + s.R(s.wrap0 + s.S))/2
        s.inertia = s.cur_kg + s.bar_kg + pk*(s.pipe[0]/2/s.Rm)**2    # what a hand accelerates, kg
        s.fric = s.p["friction"]*s.hang(0) + s.p["guide_friction"]
        # ---- solid panels: they cover from the bar to inside the hood, and fit behind the hood when stacked
        top = s.zb + 10 - s.bar0; hmax = s.A + HEADROOM - s.bar0 - GAP - 8; s.N = math.ceil(top/(hmax - 15)); s.step = top/s.N; s.ph = s.step + 15; s.r = [1 - k*s.step/s.S for k in range(s.N)]
        # ---- slats to look at: groups that run with the bar and stop inside the hood
        s.z1 = Z1; ns = int((s.A + HEADROOM - 8 - s.z1 - GAP)//s.pitch); rows_ = math.ceil((s.zb + 20 - s.z1)/s.pitch); s.groups = []
        while rows_ > 0: n = min(ns, rows_); s.groups.append((s.z1 + sum(g[1] for g in s.groups)*s.pitch, n)); rows_ -= n
        s.park = [min(s.S, s.zt - 8 - (z + n*s.pitch)) for z, n in s.groups]
        s.turn = 2*math.pi/s.depth*(s.R(s.wrap0 + s.S) - s.R(s.wrap0))                                                                          # barrel turn over the whole travel, rad
        n = s.p["chain_ratio"]
        while s.operate == "chain" and (s.fric + s.p["damping"]*0.25 + 0.25*s.inertia)/n > 133: n += 1                                          # [U 2.2.4.2]: 25 or 30 lbf at the chain
        s.ratio = n; s.motor_force = s.fric + s.p["motor_push"]; s._build()

    def _sag(s, od, t):                                               # barrel under the wound curtain, mm
        I = math.pi/64*(od**4 - (od - 2*t)**4); kg = s.mu*(s.h + 500)/1000 + s.bar_kg + math.pi*(od - t)*t*STEEL*s.L; return 5*kg*G9*s.L**3/(384*200e3*I)

    def hang(s, x): return G9*(s.bar_kg + s.mu*max(s.zb - Z1 - x + s.Lt0, 0)/1000)          # weight below the barrel at travel x, N

    # ---- the true path of the curtain: straight in the guides, a short slant, then a spiral whose radius grows with the wound length
    def R(s, l): return math.sqrt(s.Rb**2 + s.depth*l/math.pi)

    def _tangent(s, R):
        vy, vz = s.yc - s.ya, s.zb - s.za; d = math.hypot(vy, vz); return math.atan2(vz, vy) + math.acos(min(R/d, 1)), math.sqrt(max(d*d - R*R, 0))

    def path(s, x, u):
        """Where the curtain is, at travel x (mm), u mm above the bar along the curtain: y, z, tilt. This is the real shape; the files hide the wound part in the hood."""
        l = s.wrap0 + x
        for _ in range(6): phi, Lt = s._tangent(s.R(l)); l = s.len - (s.zb - x - Z1) - Lt
        e = x + Z1 + np.asarray(u, float) - s.zb; y = np.where(e <= 0, s.yc, 0.0); z = np.where(e <= 0, s.zb + e, 0.0); a = np.zeros_like(y)
        on = (e > 0) & (e <= Lt); ty, tz = -math.sin(phi), math.cos(phi); y = np.where(on, s.yc + ty*e, y); z = np.where(on, s.zb + tz*e, z); a = np.where(on, phi, a)
        q = np.clip(e - Lt, 0, max(l, 1)); Rq = np.sqrt(s.Rb**2 + s.depth*(l - q)/math.pi); f = phi + 2*math.pi/s.depth*(s.R(l) - Rq); c = e > Lt
        return np.where(c, s.ya + Rq*np.cos(f), y), np.where(c, s.za + Rq*np.sin(f), z), np.where(c, f, a)

    def balance(s, n=200):
        """The torsion spring that fits best, and what it leaves over: (turns when shut, N m per turn, largest error in N). A straight spring on a growing coil never fits exactly."""
        x = np.linspace(0, s.S, n); R = np.array([s.R(s.wrap0 + v) for v in x])/1000; W = np.array([s.hang(v) for v in x]); th = 2*math.pi/(s.depth/1000)*(R - R[0]); M = np.c_[1/R, -th/R]
        w = np.ones(n)
        for _ in range(200): c = np.linalg.lstsq(M*w[:, None], W*w, rcond=None)[0]; e = np.abs(M@c - W); w *= np.sqrt(0.2 + e/max(e.max(), 1e-9)); w /= w.max()
        return c[0]/c[1]/(2*math.pi), c[1]*2*math.pi, float(e.max())

    # ---- shapes
    def _build(s):
        """Fills s.bodies: every body with its joint, solid shapes (boxes) and shapes to look at. One list, two writers."""
        B = s.bodies = {}; x0, G, D, Y, ST = s.x0, s.G, s.D, s.Y0, ANG_T
        body = lambda n, pos, joint=None, kg=1.0, com=(0, 0, 0), size=(100, 100, 100): B.setdefault(n, dict(pos=pos, joint=joint, kg=kg, com=com, size=size, col=[], vis=[]))
        f = body("frame", (0, 0, 0)); col = lambda b, n, x, y, z, m="steel", rx=0.0: b["col"].append(dict(n=n, c=[sum(v)/2 for v in (x, y, z)], h=[(v[1] - v[0])/2 for v in (x, y, z)], m=m, rx=rx))
        vis = lambda b, n, kind, m, **k: b["vis"].append(dict(n=n, kind=kind, m=m, **k))
        for sg, t in ((-1, "l"), (1, "r")):                           # guides: three angles form a slot [B p.11, E guide]
            X = lambda a, b: tuple(sorted((sg*a, sg*b))); y1, y2 = Y - D, Y - D + ST + s.slot; fl = lambda P: [(sg*a, b) for a, b in P][::sg]
            col(f, f"guide_{t}_front", X(x0 + PLATE, x0 + G), (y1, y1 + ST), (0, s.zb + 20)); col(f, f"guide_{t}_back", X(x0 + PLATE, x0 + G), (y2, y2 + ST), (0, s.zb + 20)); col(f, f"guide_{t}_side", X(x0 + G - ST, x0 + G), (y1, Y), (0, s.zb + 20))
            vis(f, f"guide_{t}_a", "mesh", "guide", mesh=ribbon(fl([(x0 + PLATE, y1 + ST/2), (x0 + G - ST/2, y1 + ST/2), (x0 + G - ST/2, y2 + ST + 22)]), ST, 0, s.zb + 20, "xyz"))
            vis(f, f"guide_{t}_b", "mesh", "guide", mesh=ribbon(fl([(x0 + PLATE + 4, y2 + ST/2), (x0 + G - 1.5*ST, y2 + ST/2), (x0 + G - 1.5*ST, Y - 14)]), ST, 0, s.zb + 20, "xyz"))
            vis(f, f"guide_{t}_c", "mesh", "guide", mesh=ribbon(fl([(x0 + G - 62, Y - ST/2), (x0 + G - ST/2, Y - ST/2), (x0 + G - ST/2, y2 + ST)]), ST, 0, s.zt, "xyz"))
            if s.mount == "jambs": P = [(x0 + G - ST, Y - ST/2), (s.W/2 - ST/2, Y - ST/2), (s.W/2 - ST/2, Y - 60)]; vis(f, f"jamb_{t}", "mesh", "guide", mesh=ribbon(fl(P), ST, 0, s.zt, "xyz")); col(f, f"jamb_{t}", X(x0 + G - ST, s.W/2), (Y - ST, Y), (0, s.zt))
            xp = X(x0 + G, x0 + G + PLATE); col(f, f"plate_{t}", xp, (s.yf, Y), (s.h + 34, s.zt)); vis(f, f"plate_{t}", "box", "guide", c=f["col"][-1]["c"], h=f["col"][-1]["h"])
            for i in range(int((s.zb - 250)//762) + 1): vis(f, f"bolt_{t}_{i}", "cyl", "zinc", axis=0, c=(sg*(x0 + G + 3), Y - 24, 250 + 762*i), r=8, l=5)             # bolts not over 762 mm apart [U 2.2.2.1]
        xh, rho = x0 + G, (s.zt - s.zb)/2; lip = s.yc - s.depth/2 - 24
        if s.mount == "face": arc = [(s.yf + rho + rho*math.cos(a), s.zb + rho + rho*math.sin(a)) for a in np.linspace(math.pi/2, 1.5*math.pi, 17)]; hood = [(Y - 1, s.zt + 38), (Y - 1, s.zt)] + arc + [(lip, s.zb), (lip + 5, s.zb - 7)]
        else: hood = [(Y - 1, s.zb), (Y - 1, s.zt - 1), (s.yf, s.zt - 1), (s.yf, s.zb), (lip, s.zb), (lip + 5, s.zb - 7)]
        vis(f, "hood", "mesh", "hood", mesh=ribbon(hood, 1.5, -xh, xh, "yzx"))
        P = hood[1:2] + (hood[2:-2][::2] if s.mount == "face" else hood[2:-2]) + hood[-2:-1]
        for i in range(len(P) - 1):                                   # the hood is solid too: one thin box for each side of its outline
            (ya, za), (yb, zb) = P[i], P[i + 1]; L = math.hypot(yb - ya, zb - za); f["col"].append(dict(n=f"hood_{i}", c=[0, (ya + yb)/2, (za + zb)/2], h=[xh, L/2, 2.0], m="steel", rx=math.atan2(zb - za, yb - ya)))
        if s.mount == "jambs": col(f, "hood_back", (-xh, xh), (Y - 3, Y), (s.zb, s.zt))
        f["kg"] = 2*3*(63 + 63)*ST*STEEL*s.zb + 2*PLATE*(s.A + 13)*(s.zt - s.h)*STEEL + 0.6*2*xh*(math.pi*rho + s.A)*STEEL + 12; f["size"] = (2*xh, s.A, s.zt); f["com"] = (0, s.Y0 - s.A/2, 0.75*s.zt)
        # moving parts. Origins lie in the curtain plane, at the lower edge of each part when the door is shut
        yc, ph = s.yc, s.ph; share = s.cur_kg/s.N
        f_ = body("leaf", (0, yc, s.bar0), dict(n="door", kind="slide", lo=0, hi=s.S, ratio=1.0), share, (0, 0, ph/2), (2*s.end, s.depth, ph)); lb = s.bar_len/2; col(f_, "curtain_0", (-s.end, s.end), (-s.depth/2, s.depth/2), (ANG, ph))
        b = body("bar", (0, yc, s.bar0), dict(n="slack", kind="slide", lo=0, hi=s.p["slack"], parent="leaf", k=s.p["slack_k"], c=s.p["slack_c"], rest=-1000*s.p["slack_N"]/s.p["slack_k"]), s.bar_kg, (0, 0, 15), (s.bar_len, 2*ANG, ANG))
        col(b, "bar_foot", (-lb, lb), (-ANG, ANG), (0, ST)); col(b, "bar_web", (-lb, lb), (-ST - 1, ST + 1), (ST, ANG))
        for sg in (-1, 1): vis(b, f"angle_{'fb'[sg > 0]}", "mesh", "bar", mesh=ribbon([(sg*ANG, ST/2), (sg*(s.depth/2 + ST), ST/2), (sg*(s.depth/2 + ST), ANG)][::-sg], ST, -lb, lb, "yzx"))
        if s.operate == "push":                                       # two lifting handles on the bar [U 2.2.4.1: lifting handles]
            for i, xg in enumerate((-min(0.25*s.w, 450), min(0.25*s.w, 450))):
                yg, zg = -ANG - 42, 17; b["col"].append(dict(n=f"grip_{i}", c=[xg, yg, zg], h=[75, 6, 6], m="steel", rx=0.0)); vis(b, f"grip_{i}", "cyl", "grip", axis=0, c=(xg, yg, zg), r=6, l=75)
                for sg in (-1, 1): vis(b, f"post_{i}_{'lr'[sg > 0]}", "box", "grip", c=(xg + sg*71, (yg - 8)/2 - 8, zg - 9), h=(4, (abs(yg) - 24)/2 + 4, 5))
        e = body("edge", (0, yc, GAP), dict(n="edge", kind="slide", lo=0, hi=s.p["edge_stroke"], parent="bar", k=s.p["edge_k"], c=s.p["edge_c"], rest=0.0), s.p["edge_kg"]*s.bar_len/1000, (0, 0, SEAL/2), (s.bar_len, SEAL_W, SEAL))
        col(e, "edge", (-lb, lb), (-SEAL_W/2, SEAL_W/2), (0, SEAL + 4), "rubber"); vis(e, "edge", "mesh", "rubber", mesh=ribbon([(-14, SEAL - 1), (-SEAL_W/2 + 3, 16), (-14, 2), (14, 2), (SEAL_W/2 - 3, 16), (14, SEAL - 1)], 4, -lb, lb, "yzx"))
        for k in range(1, s.N):
            q = body(f"panel_{k}", (0, yc, s.bar0 + k*s.step), dict(n=f"panel_{k}", kind="slide", lo=0, hi=s.r[k]*s.S, ratio=s.r[k]), share, (0, 0, ph/2), (2*s.end, s.depth, ph)); col(q, f"curtain_{k}", (-s.end, s.end), (-s.depth/2, s.depth/2), (0, ph))
        s.meshes = {n: slat_mesh(s, n) for n in sorted({n for _, n in s.groups})}
        for i, (z, n) in enumerate(s.groups):
            q = f_ if i == 0 else body(f"slats_{i}", (0, yc, z), dict(n=f"slats_{i}", kind="look", lo=0, hi=max(s.park[i], 1)), 0.05, (0, 0, n*s.pitch/2), (2*s.end, s.depth, n*s.pitch)); vis(q, f"slats_{i}", "slats", "slat", rows=n, dz=(z - s.bar0) if i == 0 else 0.0)
        r = body("barrel", (0, s.ya, s.za), dict(n="barrel", kind="hinge", lo=-0.2, hi=s.turn + 0.2, ratio=s.turn/s.S), 2.0, (0, 0, 0), (200, 150, 150)); vis(r, "pipe", "cyl", "guide", axis=0, c=(0, 0, 0), r=s.pipe[0]/2, l=xh - 4)
        l = np.arange(0, s.wrap0, s.pitch/2); Rl = np.sqrt(s.Rb**2 + s.depth*l/math.pi); a = s._tangent(s.R(s.wrap0))[0] + 2*math.pi/s.depth*(s.R(s.wrap0) - Rl)
        vis(r, "coil", "mesh", "slat", mesh=ribbon([((R + (3 if i % 2 else -4))*math.cos(t), (R + (3 if i % 2 else -4))*math.sin(t)) for i, (R, t) in enumerate(zip(Rl, a))], 2, -s.end, s.end, "yzx"))
        vis(f, "tension_wheel", "cyl", "zinc", axis=0, c=(-xh - PLATE - 14, s.ya, s.za), r=85, l=8)
        if s.operate == "chain":                                      # hand chain at the drive end, down to 914 mm above the floor [U 2.2.4.2]
            wr = s.p["wheel_r"]; xw = xh + PLATE + 30; c = body("chain_wheel", (xw, s.ya, s.za), dict(n="chain_wheel", kind="hinge", lo=-0.5, hi=s.S*s.ratio/wr + 0.5, ratio=s.ratio/wr), 2.0, (0, 0, 0), (150, 150, 150)); vis(c, "wheel", "cyl", "zinc", axis=0, c=(0, 0, 0), r=wr - 6, l=12)
            for i in range(6): t = i*math.pi/3; vis(c, f"pocket_{i}", "cyl", "guide", axis=0, c=(0, (wr - 34)*math.cos(t), (wr - 34)*math.sin(t)), r=13, l=13)
            zl = min(914.0, s.h*0.45)
            for i, sg in enumerate((-1, 1)): vis(f, f"chain_{i}", "mesh", "zinc", mesh=chain(xw, s.ya + sg*wr, zl + wr, s.za))
            vis(f, "chain_loop", "mesh", "zinc", mesh=ribbon([(s.ya + wr*math.cos(t), zl + wr + wr*math.sin(t)) for t in np.linspace(-math.pi, 0, 13)], 7, xw - 4, xw + 4, "yzx"))
        s.arm = max(s.inertia - s.bar_kg - e["kg"] - share*sum(v*v for v in s.r), 0.1)      # what the panels, slower than the real curtain, do not bring themselves
        s.weight = f["kg"] + s.pipe_kg + s.cur_kg + s.bar_kg

    def at(s, x):
        """Joint positions (mm, rad) at travel x."""
        q = {}
        for b in s.bodies.values():
            j = b["joint"]
            if j: q[j["n"]] = 0.0 if j.get("parent") else min(x, j["hi"]) if j["kind"] == "look" else x*j["ratio"]
        return q

    def facts(s):
        t, k, e = s.balance(); one = s.operate == "chain"
        return dict(opening_mm=[s.W, s.H], clear_opening_mm=[round(s.w), round(s.h)], mount=s.mount, slat=s.slat, operate=s.operate, steel_gauge=s.gauge, headroom_mm=round(s.A + HEADROOM), side_room_mm=round(s.G + (4*IN if s.mount == "face" else SIDE_JAMB)), off_wall_mm=round(-s.yf),
                    curtain_kg_per_m2=round(s.kg_m2, 1), curtain_kg=round(s.cur_kg, 1), bar_kg=round(s.bar_kg, 1), hangs_on_wall_kg=round(s.weight), weight_on_spring_N=round(s.hang(0)), friction_N=round(s.fric), moving_inertia_kg=round(s.inertia, 1),
                    barrel_mm=s.pipe[0], barrel_turns=round(s.turn/2/math.pi, 2), largest_coil_radius_mm=round(s.R(s.wrap0 + s.S) + s.depth/2), spring=dict(turns_when_shut=round(t, 1), Nm_per_turn=round(k, 1), error_N=round(e, 1)), chain_ratio=s.ratio if one else None, panels=s.N, slat_groups=len(s.groups))

    def mjcf(s, name="rolling_door"):
        g = lambda *v: " ".join(f"{x:.6g}" for x in v); m = lambda v: g(*(x/1000 for x in v)); A, out, eq, ten, act = [], [], [], [], []; q0 = s.at(s.opened*s.S); X90 = f"0 {math.pi/2:.6g} 0"
        def mesh(n, V, F): A.append(f'<mesh name="{n}" inertia="shell" vertex="{"  ".join(m(v) for v in V)}" face="{"  ".join(f"{a[0]} {a[1]} {a[2]}  {a[0]} {a[2]} {a[3]}" for a in F)}"/>')
        for n, (V, F) in s.meshes.items(): mesh(f"slats{n}", V, F)
        def shapes(b):
            L = []
            for c in b["col"]: L.append(f'<geom name="{c["n"]}" class="{c["m"]}" type="box" size="{m(c["h"])}" pos="{m(c["c"])}"' + (f' euler="{c["rx"]:.6g} 0 0"' if c["rx"] else "") + "/>")
            for v in b["vis"]:
                if v["kind"] == "mesh": mesh("m_" + v["n"], *v["mesh"]); L.append(f'<geom class="look" type="mesh" mesh="m_{v["n"]}" material="{v["m"]}"/>')
                elif v["kind"] == "slats": L.append(f'<geom class="look" type="mesh" mesh="slats{v["rows"]}" pos="0 0 {v["dz"]/1000:.6g}" material="slat"/>')
                elif v["kind"] == "box": L.append(f'<geom class="look" type="box" size="{m(v["h"])}" pos="{m(v["c"])}" material="{v["m"]}"/>')
                else: L.append(f'<geom class="look" type="cylinder" size="{m((v["r"], v["l"]))}" pos="{m(v["c"])}" euler="{X90}" material="{v["m"]}"/>')
            return L
        def write(n, ind="    "):
            b = s.bodies[n]; j = b["joint"]; pos = b["pos"] if not (j and j.get("parent")) else [a - c for a, c in zip(b["pos"], s.bodies[j["parent"]]["pos"])]; I = [b["kg"]*(b["size"][(i + 1) % 3]**2 + b["size"][(i + 2) % 3]**2)/12e6 for i in range(3)]
            gc = "" if s.spring != "ok" and j and j["kind"] == "slide" else ' gravcomp="3"' if j and j["kind"] == "look" else ' gravcomp="1"' if j else ""; out.append(f'{ind}<body name="{n}" pos="{m(pos)}"{gc}>')
            out.append(f'{ind}  <inertial mass="{b["kg"]:.6g}" pos="{m(b["com"])}" diaginertia="{g(*(max(x, 1e-4) for x in I))}"/>')
            if j:
                r = f'range="{g(j["lo"]/1000, j["hi"]/1000)}"' if j["kind"] != "hinge" else f'range="{g(j["lo"], j["hi"])}"'; k = j["n"]
                if k == "door": out.append(f'{ind}  <joint name="door" type="slide" axis="0 0 1" {r} frictionloss="{s.fric:.5g}" damping="{s.p["damping"]:.5g}" armature="{s.arm:.5g}"/>')
                elif j.get("parent"): out.append(f'{ind}  <joint name="{k}" type="slide" axis="0 0 1" {r} stiffness="{j["k"]:.6g}" springref="{j["rest"]/1000:.6g}" damping="{j["c"]:.6g}"/>')
                elif j["kind"] == "slide": out.append(f'{ind}  <joint name="{k}" type="slide" axis="0 0 1" {r}/>'); eq.append(f'<joint name="{k}" joint1="{k}" joint2="door" polycoef="0 {j["ratio"]:.8g} 0 0 0"/>')
                elif j["kind"] == "look": out.append(f'{ind}  <joint name="{k}" type="slide" axis="0 0 1" {r}/>'); ten.append(f'<fixed name="{k}" range="-100 0"><joint joint="{k}" coef="1"/><joint joint="door" coef="-1"/></fixed>')
                else: out.append(f'{ind}  <joint name="{k}" type="hinge" axis="1 0 0" {r}/>'); eq.append(f'<joint name="{k}" joint1="{k}" joint2="door" polycoef="0 {j["ratio"]*1000:.8g} 0 0 0"/>')
            out.extend(ind + "  " + x for x in shapes(b))
            if n == "bar": out.append(f'{ind}  <site name="bar" pos="0 0 0" size="0.005" rgba="0 0 0 0"/>' + "".join(f'<site name="grip_{i}" pos="{m(c["c"])}" size="0.005" rgba="0 0 0 0"/>' for i, c in enumerate(c for c in b["col"] if c["n"].startswith("grip"))))
            for c in s.bodies:
                if (s.bodies[c]["joint"] or {}).get("parent") == n: write(c, ind + "  ")
            out.append(f"{ind}</body>")
        for n, b in s.bodies.items():
            if not (b["joint"] or {}).get("parent"): write(n)
        if s.operate == "motor": act.append(f'<velocity name="motor" joint="door" kv="{100*s.inertia:.5g}" ctrlrange="{-s.p["motor_speed"]} {s.p["motor_speed"]}" forcerange="{-s.motor_force:.5g} {s.motor_force:.5g}"/>')
        look = "".join(f'<material name="{n}" rgba="{g(*c, 1)}" specular="{sp}" shininess="0.4"/>' for n, (c, sp, _, _) in LOOKS.items()); mu = s.p; nl = "\n    "
        order = [s.bodies[n]["joint"]["n"] for n in _tree(s.bodies)]; key = " ".join(f"{(q0[n]/1000 if n not in ('barrel', 'chain_wheel') else q0[n]):.6g}" for n in order)
        return f'''<mujoco model="{name}">
  <!-- {s.W:g} x {s.H:g} mm opening, mount {s.mount}, slat {s.slat}, {s.operate}. Move the joint "door": 0 = shut, {s.S/1000:g} m = open. Everything else follows. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint solreflimit="0.005 1" solimplimit="0.95 0.99 0.001" solreffriction="0.005 1"/><equality solref="0.005 1"/><tendon solreflimit="0.005 1"/>
    <default class="steel"><geom contype="2" conaffinity="1" group="3" friction="{mu["steel_mu"]} 0.005 0.0001" solref="0.005 1" rgba="0.3 0.6 0.9 0.35"/></default>
    <default class="rubber"><geom contype="2" conaffinity="1" group="3" friction="{mu["rubber_mu"]} 0.005 0.0001" solref="0.005 1" rgba="0.2 0.2 0.2 0.35"/></default>
    <default class="look"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>
  <asset>{look}{nl}{nl.join(A)}
  </asset>
  <worldbody>
{chr(10).join(out)}
  </worldbody>
  <tendon>{nl}{nl.join(ten)}
  </tendon>
  <equality>{nl}{nl.join(eq)}
  </equality>
  <actuator>{"".join(act)}</actuator>
  <keyframe><key name="start" qpos="{key}"/></keyframe>
</mujoco>
'''

    def usd(s, path, name="RollingDoor"):
        """Writes the door as one USD asset (.usda or .usdc). Only the standard pxr library is needed; the PhysX extras are written as plain attributes."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdSemantics, Sdf, Gf, Kind, Vt, Tf
        st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdPhysics.SetStageKilogramsPerUnit(st, 1.0); T, tk = Sdf.ValueTypeNames, UsdPhysics.Tokens
        R = "/" + name; root = UsdGeom.Xform.Define(st, R); P = root.GetPrim(); st.SetDefaultPrim(P); Usd.ModelAPI(P).SetKind(Kind.Tokens.component); Usd.ModelAPI(P).SetAssetName(name); Usd.ModelAPI(P).SetAssetVersion("1.0"); st.GetRootLayer().documentation = __doc__.split("\n\n")[0]
        def put(p, n, t, v): p.CreateAttribute(n, t, custom=False).Set(v)
        def label(p, *w): UsdSemantics.LabelsAPI.Apply(p, "class").CreateLabelsAttr(Vt.TokenArray(list(w)))
        label(P, "door", "rolling_door"); P.SetCustomDataByKey("door", {k: (v if not isinstance(v, (list, dict)) else str(v)) for k, v in s.facts().items() if v is not None})
        UsdPhysics.ArticulationRootAPI.Apply(P); P.AddAppliedSchema("PhysxArticulationAPI"); P.AddAppliedSchema("NewtonArticulationRootAPI")
        put(P, "physxArticulation:enabledSelfCollisions", T.Bool, False); put(P, "newton:selfCollisionEnabled", T.Bool, False); put(P, "physxArticulation:solverPositionIterationCount", T.Int, 16); put(P, "physxArticulation:solverVelocityIterationCount", T.Int, 1)
        UsdGeom.Scope.Define(st, R + "/Looks"); looks, mats = {}, {}
        for n, (c, _, metal, rough) in LOOKS.items():
            m = UsdShade.Material.Define(st, f"{R}/Looks/{n}"); sh = UsdShade.Shader.Define(st, f"{R}/Looks/{n}/Surface"); sh.CreateIdAttr("UsdPreviewSurface"); sh.CreateInput("diffuseColor", T.Color3f).Set(Gf.Vec3f(*c)); sh.CreateInput("metallic", T.Float).Set(metal); sh.CreateInput("roughness", T.Float).Set(rough)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); looks[n] = m
        for n, mu, rho in (("steel", s.p["steel_mu"], 7850), ("rubber", s.p["rubber_mu"], 1200)):
            m = UsdShade.Material.Define(st, f"{R}/Looks/physics_{n}"); a = UsdPhysics.MaterialAPI.Apply(m.GetPrim()); a.CreateStaticFrictionAttr(mu); a.CreateDynamicFrictionAttr(0.85*mu); a.CreateRestitutionAttr(0.0); a.CreateDensityAttr(float(rho)); mats[n] = m
        v3 = lambda v: Gf.Vec3f(*(float(x)/1000 for x in v)); q0 = s.at(s.opened*s.S)
        def mesh(path, V, F, mat):
            g = UsdGeom.Mesh.Define(st, path); g.CreatePointsAttr(Vt.Vec3fArray([v3(v) for v in V])); g.CreateFaceVertexCountsAttr([len(f) for f in F]); g.CreateFaceVertexIndicesAttr([i for f in F for i in f]); g.CreateSubdivisionSchemeAttr("none")
            g.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(g.GetPointsAttr().Get())); g.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, x)) for x in crease_normals(V, F)])); g.SetNormalsInterpolation("faceVarying")
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(looks[mat]); return g
        def box(path, c, h, rx=0.0):
            g = UsdGeom.Cube.Define(st, path); g.CreateSizeAttr(1.0); g.CreateExtentAttr([(-.5, -.5, -.5), (.5, .5, .5)]); x = UsdGeom.XformCommonAPI(g); x.SetTranslate(Gf.Vec3d(*(float(v)/1000 for v in c))); x.SetRotate(Gf.Vec3f(math.degrees(rx), 0, 0)); x.SetScale(Gf.Vec3f(*(2*float(v)/1000 for v in h))); return g
        for n, b in s.bodies.items():
            j = b["joint"]; link = UsdGeom.Xform.Define(st, f"{R}/{n}"); p = link.GetPrim(); o = [float(v)/1000 for v in b["pos"]]
            if j and j["kind"] != "hinge": o[2] += (q0["door"] if j.get("parent") else q0[j["n"]])/1000
            link.AddTranslateOp().Set(Gf.Vec3d(*o)); a0 = q0[j["n"]] if j and j["kind"] == "hinge" else 0.0; link.AddOrientOp().Set(Gf.Quatf(math.cos(a0/2), math.sin(a0/2), 0, 0))
            UsdPhysics.RigidBodyAPI.Apply(p); p.AddAppliedSchema("PhysxRigidBodyAPI"); put(p, "physxRigidBody:disableGravity", T.Bool, bool(j) and not (s.spring != "ok" and j["kind"] == "slide"))
            M = UsdPhysics.MassAPI.Apply(p); M.CreateMassAttr(float(b["kg"])); M.CreateCenterOfMassAttr(v3(b["com"])); M.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(max(b["kg"]*(b["size"][(i + 1) % 3]**2 + b["size"][(i + 2) % 3]**2)/12e6, 1e-4)) for i in range(3)))); M.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
            word = {"frame": "door_frame", "leaf": "door_leaf", "bar": "door_bottom_bar", "edge": "door_safety_edge", "barrel": "door_barrel", "chain_wheel": "door_chain"}.get(n, "door_leaf"); label(p, word)
            if b["col"]:
                sc = UsdGeom.Scope.Define(st, f"{R}/{n}/Collision"); sc.CreatePurposeAttr("guide")
                for c in b["col"]: g = box(f"{R}/{n}/Collision/{c['n']}", c["c"], c["h"], c["rx"]); UsdPhysics.CollisionAPI.Apply(g.GetPrim()); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[c["m"]], UsdShade.Tokens.weakerThanDescendants, "physics")
            if b["vis"]: UsdGeom.Scope.Define(st, f"{R}/{n}/Visuals")
            for v in b["vis"]:
                q = f"{R}/{n}/Visuals/{v['n']}"
                if v["kind"] == "mesh": mesh(q, *v["mesh"], v["m"])
                elif v["kind"] == "slats": g = mesh(q, *s.meshes[v["rows"]], "slat"); (g.AddTranslateOp().Set(Gf.Vec3d(0, 0, v["dz"]/1000)) if v["dz"] else None)
                elif v["kind"] == "box": g = box(q, v["c"], v["h"]); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(looks[v["m"]])
                else: g = UsdGeom.Cylinder.Define(st, q); g.CreateAxisAttr("X"); r, l = v["r"]/1000, v["l"]/1000; g.CreateRadiusAttr(r); g.CreateHeightAttr(2*l); g.CreateExtentAttr([(-l, -r, -r), (l, r, r)]); g.AddTranslateOp().Set(Gf.Vec3d(*(float(x)/1000 for x in v["c"]))); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(looks[v["m"]])
        J = R + "/Joints"; UsdGeom.Scope.Define(st, J); w = UsdPhysics.FixedJoint.Define(st, J + "/to_wall"); w.CreateBody1Rel().SetTargets([f"{R}/frame"])
        def joint(cls, n, b0, b1, lo, hi, up=0.0):
            q = cls.Define(st, f"{J}/{n}"); q.CreateBody0Rel().SetTargets([f"{R}/{b0}"]); q.CreateBody1Rel().SetTargets([f"{R}/{b1}"]); q.CreateLocalPos0Attr(v3([a - c for a, c in zip(s.bodies[b1]["pos"], s.bodies[b0]["pos"])]) + Gf.Vec3f(0, 0, up)); q.CreateLocalPos1Attr(Gf.Vec3f(0)); q.CreateLocalRot0Attr(Gf.Quatf(1)); q.CreateLocalRot1Attr(Gf.Quatf(1))
            q.CreateAxisAttr("X" if cls is UsdPhysics.RevoluteJoint else "Z"); (q.CreateLowerLimitAttr(float(lo)) if lo is not None else None); q.CreateUpperLimitAttr(float(hi)); return q
        def state(p, axis, v): p.AddAppliedSchema(f"PhysicsJointStateAPI:{axis}"); put(p, f"state:{axis}:physics:position", T.Float, float(v)); put(p, f"state:{axis}:physics:velocity", T.Float, 0.0)
        def mimic(p, lead, ratio):                                    # q = ratio * lead; PhysX writes it as q + gearing * lead + offset = 0. A turning joint counts in degrees there, so its ratio is degrees per metre
            p.AddAppliedSchema("PhysxMimicJointAPI:rotX"); put(p, "physxMimicJoint:rotX:gearing", T.Float, -float(ratio)); put(p, "physxMimicJoint:rotX:offset", T.Float, 0.0); p.CreateAttribute("physxMimicJoint:rotX:referenceJointAxis", T.Token, False, Sdf.VariabilityUniform).Set("rotX"); p.CreateRelationship("physxMimicJoint:rotX:referenceJoint", False).SetTargets([lead])
        for n, b in s.bodies.items():
            j = b["joint"]
            if not j: continue
            if n == "leaf":
                d = joint(UsdPhysics.PrismaticJoint, "door", "frame", n, 0, s.S/1000); p = d.GetPrim()
                p.AddAppliedSchema("PhysxJointAxisAPI:linear"); [put(p, "physxJointAxis:linear:" + k, T.Float, float(v)) for k, v in (("staticFrictionEffort", s.fric), ("dynamicFrictionEffort", s.fric), ("viscousFrictionCoefficient", s.p["damping"]), ("armature", s.arm))]
                p.AddAppliedSchema("NewtonJointAPI"); [put(p, "newton:" + k, T.Float, float(v)) for k, v in (("friction", s.fric), ("damping", s.p["damping"]), ("armature", s.arm))]
                D = UsdPhysics.DriveAPI.Apply(p, "linear"); on = s.operate == "motor"; D.CreateTypeAttr("force"); D.CreateStiffnessAttr(0.0); D.CreateDampingAttr(100*s.inertia if on else 0.0); D.CreateMaxForceAttr(float(s.motor_force)); D.CreateTargetVelocityAttr(0.0);      # an operator with up, stop, down: set the target velocity
                state(p, "linear", q0["door"]/1000)
            elif j.get("parent"):
                e = joint(UsdPhysics.PrismaticJoint, j["n"], j["parent"], n, 0, j["hi"]/1000); D = UsdPhysics.DriveAPI.Apply(e.GetPrim(), "linear"); D.CreateTypeAttr("force"); D.CreateStiffnessAttr(j["k"]); D.CreateDampingAttr(j["c"]); D.CreateTargetPositionAttr(j["rest"]/1000); state(e.GetPrim(), "linear", 0)
            elif j["kind"] == "slide": q = joint(UsdPhysics.PrismaticJoint, n, "frame", n, 0, j["hi"]/1000); mimic(q.GetPrim(), J + "/door", j["ratio"]); state(q.GetPrim(), "linear", q0[n]/1000)
            elif j["kind"] == "hinge": q = joint(UsdPhysics.RevoluteJoint, n, "frame", n, math.degrees(j["lo"]), math.degrees(j["hi"])); mimic(q.GetPrim(), J + "/door", math.degrees(j["ratio"]*1000)); state(q.GetPrim(), "angular", math.degrees(q0[n]))
            else:                                                     # slats to look at: a light upward pull, a stop in the hood, and "never higher than the bar"
                a, x = q0[n]/1000, q0["door"]/1000; q = joint(UsdPhysics.PrismaticJoint, n, "frame", n, -a, j["hi"]/1000 - a, a); q.CreateExcludeFromArticulationAttr(True); D = UsdPhysics.DriveAPI.Apply(q.GetPrim(), "linear"); D.CreateTypeAttr("force"); D.CreateStiffnessAttr(0.0); D.CreateDampingAttr(1000.0); D.CreateTargetVelocityAttr(10.0); D.CreateMaxForceAttr(0.5)
                f = joint(UsdPhysics.PrismaticJoint, n + "_with_leaf", "leaf", n, None, x - a, a - x); f.CreateExcludeFromArticulationAttr(True)      # frames start together, also in a door built part open
        st.GetRootLayer().Export(str(path)); return st


def _tree(B, parent=None):                                           # bodies in the order in which MuJoCo numbers their joints
    for n, b in B.items():
        if b["joint"] and b["joint"].get("parent") == parent: yield n; yield from _tree(B, n)


LOOKS = dict(slat=((0.66, 0.69, 0.71), 0.4, 0.35, 0.42), guide=((0.10, 0.11, 0.12), 0.2, 0.1, 0.55), hood=((0.60, 0.63, 0.65), 0.5, 0.55, 0.38), bar=((0.80, 0.82, 0.84), 0.6, 0.8, 0.32), rubber=((0.05, 0.05, 0.055), 0.05, 0.0, 0.9), zinc=((0.72, 0.74, 0.75), 0.6, 0.8, 0.35), grip=((0.93, 0.62, 0.08), 0.4, 0.1, 0.45))       # colour, shine, metallic, roughness


def ribbon(poly, t, a, b, axes):
    """A bent sheet: the line `poly` with thickness t, pulled from a to b. axes "yzx": the line lies in Y-Z and is pulled along X; "xyz": in X-Y, pulled along Z."""
    P = np.array(poly, float); d = np.diff(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; m = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]]); m /= np.linalg.norm(m, axis=1)[:, None]
    c = np.r_[1, np.maximum((n[:-1]*m[1:-1]).sum(1), 0.5), 1]; o = m*(t/2/c)[:, None]; Q = np.vstack([P + o, (P - o)[::-1]]); N, k = len(Q), len(P)
    V = np.vstack([np.c_[Q, np.full(N, v)] for v in (a, b)]); V = V[:, [2, 0, 1]] if axes == "yzx" else V
    side = [(i, i + N, (i + 1) % N + N, (i + 1) % N) for i in range(N)]; cap = [(i, i + 1, N - 2 - i, N - 1 - i) for i in range(k - 1)]
    F = side + cap + [tuple(v + N for v in q[::-1]) for q in cap]
    c0 = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]]); out = V[list(F[0])].mean(0) - np.r_[V[[0, N - 1]].mean(0)]; return V, (F if c0@out > 0 else [q[::-1] for q in F])


def slat_mesh(s, n):
    prof = SLATS[s.slat]["prof"]; P = [((y - 0.5)*s.depth, (i + z)*s.pitch) for i in range(n) for y, z in prof] + [((prof[0][0] - 0.5)*s.depth, (n + prof[0][1])*s.pitch)]; return ribbon(P, 1.0, -s.end, s.end, "yzx")


def chain(x, y, z0, z1):                                              # a run of chain as links turned by 90 degrees: flat lozenges, light enough for a wall of doors
    V, F = [], []; p = 26.0
    for i in range(int((z1 - z0)//p)):
        a, b = (5, 1.6) if i % 2 else (1.6, 5); z = z0 + i*p; o = len(V); V += [(x - a, y - b, z + 3), (x + a, y - b, z + 3), (x + a, y + b, z + 3), (x - a, y + b, z + 3), (x - a, y - b, z + p + 1), (x + a, y - b, z + p + 1), (x + a, y + b, z + p + 1), (x - a, y + b, z + p + 1)]
        F += [tuple(o + k for k in q) for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
    return np.array(V, float), F


def crease_normals(V, F, deg=42):
    """One normal per face corner, smooth across bends under `deg` degrees."""
    V = np.asarray(V, float); FN = np.array([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) for f in F]); FN /= np.maximum(np.linalg.norm(FN, axis=1), 1e-12)[:, None]; at = {}
    for i, f in enumerate(F):
        for v in f: at.setdefault(v, []).append(i)
    k = math.cos(math.radians(deg)); out = []
    for i, f in enumerate(F):
        for v in f: q = FN[at[v]]; n = q[q@FN[i] > k].sum(0); out.append(n/np.linalg.norm(n))
    return out
