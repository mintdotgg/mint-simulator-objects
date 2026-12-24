"""python test_busway_joint.py: builds the joint in the manual's order, tries it 200 times with a badly hung section, and does the wrong things on purpose. MuJoCo; about a minute on 3 cores.
With a number behind it, e.g. "python test_busway_joint.py 5", it repeats only the tries inside the tolerance, that many sets of 100.
Writes tests.json (every number) and curves.json (for the picture). Exits 1 if a check fails."""
import json, math, os, sys, time, numpy as np, mujoco as mj
from multiprocessing import Pool
import busway_joint as b
from hands import Sim, peak, push, PUSH, PRESS

TOL = dict(z=1.0, y=2.0, pitch=0.5, roll=0.5, yaw=0.5)               # the stated tolerance of section B at the joint: mm and degrees, all at once, either way
GAP = 3.0                                                            # and a gap of 0 to 3 mm
N_IN, N_OUT = 100, 100
READY = dict(top_x=-103.0, bottom_x=-118.0, ab=(0, -21.0, 0), cn=(0, 21.0, 0), parts=("top", "bottom", "ab", "cn"))      # both halves already in the mouth of their channels
rnd = lambda v, n=2: round(float(v), n)


def finished(**k):
    s = Sim(**dict(b.DONE, **k)); s.let_go("ab"); s.let_go("cn"); s.screws("top"); s.screws("bottom"); s.run(0.4); return s


# ---- 1. at rest
def rest():
    m = mj.MjModel.from_xml_path("busway_joint.xml"); d = mj.MjData(m); mj.mj_step(m, d, nstep=3000); ids = [m.body(n).id for n in ("A", "B", "top", "bottom", "ab", "cn", "tool")]; P = []
    for _ in range(1000): mj.mj_step(m, d); P.append(d.xpos[ids].copy())
    tilt = max(abs(math.degrees(math.asin(d.body(n).xmat[6]))) for n in "AB"); end = max(abs(d.body(n).xpos[2])*1e3 for n in "AB")
    m2 = mj.MjModel.from_xml_path("busway_joint_done.xml"); d2 = mj.MjData(m2); mj.mj_resetDataKeyframe(m2, d2, m2.key("tight").id); mj.mj_step(m2, d2, nstep=2000); Nm = d2.actuator_force/b.clamp(1.0)
    return [("busway_joint_done.xml with its key tight: the weakest of the 24 screws holds", Nm.min(), 5 < Nm.min() and Nm.max() < 8.5, "N m", "between 5 and 8.5"), ("hung and left alone: both sections hang level", tilt, tilt < 0.05, "deg", "< 0.05"), ("their ends at the joint stay at the height they were hung at", end, end < 0.2, "mm", "< 0.2"),
            ("nothing trembles: largest movement of any part in 0.5 s", np.ptp(np.array(P), axis=0).max()*1e3, np.ptp(np.array(P), axis=0).max()*1e3 < 0.05, "mm", "< 0.05")], {}


# ---- 2. the joint, step by step
def clean():
    s = Sim(top_x=-180.0, bottom_x=-420.0, parts=("top", "bottom", "ab", "cn")); R = []
    F = s.slide("top"); f = push(F); R.append(("step 1, the top coupler goes over the joint: push", f, f < PUSH and abs(s.x("top")) < 1, "N", f"< {PUSH:.0f}")); s.screws("top"); o = s.off()
    R.append(("its 12 screws at 6.8 N m: height step left between the housings", abs(o[2]), abs(o[2]) < 0.2, "mm", "< 0.2")); s.lift("ab"); ab = s.seat("ab"); s.let_go("ab")
    R += [("step 2, first connector half, up through the slot and straight sideways: press", peak(ab), peak(ab) < 1000, "N", "< 1000, a choice (see README)"), ("it is home: worst corner of its plate", s.left("ab")[0], s.left("ab")[0] < 0.3, "mm to go", "< 0.3")]
    s.move("cn", (-260, 0, 0), 800); s.lift("cn"); cn = s.seat("cn"); s.let_go("cn"); R += [("step 3, second half: press", peak(cn), peak(cn) < 1000, "N", "< 1000"), ("it is home", s.left("cn")[0], s.left("cn")[0] < 0.3, "mm to go", "< 0.3")]
    F = s.slide("bottom"); f = push(F); x = s.x("bottom"); R.append(("step 4, the bottom coupler goes over, its block between the two halves: push", f, f < PUSH and abs(x) < 1, "N", f"< {PUSH:.0f}")); s.screws("bottom"); s.run(0.5); n = s.noise(0.5)
    R.append(("the finished joint does not tremble: largest movement in 0.5 s", n, n < 0.05, "mm", "< 0.05"))
    return R, dict(ab=[[rnd(q[4], 3), rnd(q[1], 1)] for q in ab], cn=[[rnd(q[4], 3), rnd(q[1], 1)] for q in cn])


def half_step():
    P = []
    for dt in (0.0005, 0.00025): s = Sim(top_x=0.0, ab=(0, -21.0, 0), parts=("top", "ab"), dt=dt); s.screws("top"); P.append(peak(s.seat("ab")))
    e = abs(P[1]/P[0] - 1)*100; return [("the same press with half the time step: the force differs by", e, e < 10, "%", "< 10")], dict(press_by_step=P)


# ---- 3. the lever tool
def tool():
    R = []; X = {}; side = 0.0
    for half, turned, ab in (("ab", False, (0, -11.0, 0)), ("cn", True, (0, 0, 0))):
        s = Sim(top_x=0.0, ab=ab, cn=(0, 11.0, 0), tool_at=(0, 0, -150.0), tool_turned=turned, parts=("top", "tool", "ab") + (("cn",) if turned else ())); s.screws("top"); s.let_go("ab") if turned else None
        s.soften(half, k=(2, 0, 2), kr=5.0); s.soften("tool", k=(20, 2, 5), kr=200.0); s.lever, s.lever_max = 0.0, 60; s.move("tool", (0, 0, 150.5), 400); C = []
        for x in (0, 60, -60, 0):                                    # start at the joint, then towards the two ends, then once more in the middle
            s.move("tool", (x - s.pose("tool")[0][0], 0, 0), 400); s.turn(90, each=lambda: C.append((s.left(half)[0], abs(s.lever_F), abs(s.pose("A")[0][1]), s.mean))); s.turn(0, speed=4.0)
        C = np.array(C); f = np.convolve(C[:, 1], np.ones(20)/20, "same"); i = int(np.argmax(C[:, 3] < 1.0)); X[half] = f[:i or None].max(); left = s.left(half)[0]
        R += [(f"lever tool, half {half}: four turns bring it home", left, left < 0.5, "mm to go", "< 0.5"), (f"lever tool, half {half}: hand at the end of the 300 mm lever, until home", X[half], X[half] < 60, "N", "< 60")]; side = max(side, C[:, 2].max())
    s = Sim(top_x=0.0, ab=(0, -21.0, 0), parts=("top", "ab")); s.screws("top"); C = s.seat("ab", pair=False); y = C[int(np.argmax(C[:, 0] < 1.0)), 3]
    R.append(("WRONG: the same press from inside without a collar pushes the hung sections aside", y, y > 5, "mm", f"> 5; with the tool {side:.1f}")); return R, dict(side_with_tool=side, side_without=y, lever_N=X)


# ---- 4. strength of the finished joint
def strength():
    s = finished(); o = s.opening(); R = []; X = {}; s.pull = 0.0
    for f in np.linspace(0, 3000, 31)[1:]: s.pull = float(f); s.run(0.02)
    tip = np.abs(np.r_[s.tips("top"), s.tips("bottom")]).max(); R.append(("24 screws at 6.8 N m: every tip stands on the rail, the worst is off by", tip, tip < 0.7, "mm", "< 0.7, the play of the coupler is 0.5"))
    s.run(0.3); g = (s.opening() - o).max(); R.append(("24 screws tight, sections pulled apart with 3000 N: the joint opens", g, g < 0.2, "mm", "< 0.2"))
    s = finished(); o = s.opening(); [s.loosen(c) for c in ("top", "bottom")]; s.run(0.2); f = 0.0
    while f < 3000 and (s.opening() - o).max() < 1.0: f += 10; s.pull = f; s.run(0.01)
    X["loose_N"] = f; R.append(("WRONG: screws not tightened, it opens by 1 mm at a pull of", f, f < 1000, "N", "< 1000, so that the mistake shows"))
    s = finished(); o = s.opening(); z = s.pose("A")[0][2]; s.cut("hanger_B1"); s.run(1.0); g = (s.opening() - o).max(); q = s.d.qpos[s.m.joint("hanger_B2_z").qposadr[0]]; j = s.m.joint("hanger_B2_z"); N = s.m.jnt_stiffness[j.id]*(s.m.qpos_spring[j.qposadr[0]] - q)
    M = N*2.25 - b.MASS*b.G*1.5; X["moment"] = M; sink = z - s.pose("A")[0][2]
    s = finished(); o = s.opening(); s.cut("hanger_A1", "hanger_B1"); s.run(1.0); g2 = (s.opening() - o).max()
    R += [("one hanger beside the joint taken away, 3 m between the others: the joint opens", g, g < 0.2, "mm", f"< 0.2; it carries {M:.0f} N m"), ("and sinks", sink, sink < 1.0, "mm", "< 1"), ("both hangers beside the joint taken away, 4.5 m between the others (3 m is allowed): the joint opens", g2, g2 < 0.5, "mm", f"< 0.5; it carries {(b.MASS*b.G*0.75 + (b.P0['top_kg'] + b.P0['bottom_kg'] + 2*b.P0['connector_kg'])*b.G*2.25/2):.0f} N m")]; return R, X


# ---- 5. wrong on purpose
def hung_low(h):
    """The hanger far from the joint is h mm too low (or, h < 0, too high), the near one is right: section B tips about the near hanger, and its end at the joint goes the other way."""
    a, c = b.P0["hang_x"]; return dict(pitch=math.degrees(math.atan(h/(c - a))), z=h*a/(c - a))


def levels():
    R = []
    for h, good in ((2.0, True), (6.0, False)):
        s = Sim(hung_low(h), top_x=-110.0, parts=("top",)); s.slide("top"); x = -s.x("top")
        R.append((("far hanger 2 mm too low: the top coupler still goes over" if good else "WRONG: far hanger 6 mm too low, so that the end at the joint stands 3 mm high: the top coupler stops short"), x, (abs(x) < 1) if good else x > 50, "mm from its place", "< 1" if good else "> 50"))
    return R, {}


def order():
    s = Sim(top_x=0.0, bottom_x=0.0, ab=(0, -35.0, -140.0), parts=("top", "bottom", "ab")); [s.screws(c) for c in ("top", "bottom")]; s.soften("ab", fmax=(200, 200, 200)); s.move("ab", (0, 0, 140), 400); z = -s.pose("ab")[0][2]
    R = [("WRONG: bottom coupler on first: a connector half does not get in from below any more", z, z > 50, "mm too low", "> 50, pushed with 200 N")]; X = {}
    for d in (0.5, 1.0, 2.0, 3.0):                                   # how far may a half stand off, so that the bottom coupler still closes?
        s = Sim(top_x=0.0, bottom_x=-140.0, ab=(0, -d, 0), cn=(0, 0, 0), parts=("top", "bottom", "ab", "cn")); s.let_go("ab"); s.let_go("cn"); s.screws("top"); s.slide("bottom"); X[d] = -s.x("bottom")
    ok = [d for d, x in X.items() if abs(x) < 1]; R += [("the bottom coupler closes while a half stands off by up to", max(ok, default=0), max(ok, default=0) >= 0.5, "mm", ">= 0.5"), ("WRONG: a half left 3 mm short: the block meets its plate, the bottom coupler stops short", X[3.0], X[3.0] > 50, "mm from its place", "> 50")]
    s = Sim(top_x=0.0, ab=(0, -21.0, 0), parts=("top", "ab"), swap=True); s.screws("top"); s.seat("ab"); g = s.left("ab")[0]; R.append(("WRONG: a half put into the other side: it does not go in", g, g > 10, "mm to go", f"> 10, pressed with {PRESS:.0f} N")); return R, dict(closes=X)


# ---- 6. tolerance: one thing off at a time, then everything off at once
AXES = dict(z=(-3, -2, -1, 0.5, 1, 1.5, 2, 3), y=(1, 2, 3, 4), pitch=(-1, 0.5, 1, 1.5), roll=(1, 2, 3), yaw=(0.5, 1, 1.5), gap=(3, 20))


def single(a):
    ax, v = a; o = {} if ax == "none" else {ax: v}; s = Sim(o, top_x=-110.0, ab=(0, -21.0, 0), parts=("top", "ab")); F = s.slide("top"); on = abs(s.x("top")) < 2; r = dict(axis=ax, off=v, coupler=bool(on), push=rnd(push(F), 0))
    if not on: s = Sim(o, ab=(0, -21.0, 0), parts=("ab",))                # the coupler stops here: how would the connector do without it?
    else: s.screws("top")
    C = s.seat("ab"); r.update(home=bool(s.left("ab")[0] < 1), press=rnd(peak(C), 0)); return r


def limit(a):
    """The largest offset that still works, by halving the interval seven times. what: top (the top coupler goes over with at most 150 N), connector (goes home, without any coupler)
    or bottom (the top coupler goes over and is tightened, and then the bottom coupler still goes over)."""
    what, ax, sign, hi, stiff, over = a; lo = 0.0
    for _ in range(7):
        v = (lo + hi)/2; o = hung_low(sign*v) if ax == "far hanger" else {ax: sign*v}
        s = Sim(o, ab=(0, -21.0, 0), parts=("ab",), **over) if what == "connector" else Sim(o, top_x=-110.0, bottom_x=-110.0, parts=("top", "bottom") if what == "bottom" else ("top",), **over)
        if stiff: s.grip()
        if what == "connector": s.seat("ab", speed=80.0); ok = s.left("ab")[0] < 1
        else: s.slide("top"); ok = abs(s.x("top")) < 2
        if what == "bottom" and ok: s.screws("top"); s.slide("bottom"); ok = abs(s.x("bottom")) < 2
        lo, hi = (v, hi) if ok else (lo, v)
    return dict(what=what, axis=ax, sign=sign, stiff=stiff, over=over, largest=rnd(lo))


WAYS = (("z", 1, 8.0), ("z", -1, 8.0), ("y", 1, 8.0), ("pitch", 1, 4.0), ("pitch", -1, 4.0), ("roll", 1, 6.0), ("yaw", 1, 4.0), ("gap", 1, 20.0))
LIMITS = [(w, *q, False, {}) for w in ("connector", "bottom", "top") for q in WAYS] + [("top", *q, True, {}) for q in WAYS if q[0] in ("y", "z", "yaw")] + [("top", "z", 1, 8.0, False, {k: v}) for k, v in (("edge", 1.0), ("edge", 3.0), ("play", 0.3), ("play", 0.8))] + [("top", "far hanger", q, 12.0, False, {}) for q in (1, -1)]


def one_try(a):
    """Section B off in all six ways at once. Then the whole joint: top coupler, both halves, bottom coupler. Nobody helps section B into place: only the parts pull it."""
    seed, inside = a; r = np.random.default_rng(seed); u = r.uniform(-1, 1, 5)
    if not inside: u *= r.uniform(1.0, 2.5)/np.abs(u).max()          # the worst of the five is 1 to 2.5 times the tolerance
    o = {n: float(v*x) for (n, v), x in zip(TOL.items(), u)}; o["gap"] = float(r.uniform(0, GAP)); worst = float(np.abs(u).max()); s = Sim(o, **READY); F = s.slide("top"); out = dict(off={k: rnd(v, 3) for k, v in o.items()}, inside=inside, worst=rnd(worst, 3), push=rnd(push(F), 1), stage="top coupler", done=False, overlap=rnd(s.overlap(), 3)); deep = lambda: out.update(overlap=max(out["overlap"], rnd(s.overlap(), 3)))
    if abs(s.x("top")) > 2: return out
    s.screws("top"); deep(); P = []
    for n in ("ab", "cn"):
        C = s.seat(n, speed=100.0); s.let_go(n); s.run(0.01); deep(); P.append(peak(C)); out.update(stage=n, press=rnd(max(P), 0), left=rnd(s.left(n)[0]))
        if s.left(n)[0] > 1.0: return out
    s.slide("bottom"); deep(); out.update(stage="bottom coupler", step=[rnd(v) for v in s.off()], bottom_x=rnd(s.x("bottom")))
    if abs(s.x("bottom")) < 2: out.update(stage="finished", done=True)
    return out


JOBS = [(strength, None), (tool, None), (clean, None), (order, None), (rest, None), (half_step, None), (levels, None)] + [(single, ("none", 0.0))] + [(single, (n, float(v))) for n, V in AXES.items() for v in V] + [(limit, q) for q in LIMITS] + [(one_try, (k, k < N_IN)) for k in range(N_IN + N_OUT)]
def run(j): f, a = j; return f() if a is None else f(a)


if __name__ == "__main__":
    if sys.argv[1:]:                                                 # python test_busway_joint.py 5: only the tries inside the tolerance, five sets of 100 with other random numbers
        with Pool(min(3, os.cpu_count() or 1)) as p:
            for k in range(int(sys.argv[1])): R = p.map(one_try, [(n + (900 + 100*k if k else 0), True) for n in range(100)], chunksize=2); print("set", k + 1, "joints finished", sum(q["done"] for q in R), "of 100", flush=True)
        sys.exit()
    t = time.time(); open("busway_joint.xml", "w").write(b.mjcf()); open("busway_joint_done.xml", "w").write(b.mjcf(**b.DONE, held=False, tight=True)); cores = min(3, os.cpu_count() or 1)
    with Pool(cores) as p: out = p.map(run, JOBS, chunksize=1)
    by = {f.__name__: r for (f, a), r in zip(JOBS, out) if a is None}; S = [r for (f, a), r in zip(JOBS, out) if f is single]; T = [r for (f, a), r in zip(JOBS, out) if f is one_try]; K = [r for (f, a), r in zip(JOBS, out) if f is limit]; I, O = [q for q in T if q["inside"]], [q for q in T if not q["inside"]]
    n_in, n_out = sum(q["done"] for q in I), sum(q["done"] for q in O); press = [q["press"] for q in I if q["done"]]; pushes = [q["push"] for q in I if q["done"]]
    TR = [(f"section B off by up to {TOL['z']:g} mm in height, {TOL['y']:g} mm sideways, {TOL['pitch']:g} deg tilt, {TOL['roll']:g} deg roll, {TOL['yaw']:g} deg in plan, all at once: joints finished", n_in, n_in >= 0.95*N_IN, f"of {N_IN}", ">= 95 of 100"),
          ("the worst of these off by 1 to 2.5 times as much: joints finished", n_out, n_out <= 0.7*N_OUT, f"of {N_OUT}", "clearly fewer, <= 70"), ("largest press on a connector half in the finished ones inside the tolerance", max(press, default=0), max(press, default=1e9) < 1000, "N", "< 1000"),
          ("no cheating: deepest overlap of two parts in all 200 tries", max(q["overlap"] for q in T), max(q["overlap"] for q in T) < 0.15, "mm", "< 0.15")]
    big = {(q["what"], q["axis"], q["sign"]): q["largest"] for q in K if not q["stiff"] and not q["over"]}
    TR.append(("a twist that the top coupler hides and the bottom coupler does not forgive: roll that stops the last step", big["bottom", "roll", 1], big["bottom", "roll", 1] < big["top", "roll", 1] - 1, "deg", f"well below the {big['top', 'roll', 1]} deg that the top coupler lets pass"))
    rows = [r for n in ("rest", "clean", "half_step", "tool", "strength") for r in by[n][0]] + TR + [r for n in ("levels", "order") for r in by[n][0]]
    for n, v, ok, u, need in rows: print("PASS" if ok else "FAIL", n, "|", rnd(v, 3), u, "| need", need)
    print("\noff by          top coupler (at most 150 N)   first connector half")
    for r in S: print(f"{r['axis']:6s}{r['off']:+6.2f}    {'goes over, ' + format(r['push'], '.0f') + ' N' if r['coupler'] else 'stops':28s}  {format(r['press'], '.0f') + ' N' if r['home'] else 'not home'}{'' if r['coupler'] else ', if it is tried without the coupler'}")
    print("\nlargest offset that still works" + "".join(f"\n  {q['what']:10s}{q['axis']:11s}{'+' if q['sign'] > 0 else '-'}{q['largest']:<6g}{'section B gripped stiffly ' if q['stiff'] else ''}{q['over'] or ''}" for q in K)); stage = {}
    for q in O: stage[q["stage"]] = stage.get(q["stage"], 0) + 1
    print("\noutside the tolerance they end at:", stage, "| inside, push median", rnd(np.median(pushes), 0), "max", max(pushes), "| press median", np.median(press), "max", max(press), "| seconds", rnd(time.time() - t, 0))
    json.dump(dict(mujoco=mj.__version__, tolerance=dict(TOL, gap=GAP), estimates=b.P0, results=[dict(test=n, value=rnd(v, 3), unit=u, need=need, ok=bool(ok)) for n, v, ok, u, need in rows], one_at_a_time=S, largest_offsets=K, outside_ends_at=stage, more={n: by[n][1] for n in ("half_step", "tool", "strength", "order")}), open("tests.json", "w"), indent=1, default=float)
    json.dump(dict(by["clean"][1], tries=[[q["worst"], q["push"], q["done"], q["inside"], q["stage"]] for q in T]), open("curves.json", "w")); sys.exit(not all(r[2] for r in rows))
