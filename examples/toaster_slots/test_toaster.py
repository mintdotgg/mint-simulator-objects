"""test_toaster.py: every number in the README, from the simulation -> tests.json.   python test_toaster.py [runs per line, default 200]"""
import json, math, sys, time
import numpy as np, mujoco as mj
from concurrent.futures import ProcessPoolExecutor
import toaster as t, hand as h
OFF = {"slightly": (8, 6, 3, 5, 4), "more": (10, 10, 4, 8, 6)}         # off line by up to: mm along the slot, mm across, degrees rolled, leaning, turned
WAY = {"boxes": ("plain", "box"), "boxes, round slice": ("plain", "round"), "ours": ("lips", "round")}
rnd = lambda off, seed: np.random.default_rng(seed).uniform(-1, 1, (1000, 5)) * [OFF[off][0] / 1000, OFF[off][1] / 1000, *map(math.radians, OFF[off][2:])]


def series(a):
    """n slices, each off line by another amount: share that goes in while the toaster never pushes back with more than 5 N, 10 N, 20 N"""
    off, way, mu, arm, n, S = a; kind, sl = WAY[way]; r = h.Run(h.world(S, mu, kind, sl, arm), S); o = []; after = []
    for e in rnd(off, 11)[:n]:
        z, F = r.insert(e); o.append((z < 10 and F < 5, z < 10 and F < 10, z < 10))
        if way == "ours" and off == "slightly" and z < 10: r.release(); r.step(1.0); after.append((r.low(), r.lean()))
    return a, [round(100 * float(v), 1) for v in np.mean(o, 0)], [round(float(v), 2) for v in np.max(after, 0)] if after else None


def cycle(a):
    """one round: in, lever down, held, up, taken out; the toaster stands loose on the table"""
    seed, mu, slices = a; m = h.world(mu=mu, free=True, slices=slices, press=True); r = h.Run(m); d = r.d; q = {}; e = rnd("slightly", 23)[seed]; z, F = r.insert(e); q["in"] = z < 10; r.release(); r.step(0.8); J = d.joint("lever"); up = r.standing(); f = m.actuator("fz").id; mg = m.actuator("magnet").id; p0 = d.body("toaster").xpos.copy(); push = [0.0]; tip = [0.0]
    def look(_):
        if J.qpos[0] < 0.057: push[0] = max(push[0], d.actuator_force[f])
        tip[0] = max(tip[0], abs(1 - d.body("toaster").xmat[8]))
    d.ctrl[mg] = 1
    def down(T, end=0.071):
        def go(x): d.ctrl[f] = min(end, 0.1 * x); look(x)
        r.step(T, go)
    down(0.42, 0.040); d.ctrl[f] = 0; r.step(1.0); q["half_way"] = 1000 * J.qpos[0]                        # let go half way: it comes up again
    down(1.1); q["press_N"] = push[0]; d.ctrl[f] = 0; r.step(5.0); q["held_mm"] = 1000 * J.qpos[0]; q["top_below_rim_mm"] = -r.standing(); q["moved_mm"] = 1000 * float(np.linalg.norm(d.body("toaster").xpos[:2] - p0[:2])); q["tipped_deg"] = math.degrees(math.acos(1 - tip[0]))
    d.ctrl[mg] = 0; hi = [-1e9]; tm = [None]
    def fly(x):
        hi[0] = max(hi[0], r.standing())
        if tm[0] is None and J.qpos[0] < 0.002: tm[0] = x
    r.step(2.0, fly); q["up_s"] = tm[0] if tm[0] is not None else 9.0; q["hop_mm"] = hi[0] - r.standing(); q["stands_out_mm"] = r.standing(); q["stands_out_before_mm"] = up; q["lean_deg"] = r.lean()
    s = m.body("slice").id; b = d.body("slice"); g = np.array([0, 0, r.h - 0.008]); p = b.xpos + b.xmat.reshape(3, 3) @ g; Z = p.copy(); F = [0.0]                                                          # taken by the upper edge and pulled straight up at 0.1 m/s
    def pull(x):
        Z[2] += 0.1 * m.opt.timestep; c = b.xpos + b.xmat.reshape(3, 3) @ g; v = 300 * (Z - c) - 4 * d.cvel[s, 3:]; d.xfrc_applied[s, :3] = v; d.xfrc_applied[s, 3:] = np.cross(c - d.xipos[s], v) - 0.004 * d.cvel[s, :3]; F[0] = max(F[0], v[2])
    r.step(1.5, pull); q["pull_N"] = F[0]; q["out_mm"] = 1000 * (b.xpos[2] - r.h) - t.SIZE[2]; q["toaster_lifted_mm"] = 1000 * float(d.body("toaster").xpos[2])
    if slices > 1: q["second_stands_out_mm"] = r.standing("slice2")
    return {k: float(v) for k, v in q.items()}


def fall(up):
    """200 slices let go above the slot instead of carried in: share that stands on the carriage, and the deepest any of them went, mm"""
    m = h.world(mu=0.5); r = h.Run(m); g = np.random.default_rng(2); n, low = 0, 1e9; k = m.joint("slice_free").qposadr[0]
    for _ in range(200):
        r.start(*(g.uniform(-1, 1, 5) * [0.006, 0.004, *map(math.radians, (3, 3, 3))])); r.release(); r.d.qpos[k + 2] += up - 0.012; r.d.ctrl[r.A["z"]] = r.z0 + 0.3; mj.mj_forward(m, r.d)
        for _ in range(900): mj.mj_step(m, r.d); low = min(low, r.low())
        n += abs(r.low()) < 3
    return n / 2, round(-low, 1)


def soft():
    """how far the edge of a slice gives way on a rod of 5 mm radius, mm at 2, 5 and 10 N"""
    m = mj.MjModel.from_xml_string(f'''<mujoco><compiler autolimits="true"/><option timestep="0.002" integrator="implicitfast" cone="elliptic"/><default><default class="contact"><geom condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" mass="0"/></default></default><worldbody><geom type="capsule" fromto="-0.1 0 0.1 0.1 0 0.1" size="0.005" class="contact"/>
<body pos="0 0 {0.105 + t.SLICE[1] / 2000}"><joint type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="{t.MASS["slice"]}" diaginertia="0.0001 0.0001 0.0001"/>{t.bread()}</body></worldbody></mujoco>'''); o = []
    for F in (2, 5, 10):
        d = mj.MjData(m); d.xfrc_applied[1, 2] = -F + t.MASS["slice"] * 9.81
        for _ in range(1500): mj.mj_step(m, d)
        o.append(round(-1000 * float(d.qpos[0]), 2))
    return o


def speed():
    m = h.world(free=True, slices=2, press=True); r = h.Run(m); r.insert((0, 0, 0, 0, 0)); r.release(); r.step(1.0); n = 20000; t0 = time.time(); mj.mj_step(m, r.d, n); return round(n / (time.time() - t0))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200; t0 = time.time(); MUS = (0.1, 0.3, 0.5, 0.8); out = dict(mujoco=mj.__version__, runs_per_line=n, off_line={k: dict(zip(("along_mm", "across_mm", "rolled_deg", "leaning_deg", "turned_deg"), v)) for k, v in OFF.items()})
    A = [(off, way, mu, arm, n, t.SLOT) for off in OFF for arm in h.ARM for way in WAY for mu in MUS]; O = [dict(t.SLOT, width=w, length=l, depth=d, pitch=max(54, w + 14), cage=c) for w, l, d, c in ((28, 130, 75, 26), (30, 130, 80, 26), (32, 130, 78, 27), (36, 135, 85, 30), (38, 140, 90, 31), (40, 145, 85, 32), (34, 260, 80, 29), (38, 260, 90, 31))]
    B = [("slightly", "ours", 0.5, "light", n, S) for S in O]; C = [(i, (0.3, 0.5, 0.7)[i % 3], 1 + i % 2) for i in range(48)]
    with ProcessPoolExecutor() as p: R = list(p.map(series, A + B)); K = list(p.map(cycle, C)); X = dict(zip((12, 50, 150), p.map(fall, (0.012, 0.050, 0.150))))
    out["straight_push_N"] = round(h.Run(h.world()).insert((0, 0, 0, 0, 0))[1], 2); out["edge_gives_way_mm_at_2_5_10_N"] = soft(); out["let_go_above_the_rim"] = {f"{k} mm": dict(stands_on_the_carriage=v[0], deepest_mm=v[1]) for k, v in X.items()}; print("let go above the rim:", out["let_go_above_the_rim"]); out["steps_per_second"] = speed()
    for off in OFF:
        for arm in h.ARM:
            print(f"\noff line by up to {OFF[off][:2]} mm, {OFF[off][2:]} degrees, {arm} arm: share of {n} slices that go in with a push under 5 / 10 / 20 N"); print(" " * 20 + "".join(f"friction {mu:<8}" for mu in MUS))
            for way in WAY: print(way.ljust(20) + "".join("/".join(f"{v:.0f}" for v in next(r[1] for r in R if r[0][:4] == (off, way, mu, arm))).ljust(17) for mu in MUS))
    out["series"] = [dict(off_line=r[0][0], slot=r[0][1], friction=r[0][2], arm=r[0][3], in_under_5N=r[1][0], in_under_10N=r[1][1], in_under_20N=r[1][2], **(dict(after_letting_go_above_carriage_mm=r[2][0], lean_deg=r[2][1]) if r[2] else {})) for r in R[:len(A)]]
    out["other_toasters"] = [dict(width=r[0][5]["width"], length=r[0][5]["length"], depth=r[0][5]["depth"], cage=r[0][5]["cage"], in_under_5N=r[1][0], in_under_10N=r[1][1]) for r in R[len(A):]]; print("\nother toasters:", *(f'{q["width"]}x{q["length"]}: {q["in_under_5N"]:.0f}/{q["in_under_10N"]:.0f}' for q in out["other_toasters"]))
    lo = lambda k: min(q[k] for q in K); hi = lambda k: max(q[k] for q in K); out["round"] = {k: [round(lo(k), 2), round(hi(k), 2)] for k in K[0]}; print("\nrounds:", len(K), json.dumps(out["round"])); print("straight:", out["straight_push_N"], "N | edge gives way:", out["edge_gives_way_mm_at_2_5_10_N"], "mm at 2, 5, 10 N |", out["steps_per_second"], "steps/s")
    get = lambda off, way, arm: [q for q in out["series"] if (q["off_line"], q["slot"], q["arm"]) == (off, way, arm)]
    T = [("slightly off line, light arm: 98 % go in under 5 N at every friction", min(q["in_under_5N"] for q in get("slightly", "ours", "light")), ">=", 98), ("slightly off line, stiff arm: 98 % go in under 10 N at every friction", min(q["in_under_10N"] for q in get("slightly", "ours", "stiff")), ">=", 98),
         ("let go, the slice stands on the carriage (mm)", max(q["after_letting_go_above_carriage_mm"] for q in out["series"] if "lean_deg" in q), "<=", 3), ("and leans no more than its slot lets it (degrees)", max(q["lean_deg"] for q in out["series"] if "lean_deg" in q), "<=", 16), ("let go up to 150 mm above the slot, it falls in and stands on the carriage (%)", min(v[0] for v in X.values()), ">=", 100), ("a straight slice meets no resistance (N)", out["straight_push_N"], "<=", 1), ("eight other toasters: 98 % go in under 10 N", min(q["in_under_10N"] for q in out["other_toasters"]), ">=", 98),
         ("rounds: every slice goes in", lo("in"), ">=", 1), ("lever let go half way comes up again (mm left)", hi("half_way"), "<=", 1.5), ("lever goes down with at most (N)", hi("press_N"), "<=", 14), ("the toaster stays where it is (mm)", hi("moved_mm"), "<=", 3), ("and does not tip (degrees)", hi("tipped_deg"), "<=", 0.5), ("the magnet holds the lever for 5 s (mm of 58)", lo("held_mm"), ">=", 57),
         ("the slice is below the rim while toasting (mm)", lo("top_below_rim_mm"), ">=", 10), ("up again within (s)", hi("up_s"), "<=", 0.5), ("the slice hops by at most (mm)", hi("hop_mm"), "<=", 40), ("it stands out of the slot by at least (mm)", lo("stands_out_mm"), ">=", 22), ("pulled out with at most (N)", hi("pull_N"), "<=", 3), ("and it is out (mm above the rim)", lo("out_mm"), ">=", 10), ("the toaster stays on the table (mm)", hi("toaster_lifted_mm"), "<=", 1), ("steps per second on one core", out["steps_per_second"], ">=", 10000)]
    out["tests"] = [dict(test=a, value=round(float(v), 2), need=f"{o} {w}", ok=bool(v >= w if o == ">=" else v <= w)) for a, v, o, w in T]; print(); [print("PASS" if q["ok"] else "FAIL", q["test"], q["value"], "need", q["need"]) for q in out["tests"]]
    print(f'\n{sum(q["ok"] for q in out["tests"])} of {len(T)} pass, {time.time() - t0:.0f} s'); json.dump(out, open("tests.json", "w"), indent=1)
