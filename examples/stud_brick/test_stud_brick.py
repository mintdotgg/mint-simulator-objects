"""python test_stud_brick.py: what the brick does in MuJoCo. Prints PASS or FAIL with value, unit and need, writes tests.json and curves.json, exits 1 on a failure. About a minute on three cores."""
import json, math, sys, time, numpy as np, mujoco as mj, stud_brick as sb, grasp as gr
from multiprocessing import Pool
R = []; CURVES = {}; H16 = sb.SIZE[16]["H"]
BENCH = 'solref="0.002 1" solimp="0.999 0.9999 0.0001"'


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok)))
def note(n, v, u=""): R.append(dict(measured=n, value=v, unit=u))


class Pair:
    """Two bricks on a test bench. The lower one is clamped by a weld to the world; the clamp belongs to the bench, not to the brick. head: the upper one hangs in a crosshead (a weld to a body that is moved)."""
    def __init__(s, size=16, gap=0.0, head=False, opt=None, shift=0.0, **k):
        b = sb.Brick(size, **k); s.H = sb.SIZE[size]["H"]; s.N = b.N; eq = f'<equality><weld body1="a" {BENCH}/>' + (f'<weld name="head" body1="b" body2="head" {BENCH}/>' if head else "") + "</equality>"
        s.m = mj.MjModel.from_xml_string(sb.world(b, lambda: b.body("a") + b.body("b", (shift, 0, s.H + gap)) + f'<body name="head" mocap="true" pos="{shift/1000} 0 {(s.H + gap)/1000:.6g}"/>', after=eq, opt=opt, gravity=False)); s.d = mj.MjData(s.m); mj.mj_forward(s.m, s.d)
        s.b = s.m.body("b").id; j = s.m.joint("b"); s.q, s.v = j.qposadr[0], j.dofadr[0]; s.e = s.m.equality("head").id if head else -1; s.x0 = s.d.qpos[s.q]
    z = lambda s: s.d.qpos[s.q + 2]*1000 - s.H
    tilt = lambda s: math.degrees(math.acos(min(1, s.d.xmat[s.b][8])))

    def run(s, t):
        for _ in range(int(round(t/s.m.opt.timestep))): mj.mj_step(s.m, s.d)

    def crosshead(s, to, speed, rec=None):
        """Moves the crosshead to a height over seated (mm) at a speed (mm/s); returns the largest pull and the largest push, N, through a 2 ms filter as a gauge would."""
        z0 = s.d.mocap_pos[0][2]*1000 - s.H; T = abs(to - z0)/speed; t0 = s.d.time; hi = lo = f = 0.0; a = min(1, s.m.opt.timestep/0.002)
        while s.d.time - t0 < T:
            s.d.mocap_pos[0][2] = (s.H + z0 + (to - z0)*(s.d.time - t0)/T)/1000; mj.mj_step(s.m, s.d); r = np.where((s.d.efc_type == 0) & (s.d.efc_id == s.e))[0]; f += a*(s.d.efc_force[r[2]] - f); hi, lo = max(hi, f), min(lo, f)
            if rec is not None: rec.append((round(s.z(), 4), round(float(f), 3)))
        return hi, -lo

    def load(s, F, t, axis=2, low=False):
        """A steady force, N, at the middle of the brick or (low) at the height of its lower edge. Stops when the brick is off."""
        w = s.d.xfrc_applied[s.b]; w[axis] = F; h = s.m.body_ipos[s.b][2] if low else 0.0
        if low: w[3 if axis == 1 else 4] = F*h*(1 if axis == 1 else -1)
        for _ in range(int(t/s.m.opt.timestep)):
            mj.mj_step(s.m, s.d)
            if abs(s.z()) > 6 or s.tilt() > 30: break
        return s.z()

    def press(s, dx=0.0, dy=0.0, tilt=(0.0, 0.0), speed=10.0, top=40.0):
        """A robot wrist, soft sideways (1 N/mm), in tilt (0.1 N m/rad) and downwards (5 N/mm), goes down at 10 mm/s and aims dx, dy (mm) and a tilt (rad) beside the right place. Returns the largest push until the brick is seated, or None at 40 N."""
        dt = s.m.opt.timestep; m = s.m.body_mass[s.b]; k, kz, kr = 1000.0, 5000.0, 0.1; I = 5e-6; F = most = 0.0; zt = s.d.qpos[s.q + 2]
        while F < top:
            zt -= speed/1000*dt; w = s.d.xfrc_applied[s.b]; q = s.d.qpos[s.q:s.q + 7]; v = s.d.qvel[s.v:s.v + 6]; w[:2] = k*(np.array([s.x0 + dx/1000, dy/1000]) - q[:2]) - 2*math.sqrt(k*m)*v[:2]; F = kz*(q[2] - zt) + 2*math.sqrt(kz*m)*(v[2] + speed/1000); w[2] = -F; most = max(most, F)
            e = 2*np.sign(q[3])*q[4:7] - np.array([tilt[0], tilt[1], 0]); w[3:] = s.d.xmat[s.b].reshape(3, 3)@(-kr*e - 2*math.sqrt(kr*I)*v[3:]); mj.mj_step(s.m, s.d)
            if s.z() < 0.05 and s.tilt() < 0.3: return most
        return None


def drop(size=16, shape="true", seed=0, speed=1.0, onto=False, opt=None):
    """One brick in a random turn hits the table (or a brick lying there) at 1 m/s. Returns the deepest contact and the height of its middle at the end, mm."""
    b = sb.Brick(size, shape=shape); r = np.random.default_rng(seed); q = r.normal(size=4); q /= np.linalg.norm(q); s = sb.SIZE[size]; h = s["L"]*0.62 + (s["H"] + s["SH"] if onto else 0)
    m = mj.MjModel.from_xml_string(sb.world(b, lambda: (b.body("a") if onto else "") + b.body("b", (r.uniform(-8, 8), r.uniform(-4, 4), h)), opt=opt)); d = mj.MjData(m); j = m.joint("b"); d.qpos[j.qposadr[0] + 3:j.qposadr[0] + 7] = q; d.qvel[j.dofadr[0] + 2] = -speed; deep = 0.0
    for _ in range(int(1.2/m.opt.timestep)):
        mj.mj_step(m, d)
        for i in range(d.ncon):
            n = [m.geom(int(x)).name for x in d.contact[i].geom]
            if not any("rib" in x or "tube" in x for x in n): deep = max(deep, -d.contact[i].dist*1000)
    return deep, float(d.xipos[m.body("b").id][2]*1000), float(np.abs(d.qvel[j.dofadr[0]:j.dofadr[0] + 3]).max()*1000)


def fingertip(opt=None, force=30.0, speed=0.5, y=0.0):
    """A fingertip (25 x 3 mm) comes down on the brick at 0.5 m/s and pushes with 30 N. How deep does it sink into the 1.6 mm roof?"""
    b = sb.Brick(16); tip = f'<body name="tip" pos="0 {y/1000} {(H16 + 8)/1000}"><inertial mass="0.3" pos="0 0 0.02" diaginertia="1e-4 1e-4 1e-4"/><joint name="tip" type="slide" axis="0 0 -1"/><geom name="tip" type="box" size="0.0125 0.0015 0.02" pos="0 0 0.02" material="pad" friction="0.6 0.0001 0.00001" solref="0.002 1" solimp="0.99 0.999 0.0001"/></body>'
    m = mj.MjModel.from_xml_string(sb.world(b, lambda: b.body("a") + tip, opt=opt)); d = mj.MjData(m); d.qvel[m.joint("tip").dofadr[0]] = speed; deep = 0.0
    for _ in range(int(0.4/m.opt.timestep)): d.qfrc_applied[m.joint("tip").dofadr[0]] = force; mj.mj_step(m, d); deep = max([deep] + [-d.contact[i].dist*1000 for i in range(d.ncon) if "tip" in [m.geom(int(x)).name for x in d.contact[i].geom]])
    return deep


def speed(n, shape="true", tubes="ring", opt=None, wall=2.0):
    """n bricks in a heap in a bin (1: on the table): steps a second on one core after they have come to rest."""
    b = sb.Brick(16, shape=shape, tubes=tubes); r = np.random.default_rng(1); B = "" if n == 1 else "".join(f'<geom type="box" size="{sx} {sy} 0.06" pos="{x} {y} 0.06" material="floor" solref="0.002 1"/>' for sx, sy, x, y in ((0.13, 0.005, 0, 0.095), (0.13, 0.005, 0, -0.095), (0.005, 0.09, 0.125, 0), (0.005, 0.09, -0.125, 0)))
    x = sb.world(b, lambda: "\n".join(b.body(f"q{i}", ((i % 3 - 1)*74 if n > 1 else 0, ((i//3) % 4 - 1.5)*42 if n > 1 else 0, 3 + 32*(i//12) if n > 1 else 0), (r.uniform(-.05, .05), r.uniform(-.05, .05), r.uniform(-.12, .12)) if n > 1 else (0, 0, 0)) for i in range(n)), extra=B, opt=opt).replace("<worldbody>", '<worldbody>', 1).replace("<option", '<size memory="600M"/>\n  <option', 1)
    m = mj.MjModel.from_xml_string(x); d = mj.MjData(m); t = time.time()
    while d.time < 0.6 and time.time() - t < 25: mj.mj_step(m, d)
    k = 0; t = time.time()
    while time.time() - t < wall: mj.mj_step(m, d); k += 1
    return round(k/(time.time() - t)), int(d.ncon), round(float(d.time), 2)


# ---- three groups that do not need each other -------------------------------------------------------------------------------------------------------------
def group_clutch(_=0):
    s = Pair(); s.m.opt.gravity[2] = -9.81; s.run(1.0); check("two bricks at rest on the table: the upper one is seated", s.z(), abs(s.z()) < 0.02 and s.tilt() < 0.02, "mm from 19.2", "< 0.02, tilt < 0.02 deg")
    for size, tol in ((16, 0.12), (8, 0.12)):
        s = Pair(size, head=True); s.run(0.05); up = []; F, _x = s.crosshead(sb.SIZE[size]["SH"] + 0.6, 2.0, up); check(f"{size} mm brick: pull-off force, asked {s.N:g} N", F, abs(F/s.N - 1) < tol, "N", f"within {tol:.0%}")
        s = Pair(size, sb.SIZE[size]["SH"] + 0.6, True); dn = []; _x, P = s.crosshead(0.05, 10.0, dn); check(f"{size} mm brick: press-on force at 10 mm/s", P, F < P < 2.2*F, "N", "between 1 and 2.2 times the pull-off"); CURVES[str(size)] = dict(on=dn[::8], off=up[::10])
    out = []
    for N in (6.0, 12.0, 18.0): s = Pair(head=True, clutch_N=N); s.run(0.05); out.append(s.crosshead(1.5, 2.0)[0]/N)
    check("asked for 6, 12 and 18 N (the range on real bricks): worst ratio measured/asked", max(out, key=lambda x: abs(x - 1)), all(abs(x - 1) < 0.12 for x in out), "", "0.88 to 1.12")
    T = []
    for q in (1.2, 0.6, 0.3, 0.15): s = Pair(head=True, ramp=q); s.run(0.05); F = s.crosshead(1.5, 2.0)[0]; s = Pair(gap=5.2, head=True, ramp=q); T.append(dict(ramp_mm=q, press_on_N=round(float(s.crosshead(0.05, 10.0)[1]), 1), pull_off_N=round(float(F), 1)))
    note("press-on force set by the ramp, 10 N of pull-off asked", T); check("the ramp sets the press-on force: steepest over gentlest, pull-off within 12 %", T[-1]["press_on_N"]/T[0]["press_on_N"], T[-1]["press_on_N"] > 1.2*T[0]["press_on_N"] and all(abs(x["pull_off_N"]/10 - 1) < 0.12 for x in T), "times", "> 1.2")
    s = Pair(); z = s.load(0.9*s.N, 1.0); check("holds 0.9 of the asked force for a second", z, z < 0.15, "mm up", "< 0.15"); s = Pair(); z = s.load(1.15*s.N, 0.5); check("lets go at 1.15 of it", z, z > 5, "mm up", "> 5")
    s = Pair(); s.load(0.5*s.N, 0.5); z0 = s.z(); s.run(1.0); check("creep under half the force", s.z() - z0, abs(s.z() - z0) < 0.05, "mm in a second", "< 0.05")
    s = Pair(shift=32.0, head=True); s.run(0.05); F = s.crosshead(1.5, 2.0)[0]; check("offset by two studs, four of eight hold: share of the full force", F/s.N, 0.4 < F/s.N < 0.6, "", "0.4 to 0.6")
    f = []
    for k in range(5): r = np.random.default_rng(k); s = Pair(gap=5.4); f.append(s.press(*r.uniform(-0.4, 0.4, 2), np.radians(r.uniform(-1, 1, 2))))
    check("a soft wrist, up to 0.4 mm and 1 degree off, five seeds: largest force to seat it", max((x or 99) for x in f), all(f), "N", "seated every time below 40")
    s = Pair(gap=5.4); F = s.press(3.0, 0.0); check("the wrong place, 3 mm off: it does not go on", s.z(), F is None, "mm above seated", "not seated at 40 N")
    for ax, n in ((0, "along"), (1, "across")):
        s = Pair(); z = s.load(20.0, 0.5, ax, True); e = abs(s.d.qpos[s.q + ax]*1000); check(f"pushed {n} the brick with 20 N at its lower edge: it stays on", e, e < 0.3 and abs(z) < 0.3, "mm moved", "< 0.3")
        s = Pair(); z = s.load(8.0, 0.5, ax); e = abs(s.d.qpos[s.q + ax]*1000); check(f"pushed {n} the brick with 8 N at half height: it stays on", e, e < 0.3 and abs(z) < 0.3, "mm moved", "< 0.3")
    F = 8.0
    while F < 40 and (lambda q: abs(q.load(F, 0.3, 1)) < 1 and q.tilt() < 3)(Pair()): F += 1.0
    note("pushed across at half height, it tips off at (a lever: 10 N of clutch cannot hold more)", F, "N"); return R, CURVES


def group_body(_=0):
    b = sb.Brick(16); m = mj.MjModel.from_xml_string(sb.world(b, lambda: b.body("a", (0, 0, 2)))); d = mj.MjData(m); [mj.mj_step(m, d) for _ in range(1500)]; t = math.degrees(math.acos(min(1, d.xmat[m.body("a").id][8]))); check("one brick set down: it lies level", d.qpos[2]*1000, abs(d.qpos[2]) < 2e-5 and t < 0.02, "mm over the table", "< 0.02, tilt < 0.02 deg")
    m = mj.MjModel.from_xml_string(sb.pair(16, n=4)); d = mj.MjData(m); [mj.mj_step(m, d) for _ in range(6000)]; q = m.joint("d").qposadr[0]; e = 1000*np.abs(d.qpos[q:q + 3] - [0, 0, 3*H16/1000]).max(); check("a tower of four stands for 3 s: the top brick has moved", e, e < 0.05, "mm", "< 0.05")
    B = m.body("d").id
    z = [m.joint(n).qposadr[0] + 2 for n in "abcd"]; k = 0
    while d.qpos[z[0]] < 0.02 and k < 4000: d.xfrc_applied[B][2] = 1.3*9.81*4*m.body_mass[B]*min(1, k/500); mj.mj_step(m, d); k += 1
    u = d.qpos[z]*1000; check("lifted by its top brick: the three below come along", u[0], u[0] > 19 and np.ptp(np.diff(u)) < 0.1, "mm over the table", "20, all four still together")
    for sh in ("box", "hull"):
        b = sb.Brick(16, shape=sh); m = mj.MjModel.from_xml_string(sb.world(b, lambda: b.body("a") + b.body("b", (0, 0, 24)))); d = mj.MjData(m); [mj.mj_step(m, d) for _ in range(1200)]; note(f"for comparison, collision shape one {sh}: the second brick comes to rest at", round(float(d.qpos[9]*1000), 2), "mm (a real one: 19.2)")
    D = [drop(seed=k) for k in range(8)]; check("dropped at 1 m/s in eight random turns: deepest contact", max(x[0] for x in D), max(x[0] for x in D) < 0.75 and min(x[1] for x in D) > 5, "mm", "< 0.75, half the thinnest wall; none went through")
    D = [drop(seed=k, onto=True) for k in range(8)]; check("dropped at 1 m/s on another brick, eight turns: deepest contact", max(x[0] for x in D), max(x[0] for x in D) < 0.75 and min(x[1] for x in D) > 5, "mm", "< 0.75, half the thinnest wall")
    f = [fingertip(y=y) for y in (0.0, 8.0, 14.6)]; check("fingertip at 0.5 m/s, then 30 N, on roof, studs and wall: it sinks in", max(f), max(f) < 0.75, "mm", "< 0.75, half the roof")
    m8 = sb.volume(8)*sb.RHO/1000; check("8 mm brick: volume times density of ABS against the published mass", m8/2.16, 0.92 < m8/2.16 < 1.08, "", "0.92 to 1.08 (2.16 g)")
    return R, CURVES


def group_step(_=0):
    """What a longer step costs. solref follows the step (twice the step is the stiffest that MuJoCo allows)."""
    T = []
    for dt in (0.00025, 0.0005, 0.001, 0.002):
        o = dict(timestep=dt); k = dict(solref=f"{2*dt:g} 1"); keep = dict(sb.P0); sb.P0.update(k); s = Pair(head=True, opt=o); s.run(0.05); F = s.crosshead(1.5, 2.0)[0]; T.append(dict(step_ms=dt*1000, pull_off_N=round(float(F), 1), sinks_in_at_1_m_per_s_mm=round(max(drop(seed=i, onto=j, opt=o)[0] for i in range(4) for j in (False, True)), 2))); sb.P0.update(keep)
    note("step time: clutch force (10 N asked) and how deep a brick dropped at 1 m/s sinks in (walls 1.5 mm)", T); return R, CURVES


def group_grasp(_=0):
    J = [(s, p, h, 0.45, k) for s in ("box", "true") for p in ("stiff", "sprung") for h in ("sides", "studs") for k in range(40)]; A = [gr.run(*j) for j in J]; med = lambda s, p, h, k, a, b: float(np.median([x[k] for x in A if (x["shape"], x["pad"], x["grasp"]) == (s, p, h) and a <= x["seed"] < b]))
    for a, b in ((0, 20), (20, 40)):
        w = f"seeds {a} to {b - 1}, friction 0.45: "; c = lambda s, p, k="pull": med(s, p, "studs", k, a, b)/med(s, p, "sides", k, a, b)
        check(w + "one box, soft pads: pull of the stud pinch over the side grasp", c("box", "sprung"), abs(c("box", "sprung") - 1) < 0.05, "", "1.0: the box cannot tell them apart"); check(w + "true shape, soft pads: the same", c("true", "sprung"), c("true", "sprung") < 0.4, "", "< 0.4: the stud pinch is weak (pads give 12.9 mm)")
        check(w + "true shape, stiff pads: the same", c("true", "stiff"), abs(c("true", "stiff") - 1) < 0.1, "", "1.0: studs alone do not change the pull"); check(w + "true shape, stiff pads: twist about the vertical, studs over sides", c("true", "stiff", "twist_z"), c("true", "stiff", "twist_z") < 0.8, "", "< 0.8")
    p = lambda s, h, t, k: gr.run(s, "sprung", h, 0.45, k, t)["pull"]; T = [dict(pad_travel_mm=t, box=round(float(np.median([p("box", "studs", t, k) for k in range(8)])), 1), true=round(float(np.median([p("true", "studs", t, k) for k in range(8)])), 1)) for t in (6.0, 8.0, 10.9, 12.0, 12.5, 12.9, 14.0, 15.5)]
    note("pull of the stud pinch, N, friction 0.45, by pad travel; the switch is at 12.7 mm, half the width over the studs", T); q = {x["pad_travel_mm"]: x for x in T}
    check("true shape: pads that give 12.5 mm against 12.9 mm, pull of the stud pinch", q[12.5]["true"]/q[12.9]["true"], q[12.5]["true"]/q[12.9]["true"] > 2.5, "times", "> 2.5: it is a switch, not a slope")
    K = []
    for k in (0.1, 0.2, 0.4, 0.8, 1.4): gr.PAD_K = k; K.append(dict(pad_spring_N_per_mm=k, box=round(float(np.median([gr.run("box", "sprung", "studs", 0.45, i)["pull"] for i in range(6)])), 1), true=round(float(np.median([gr.run("true", "sprung", "studs", 0.45, i)["pull"] for i in range(6)])), 1)))
    note("pull of the stud pinch, N, friction 0.45, by pad spring", K); return R, CURVES


SPEED = [(n, a, k) for n, a in (("one box", ("box", "ring")), ("one hull", ("hull", "ring")), ("true, 51 pieces", ("true", "ring")), ("true, tubes solid, 30 pieces", ("true", "solid"))) for k in (1, 50)]


def speed_job(j): v = speed(j[2], *j[1]); return dict(shape=j[0], bricks=j[2], steps_per_s=v[0], contacts=v[1], settled_s=v[2])


def group(g): R.clear(); CURVES.clear(); g(); return list(R), dict(CURVES)


if __name__ == "__main__":
    t = time.time()
    with Pool(3) as P:
        out = P.map(group, [group_clutch, group_body, group_grasp, group_step], chunksize=1); A = [r for o in out for r in o[0]]; [CURVES.update(o[1]) for o in out]
        if "--no-speed" not in sys.argv: A.append(dict(measured="steps a second on one core, 0.5 ms steps", value=P.map(speed_job, SPEED, chunksize=1), unit=""))
    for r in A: print(("PASS" if r["ok"] else "FAIL") + f" {r['test']} | {r['value']} {r['unit']} | need {r['need']}" if "test" in r else f"MEASURED {r['measured']}: {json.dumps(r['value'])} {r['unit']}", flush=True)
    n = [r["ok"] for r in A if "test" in r]; print(f"{sum(n)}/{len(n)} passed in {time.time() - t:.0f} s"); json.dump(dict(mujoco=mj.__version__, results=A), open("tests.json", "w"), indent=1); json.dump(CURVES, open("curves.json", "w")); sys.exit(not all(n))
