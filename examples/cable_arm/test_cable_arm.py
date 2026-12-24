"""python test_cable_arm.py: does the arm behave, can the task be done, and does the check tell right from wrong? Simulated in MuJoCo. CC0 1.0 (public domain).

Every line is PASS or FAIL with its value, unit and need. Writes tests.json (all results) and curves.json (for the picture). Exit code 1 if anything fails.
The parts are independent and run side by side on two processor cores, about 40 seconds in all; python test_cable_arm.py clips runs one part.
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np, mujoco as mj
import cable_arm as ca, success as su, endings as en
from rig import Rig, push_on, pull, press_tab, HOME

STATED_HOLD = ca.HOLD_N                                    # N, one clip. Tested at twice this
FAST = 0.0004                                              # s, time step of the long runs; forces are read at 0.0002


def T(name, value, unit, ok, need): return dict(test=name, value=round(float(value), 3), unit=unit, need=need, ok=bool(ok))


def sizes():
    """The sizes printed in the task, measured on the finished MuJoCo file."""
    m = mj.MjModel.from_xml_string(ca.mjcf()); d = mj.MjData(m); mj.mj_forward(m, d); R = []
    def box(keep):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for i in range(m.ngeom):
            if not keep(m.geom(i).name): continue
            k = m.geom_dataid[i]; V = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] if k >= 0 else np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])*m.geom_size[i]; W_ = d.geom_xpos[i] + V@d.geom_xmat[i].reshape(3, 3).T; lo, hi = np.minimum(lo, W_.min(0)), np.maximum(hi, W_.max(0))
        return (hi - lo)*1e3, lo*1e3, hi*1e3
    G = lambda *n: (lambda s: s in n); W = {"server, width": (box(G("server_case"))[0][1], 434.4), "server, height": (box(G("server_case"))[0][2], 43), "inner basket, length": (box(lambda s: s.startswith("inner_basket_hit"))[0][1], 372), "outer basket, length": (box(lambda s: s.startswith("outer_basket_hit"))[0][1], 399),
        "baskets, width": (box(lambda s: s.startswith("outer_basket_hit"))[0][0], 45), "baskets, height": (box(lambda s: s.startswith("inner_basket_hit"))[0][2], 40), "stop bracket, length": (box(G("stop_bracket_plate"))[0][1], 43), "stop bracket, thickness": (box(G("stop_bracket_plate"))[0][0], 6), "stop bracket, height": (box(G("stop_bracket_plate"))[0][2], 36),
        "inner tab, stop face at x": (box(G("server_inner_tab"))[2][0], 437), "outer tab, stop face at x": (box(G("rack_outer_tab"))[2][0], 387), "tabs, top face above the bench": (box(G("rack_outer_tab"))[2][2], 90), "tab, length": (box(G("rack_outer_tab", "rack_outer_tab_end"))[0][0], 30), "support bar, top above the bench": (box(G("bar_long"))[2][2], 57)}
    worst = max(W, key=lambda k: abs(W[k][0] - W[k][1])); R.append(T(f"{len(W)} sizes printed in the task, largest difference ({worst})", abs(W[worst][0] - W[worst][1]), "mm", all(abs(a - b) < 0.05 for a, b in W.values()), "< 0.05"))
    k = mj.MjModel.from_xml_string(ca.mjcf(ca.keyframes(timestep=FAST))); e = mj.MjData(k); V = []
    for i in range(3): mj.mj_resetDataKeyframe(k, e, i); mj.mj_forward(k, e); V.append(su.score(su.from_mujoco(k, e)))
    R.append(T("keyframes of the file, start / task / finished: score of finished", V[2], "", V == [0, 0, 1], "1, the other two 0")); kg = sum(m.body(n).mass[0] for n in su.ARM); return R + [T("mass of the whole arm", kg, "kg", abs(kg - 1.10) < 0.005, "1.10, as a real 1U arm (HPE P26489-B21, 2.43 lb)")]


def clips(side):
    R = []; s, C, (v, bad) = push_on(side); n = f"{side} clip: "; way = C[(C[:, 0] > 0.6) & (C[:, 0] < 33)]; F = way[:, 1].max(); R.append(T(n + "push until it snaps on", F, "N", 15 <= F <= 30, "15 to 30 (30 is the most a maker allows for pushing on its edge clips)"))
    R.append(T(n + "home after the snap, front to stop face", v["front_mm"], "mm", not bad and v["front_mm"] < 0.15, "< 0.15, catch down")); a = pull(s, side, (-STATED_HOLD, 0, 0)); R.append(T(n + f"pulled with the stated {STATED_HOLD:.0f} N: it gives", a, "mm", a < 0.6, "< 0.6 (the play is 0.4)"))
    a = pull(s, side, (-2*STATED_HOLD, 0, 0)); R.append(T(n + f"pulled with twice that, {2*STATED_HOLD:.0f} N: it gives", a, "mm", a < 0.6, "< 0.6")); a = pull(s, side, (-64*STATED_HOLD/50, -77*STATED_HOLD/50, 0)); R.append(T(n + f"{2*STATED_HOLD:.0f} N at 50 degrees, as the arm pulls when the server is out: it gives", a, "mm", a < 0.6 and not s.clip(side)[1], "< 0.6, still latched"))
    need = next(F for F in np.arange(6, 30, 1.0) if press_tab(s, side, F, sec=0.12) > ca.TOOTH_H + 0.05); R.append(T(n + "press on its finger tab that frees the catch", need, "N", need <= 20, "<= 20, one fingertip"))
    q = Rig(dict(open_deg=15.0 if side == "inner" else 0.0, stop_deg=90.0)); body, piv, stop, y = HOME[side]; n_ = int(0.7/q.dt)
    for i in range(n_):                                                                              # a hand carries the arm, a finger presses the tab, the other hand pulls with 10 N
        if side == "inner": q.carry(77.5)
        q.force(side + "_catch", np.array([0, 0, -(need + 2)*min(1, 5*i/n_)]), (stop - 41, y, ca.TAB_TOP + 10)); q.force(body, np.array([-10.0 if i > n_/3 else 0, 0, 0]), (*piv, 80)); q.step()
        if i % 100 == 0 and q.clip(side)[0]["front_mm"] > 32: break
    f = q.clip(side)[0]["front_mm"]; R.append(T(n + "finger tab pressed and pulled with 10 N: it comes off", f, "mm off", f > 30, "> 30, off the tab"))
    s, _, _ = push_on(side, stop_short=2.0, timestep=FAST); f = pull(s, side, (-10, 0, 0), 0.8); R.append(T(n + "pushed on but stopped 2 mm short: a 10 N pull takes it off", f, "mm off", f > 10, "> 10, it was not latched"))
    if side == "inner":
        for dy, dz in ((1.0, 0), (-1.0, 0), (0, 1.0), (0, -1.0)): s, _, (v, bad) = push_on(side, off_y=dy, off_z=dz, timestep=FAST); R.append(T(n + f"hand {dy:+.1f} mm to the side, {dz:+.1f} mm in height: it still snaps on, front", v["front_mm"], "mm", not bad, "latched"))
    return dict(tests=R, curve={side: [[round(float(a), 2), round(float(b), 1)] for a, b in C[::3]]})


def drag():
    """Turns each hinge with a steady torque just under and just over its set drag."""
    R = []; D = ca.P0["hinge_drag"]
    for joint, what in (("outer_basket", "elbow"), ("inner_clip", "inner clip's hinge"), ("outer_clip", "outer clip's hinge")):
        W = []
        for f in (0.95, 1.05):
            s = Rig(dict(elbow_xy=(150.0, -205.0), z=200.0, open_deg=40.0), settle=0.0, timestep=FAST); q0 = s.q(joint)
            for _ in range(int(1.0/s.dt)): s.d.xfrc_applied[:] = 0; s.d.qvel[s.m.joint("arm").dofadr[0]:][:6] = 0; s.d.qfrc_applied[s.m.joint(joint).dofadr[0]] = f*D; mj.mj_step(s.m, s.d)
            W.append(math.degrees(abs(s.q(joint) - q0)))
        R.append(T(f"drag of the {what}: turned with 95 % of {D:g} N m it moves", W[0], "degrees in 1 s", W[0] < 0.5, "< 0.5, it stays")); R.append(T(f"drag of the {what}: turned with 105 % it moves", W[1], "degrees in 1 s", W[1] > 3, "> 3, it turns"))
    return dict(tests=R)


def bar_and_stop():
    R = []; s = Rig(dict(bar_deg=6.0), timestep=FAST); at = (328, -200, 54.5); F = top = 0.0; n = int(1.6/s.dt); x0 = s.at("bar", at)[0]
    for i in range(n): w = x0 + min(1, i/(0.8*n))*48; f = float(np.clip(6*(w - s.at("bar", at)[0]) - 60*s.moving("bar", at)[0], -80, 80)); F += 0.03*(f - F); e = ca.BAR_X[1] - s.at("bar", (ca.BAR_X[1], -220, 57))[0]; top = max(top, F) if e > 0.6 else top; s.force("bar", np.array([f, 0, 0]), at); s.step()
    b = su.steps(s.S())["bar_locked"]; R.append(T("support bar: push that swings it in and locks it", top, "N", 2 < top < 25, "2 to 25")); R.append(T("support bar: its plunger has jumped up, mm below the top", b["value"]["plunger_mm"], "mm", b["ok"], "< 1"))
    for _ in range(int(0.5/s.dt)): s.force("bar", np.array([-100.0, 0, 0]), (405, -205, 57)); s.step()
    e = su.steps(s.S())["bar_locked"]["value"]["bar_mm"]; R.append(T("support bar: pulled back with 100 N at its end, it gives", e, "mm", e < 1.0, "< 1"))
    for i in range(int(0.8/s.dt)): s.force("plunger", np.array([0, 0, -12.0]), (360, -231, 46)); s.force("bar", np.array([-5.0 if i*s.dt > 0.2 else 0, 0, 0]), (405, -205, 57)); s.step()
    e = ca.BAR_X[1] - s.at("bar", (ca.BAR_X[1], -220, 57))[0]; R.append(T("support bar: 12 N on its yellow tab and a 5 N pull open it", e, "mm", e > 30, "> 30"))
    s = Rig({}, timestep=FAST); end = (336, -179, 78); p = s.at("stop_bracket", end)
    for _ in range(int(0.5/s.dt)): s.force("stop_bracket", np.array([-20.0, 0, 0]), end); s.step()
    a = np.linalg.norm(s.at("stop_bracket", end) - p); R.append(T("stop bracket: pushed open with 20 N at its end without pressing it down, it gives", a, "mm", a < 3, "< 3, it holds"))
    need = 0
    for F in np.arange(3, 20, 0.5):
        for _ in range(int(0.06/s.dt)): s.force("stop_bracket", np.array([0, 0, -F]), (336, -200, 96)); s.step()
        if s.q("stop_slide") < -0.00285: need = F; break
    R.append(T("stop bracket: press that frees it", need, "N", 0 < need <= 12, "<= 12"))
    for i in range(int(0.9/s.dt)): r = s.at("stop_bracket", (336, -185, 78)) - s.at("stop_bracket", (336, -220, 78)); u = np.array([-r[1], r[0], 0])/np.linalg.norm(r[:2]); s.force("stop_bracket", np.array([0, 0, -(need + 1.5) if i*s.dt < 0.5 else 0]) + 2.0*u, (336, -185, 78)); s.step()
    s.run(0.2); a = math.degrees(s.q("stop_bracket")); k = -s.q("stop_slide")*1e3; R.append(T("stop bracket: pressed and turned with 2 N, it opens and springs up again at", a, "degrees", 88 < a < 92 and k < 0.6, "88 to 92, key up"))
    for _ in range(int(0.5/s.dt)): r = s.at("stop_bracket", (336, -185, 78)) - s.at("stop_bracket", (336, -220, 78)); u = np.array([r[1], -r[0], 0])/np.linalg.norm(r[:2]); s.force("stop_bracket", 15.0*u, (336, -185, 78)); s.step()
    a = math.degrees(s.q("stop_bracket")); R.append(T("stop bracket: open, pushed with 15 N without pressing, it stays at", a, "degrees", a > 86, "> 86")); return dict(tests=R)


def slide():
    """The server goes out 600 mm and back. Also looks at the pairs the solver does not test, because they are joined: do their shapes cut into each other anywhere on the way?"""
    s = Rig({}, settle=0.6); log = []; r = su.slide_test(s.m, s.d, log=log); R = [T("server pulled out by, the arm follows", r["out_mm"], "mm", r["ok"], ">= 595, both clips on"), T("server pushed back to", r["back_mm"], "mm", r["ok"] and r["back_mm"] < 3, "< 3, and all steps still count as done"), T("largest pull on the way out", r["pull_N"], "N", r["pull_N"] < 30, "< 30 (15 kg of server, 6 N of rail drag, the arm)"),
        T("deepest overlap of touching parts on the way", r["overlap_mm"], "mm", r["overlap_mm"] < 0.5, "< 0.5"), T("least room left to a hinge's stop", r["room_deg"], "degrees", r["room_deg"] > 0.5, "> 0.5")]
    m, d = s.m, mj.MjData(s.m); worst = 0.0; f = np.zeros(6); hit = lambda b: [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == b and m.geom_contype[i]]; J = []
    for x in np.linspace(0, 600, 25):
        E, yi, yo = en.triangle(np.array(ca.INNER_PIVOT) + [x, 0], np.array(ca.OUTER_PIVOT)); ca.put(m, d, elbow_xy=E, yaw=yi, open_deg=yo - yi, server=x, inner_clip=math.radians(-yi), outer_clip=math.radians(-yo)); J.append((x, yo - yi, -yi, -yo))
        for a, b in (("inner_basket", "outer_basket"), ("inner_basket", "inner_clip"), ("outer_basket", "outer_clip"), ("inner_basket", "inner_catch"), ("outer_basket", "outer_catch"), ("outer_basket", "rack"), ("inner_basket", "server"), ("inner_clip", "outer_basket"), ("outer_clip", "inner_basket")):
            for i in hit(a):
                for k in hit(b): worst = max(worst, -mj.mj_geomDistance(m, d, i, k, 0.002, f)*1e3)
    R.append(T("deepest overlap of joined parts, 25 places on the way", worst, "mm", worst < 0.5, "< 0.5")); R.append(T("elbow opens to, with the server 600 mm out", J[-1][1], "degrees", J[-1][1] < 165, "< 165 (its stop is at 170)"))
    return dict(tests=R, slide=[[round(a, 3), round(b, 1), round(c, 2)] for a, b, c in log[::25]])


def trial(seed):
    """One scripted run with two grippers, and what follows: the server slides."""
    import scripted_run as sr
    r = sr.Run(seed, timestep=FAST); res = r.everything(); sl = su.slide_test(r.m, r.d, seconds=1.6) if res[0] == 1 else dict(ok=False, why=[res[1]]); return dict(seed=seed, score=res[0], sec=round(r.d.time, 1), slide=sl["ok"], why=su.why(su.from_mujoco(r.m, r.d)), log=[[t, round(c, 2), [k for k, v in o.items() if v]] for t, c, o in r.log[::2]] if seed is None else None)


RANGES = [("hinge drag 0.02 N m", dict(hinge_drag=0.02)), ("hinge drag 0.25 N m", dict(hinge_drag=0.25)), ("clip friction 0.10", dict(clip_mu=0.10)), ("clip friction 0.30", dict(clip_mu=0.30)), ("the arm at 0.85 kg, the task's own estimate", dict(arm_kg=0.85)), ("the task's own start, with the bar already in place", None)]


def ranges(i):
    """The same script, unchanged, at both ends of the ranges we call plausible, and from the start that the task publishes."""
    import scripted_run as sr
    n, p = RANGES[i]; r = sr.Run(None, timestep=FAST, **({} if p is None else p), start=dict(bar_deg=0.0) if p is None else None)
    if p is not None: r.bar()
    r.stop_open(); r.pick(); r.inner(); r.outer(); r.stop_shut(); r.park(); v = r.trial.result(); return dict(tests=[T(f"scripted run with {n}: score", v[0], "", v[0] == 1, "1" if v[0] == 1 else "1; " + su.why(su.from_mujoco(r.m, r.d)))])


def wrong_order(_):
    """The same script, but the stop bracket is never opened: the arm must not go in."""
    import scripted_run as sr
    r = sr.Run(None, timestep=FAST); r.bar(); r.pick(); r.inner(); S = su.from_mujoco(r.m, r.d); f = su.clip_state(S, "inner")[0]["front_mm"]; return dict(tests=[T("stop bracket left shut: the inner clip stops short of home by", f, "mm", su.score(S) == 0, "not latched, score 0")])


def judge(name):
    s = en.make(name, timestep=FAST); r, reason, pub = en.judge(s); n = en.ENDINGS[name][0]; used = en.use(s, name)
    if name == "right": return dict(tests=[T("right ending: score", r, "", r == 1, "1")])
    return dict(tests=[T(f"wrong ending, {n}: score", r, "", r < 1, "< 1, refused")], ending=dict(name=name, text=n, score=round(r, 3), published_rules_alone=round(pub, 3), refused_for=reason, in_use=used))


def tiers(_):
    """The task's partial marks."""
    R = []
    for text, st, want in (("both clips on and on the bar, stop bracket open", dict(stop_deg=90.0), 2/3), ("only the inner clip on, outer arm 15 degrees open", dict(stop_deg=90.0, open_deg=15.0), 1/3), ("the task's published start", ca.TASK, 0.0)):
        s = Rig(st, timestep=FAST); v = su.score(s.S()); R.append(T(f"partial marks, {text}: score", v, "", abs(v - want) < 1e-9, f"{want:.2f}"))
    s = Rig(dict(elbow_xy=(-420.0, -205.0), z=20.0), settle=0.0, timestep=FAST); t = su.Trial()                       # over the edge of the bench, then set back as if nothing had happened
    for _ in range(12): t.add(s.d.time, s.S()); s.run(0.05)
    ca.put(s.m, s.d); s.run(0.5)
    for _ in range(25): t.add(s.d.time, s.S()); s.run(0.05)
    v, reason = t.result(); R.append(T("the arm fell off the bench on the way and was fitted afterwards: score", v, "", v == 0 and su.score(s.S()) == 1, "0 for the whole trial, as the task says")); return dict(tests=R)


def steps_of_time(dt):
    out = []
    for side in ("inner", "outer"): s, C, (v, bad) = push_on(side, back=16, timestep=dt); g = pull(s, side, (-2*STATED_HOLD, 0, 0), 0.3); out.append(not bad and g < 0.6)
    return dict(tests=[T(f"time step {dt*1e3:g} ms: both clips snap on and hold {2*STATED_HOLD:.0f} N", sum(out), "of 2", all(out), "2")])


def usd_file(_):
    try: from pxr import Usd, UsdPhysics
    except ImportError: return dict(tests=[], note="usd-core is not installed: the USD file was not checked")
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "a.usda"); ca.usd(p, start={}); st = Usd.Stage.Open(p); S = su.from_usd(st); m = mj.MjModel.from_xml_string(ca.mjcf()); d = mj.MjData(m); ca.put(m, d); Q = su.from_mujoco(m, d); gap = max(float(np.linalg.norm(S[n][0] - Q[n][0]))*1e3 for n in Q); kg = sum(UsdPhysics.MassAPI(q).GetMassAttr().Get() for q in st.Traverse() if q.GetName() in su.ARM and q.HasAPI(UsdPhysics.MassAPI)); os.remove(p)
    return dict(tests=[T("USD file: largest distance of a part from its place in the MuJoCo file", gap, "mm", gap < 0.01 and len(S) == len(Q), "< 0.01"), T("USD file: mass of the arm", kg, "kg", abs(kg - 1.10) < 0.005, "1.10")])


def call(j): t = time.time(); f, a = j; r = globals()[f](*a); r = r if isinstance(r, dict) else dict(tests=r); r["job"], r["s"] = (f, a), round(time.time() - t, 1); return r


JOBS = dict(sizes=[("sizes", ())], clips=[("clips", ("inner",)), ("clips", ("outer",))], drag=[("drag", ())], bar=[("bar_and_stop", ())], slide=[("slide", ())], usd=[("usd_file", (0,))], order=[("wrong_order", (0,))], endings=[("judge", (n,)) for n in en.ENDINGS if n != "hinge_end_beside_bar"], tiers=[("tiers", (0,))],
            steps=[("steps_of_time", (dt,)) for dt in (0.0005, 0.001)], ranges=[("ranges", (i,)) for i in range(len(RANGES))], runs=[("trial", (None,))] + [("trial", (i,)) for i in range(10)])

if __name__ == "__main__":
    t0 = time.time(); want = sys.argv[1:] or list(JOBS); jobs = [j for k in want for j in JOBS[k]]; order = sorted(range(len(jobs)), key=lambda i: jobs[i][0] not in ("clips", "slide", "trial", "ranges"))         # long ones first, so that the two processes end together
    with Pool(2) as pool: got = dict(zip(order, pool.imap(call, [jobs[i] for i in order]))); out = [got[i] for i in range(len(jobs))]
    R = [t for r in out for t in r.get("tests", [])]; runs = [r for r in out if r["job"][0] == "trial"]
    if runs:
        s = [r for r in runs if r["seed"] is not None]; good = [r for r in s if r["score"] == 1]; nom = next(r for r in runs if r["seed"] is None); R.append(T("scripted run, nominal parts: score", nom["score"], "", nom["score"] == 1 and nom["slide"], "1, and the server slides")); R.append(T("scripted run, time needed", nom["sec"], "s", nom["sec"] <= 60, "<= 60, the task's limit"))
        R.append(T("scripted run, ten seeds: finished with score 1", len(good), "of 10", len(good) >= 9, ">= 9")); R.append(T("of these, server out 600 mm and back afterwards", sum(r["slide"] for r in good), f"of {len(good)}", all(r["slide"] for r in good) and good, "all"))
        [print("    seed", r["seed"], "ended with", r["score"], r["why"]) for r in s if r["score"] < 1]
    for t in R: print("PASS" if t["ok"] else "FAIL", t["test"], "|", t["value"], t["unit"], "| need", t["need"])
    E = [r["ending"] for r in out if "ending" in r]; [print(f"    {e['name']}: refused for {e['refused_for']}; by the published rules alone {e['published_rules_alone']}; in use: {e['in_use']}") for e in E]; [print("    note:", r["note"]) for r in out if "note" in r]
    print(f"{sum(t['ok'] for t in R)} of {len(R)} passed in {time.time() - t0:.0f} s")
    if len(want) == len(JOBS):
        json.dump(dict(license="CC0 1.0", simulator="MuJoCo " + mj.__version__, note="simulated, nothing was measured on a real part", parameters=ca.P0, results=R, wrong_endings=E, runs=[{k: v for k, v in r.items() if k in ("seed", "score", "sec", "slide", "why")} for r in runs]), open("tests.json", "w"), indent=1)
        json.dump(dict(license="CC0 1.0", push={k: v for r in out for k, v in r.get("curve", {}).items()}, slide=next(r["slide"] for r in out if r["job"][0] == "slide"), run=next(r["log"] for r in runs if r["seed"] is None)), open("curves.json", "w"))
    sys.exit(not all(t["ok"] for t in R))
