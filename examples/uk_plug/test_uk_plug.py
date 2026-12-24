"""python test_uk_plug.py: what the plug, the shutters and the contacts do, in MuJoCo. Half a minute. Writes tests.json and curves.json, exits 1 if a check fails.
The table of how far off a hand may be comes from tolerance.py."""
import json, sys, time
import numpy as np, mujoco as mj
import uk_plug as U
from hand import Hand, Gripper
R = []; T0 = time.time()


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 2), u, "| need", need, flush=True)
def note(n, v, u): R.append(dict(measured=n, value=v, unit=u)); print("MEASURED", n, "|", v, u, flush=True)


def in_and_out(speed=20.0, **k):
    """Pushes the plug in and pulls it out. Returns the hand and both logs; the push counts until the faces meet."""
    s = Hand(**k); s.go(3.0, speed, 0.1, log=True); a = s.log; s.log = []; n = next((i for i, q in enumerate(a) if q[0] < 0.05), len(a)); s.where = s.left(); s.said = s.status(); s.go(-26, speed, 0.2, log=True); return s, a[:n], s.log


peak = lambda L: max(q[1] for q in L); pull = lambda L: -min(q[1] for q in L)
# ---------------------------------------------------------------- 1. in and out
s, IN, OUT = in_and_out(); P, W = peak(IN), pull(OUT); at = max(IN, key=lambda q: q[1])[0]
check("pushed in at 20 mm/s: it goes fully in", s.where, s.where < 0.05, "mm left", "< 0.05"); print("   ", s.said)
check("largest push on the way in", P, P < 80, "N", "< 80, the limit of our hand (no published limit found)"); note("where the push is largest", round(at, 1), "mm left")
check("pull that takes it out", W, W <= 36, "N", "<= 36, BS 1363-2 clause 13.8 [5] p. 28"); check("the same against the value asked for, pull_N = 25", W/25, 0.9 < W/25 < 1.1, "", "0.9 to 1.1")
first = lambda L, n: next(q[0] for q in L if n in q[3]); last = lambda L, n: [q[0] for q in L if n in q[3]][-1]
a, b = first(IN, "earth"), max(first(IN, "line"), first(IN, "neutral")); check("going in, the earth pin touches this much earlier than line and neutral", a - b, a - b > 1, "mm", "> 1: earth first, clause 10.1 [4] p. 10")
a, b = last(OUT, "earth"), max(last(OUT, "line"), last(OUT, "neutral")); check("coming out, line and neutral let go this much earlier than earth", a - b, a - b > 1, "mm", "> 1: earth last, clause 10.1")
z = min(IN, key=lambda q: abs(q[0] - (U.MID["O"] - U.SHUTTER[0])))[2]; air = (U.ZL - U.MID["N"]/2) - (U.ZL + U.HOLES["line"][1]/2 + U.LAP - z); check("shutters when the line and neutral pins arrive: air under the pins", air, air > 0.1, "mm", "> 0.1"); note("force that opens the shutters", round(max(q[1] for q in IN if 13.5 < q[0] < 20), 1), "N")
check("plug out: the shutters are shut again", U.shutter_mm(s.m, s.d), U.shutter_mm(s.m, s.d) < 0.05, "mm open", "< 0.05")
m = mj.MjModel.from_xml_string(U.mjcf(0)); d = mj.MjData(m); q = np.zeros(6)
for t in range(5000): d.xfrc_applied[m.body("plug").id, 0] = -10 if t > 2500 else 0; mj.mj_step(m, d); q[0] = max(q[0], U.left_mm(*U.pose(m, d)))
check("left alone for half a second, then pulled at 10 N: it stays in", q[0], q[0] < 0.1, "mm left", "< 0.1")
dt = {t: in_and_out(dt=t)[1:] for t in (0.0005, 0.001, 0.002)}; F = {t: (peak(a), pull(b)) for t, (a, b) in dt.items()}; w = max(abs(v/r - 1) for q in F.values() for v, r in zip(q, (P, W))); check("push and pull with steps of 0.5, 1 and 2 ms instead of 0.2: largest change", 100*w, w < 0.05, "%", "< 5. From 3 ms on the forces are wrong")
s = in_and_out(dt=0.003); note("the same with a step of 3 ms, which is too long: push, pull", [round(peak(s[1]), 1), round(pull(s[2]), 1)], "N")
# ---------------------------------------------------------------- 2. every plug and socket the limits allow
big = {k: v[1] for k, v in U.LIMITS.items()}; big.update(I=U.LIMITS["I"][0], R=U.LIMITS["R"][1], J=U.LIMITS["J"][0]); small = {k: v[0] for k, v in U.LIMITS.items()}; small.update(I=U.LIMITS["I"][1]); tight = {k: tuple(r[0] for r in v) for k, v in U.HOLE_RANGE.items()}; wide = {k: tuple(r[1] for r in v) for k, v in U.HOLE_RANGE.items()}
for n, k in (("thickest and longest pins, shortest earth pin, tightest socket", dict(size=big, holes=tight)), ("thinnest and shortest pins, longest earth pin, widest socket", dict(size=small, holes=wide))): s, a, b = in_and_out(**k); check(n + ": it goes in", s.where, s.where < 0.05, "mm left", "< 0.05"); check("   and comes out with", pull(b), pull(b) <= 36, "N", "<= 36")
G = []
for i in range(30):
    r = np.random.default_rng(i); s, a, b = in_and_out(40.0, dt=0.0005, size=U.random_plug(r), holes=U.random_socket(r), **U.random_forces(r)); G.append((s.where, peak(a), pull(b)))
G = np.array(G); check("30 random plugs, sockets and forces, all lined up: gone in", (G[:, 0] < 0.05).sum(), (G[:, 0] < 0.05).all(), "of 30", "30"); note("their largest push, smallest to largest", [round(float(v), 1) for v in np.percentile(G[:, 1], (0, 50, 100))], "N: min, middle, max"); check("their pull, the largest", G[:, 2].max(), G[:, 2].max() <= 36, "N", "<= 36"); note("their pull", [round(float(v), 1) for v in np.percentile(G[:, 2], (0, 50, 100))], "N: min, middle, max")
# ---------------------------------------------------------------- 3. wrong ways, each pushed with twice the force that seats the plug
F2 = 2*P; tip = lambda s, n="line": (U.pose(s.m, s.d)[0] + U.ENDS[U.NAMES.index(n)]@U.pose(s.m, s.d)[1].T)[0]
for n, w, e in (("line and neutral pins without the earth pin", ("line", "neutral"), {}), ("the line pin alone", ("line",), {}), ("line and neutral pins, looking down by 3 degrees", ("line", "neutral"), dict(pitch=3))):
    s = Hand("stiff", push=F2, with_pins=w, err=e); s.go(8, 40, 0.3); lim = U.LAP if e else 0.1; check(f"{n}, {F2:.0f} N: the shutters have moved", U.shutter_mm(s.m, s.d), U.shutter_mm(s.m, s.d) < lim, "mm", f"< {lim}: " + ("the holes stay covered" if e else "shut")); check("   and the pins stand", tip(s), tip(s) < 5.4, "mm deep", "< 5.4, at the shutters")
s = Hand("stiff", push=F2, with_pins=("line", "neutral")); s.go(8, 40, 0.1); s.go(8, 40, 0.3, aim=dict(give_z=(0, -0.004))); check(f"line and neutral pins, {F2:.0f} N, and dragged down with 80 N: the shutters have moved", U.shutter_mm(s.m, s.d), U.shutter_mm(s.m, s.d) < U.LAP and tip(s) < 5.4, "mm", f"< {U.LAP}: the holes stay covered")
s = Hand("stiff", push=F2, err=dict(roll=180)); s.go(8, 40, 0.3); check(f"upside down in front of the socket, {F2:.0f} N: its face stays away", -U.pose(s.m, s.d)[0][0], -U.pose(s.m, s.d)[0][0] > 22, "mm", "> 22: nothing went in"); check("   and left_mm says", s.left(), s.left() > 30, "mm left", "> 30")
s = Hand("stiff", push=F2, err=dict(roll=180, z=2*U.ZE)); s.go(8, 40, 0.3); lid = U.HOLES["line"][1]/2 + U.LAP - U.shutter_mm(s.m, s.d); check(f"upside down, earth pin in its own hole, {F2:.0f} N: its face stays away", -U.pose(s.m, s.d)[0][0], -U.pose(s.m, s.d)[0][0] > 17, "mm", "> 17: line and neutral stand on the face"); check("   the shutters open a slit of", U.HOLES["line"][1]/2 - lid, U.HOLES["line"][1]/2 - lid < 1.0, "mm", "< 1 of 4.7")
def stop_at(short):
    """Pushes until the plug is this far from being in, takes the hand off and waits for half a second."""
    s = Hand(); s.go(3, 20, until=lambda s: -U.pose(s.m, s.d)[0][0] < short); s.m.actuator_gainprm[0] = 0; s.m.actuator_biasprm[0] = 0; s.pull(0, 0.5); return -U.pose(s.m, s.d)[0][0], s.left(), s.status()
for w, n in ((5.0, "half way"), (1.0, "just before the end"), (0.6, "almost there")): x, l, told = stop_at(w); check(f"stopped {n} and let go: the middle of its face stands off {x:.2f} mm, left_mm says", l, x - 0.02 < l < x + 0.2 and told.startswith("NOT IN"), "mm left", "the same up to 0.2 more, for it counts the farthest pin; NOT IN"); print("   ", told)
# ---------------------------------------------------------------- 4. held by two pads, and feeling for the hole
G = {f: Gripper(f) for f in (20, 30, 40, 70)}; S = {}
for f, s in G.items(): s.go(3, 40, 0.1); a, l = s.slip(), s.left(); s.go(-30, 40, 0.1); S[f] = (l, max(abs(a), abs(s.slip())), -U.pose(s.m, s.d)[0][0])
l, a, o = S[70]; check("held by two pads with 70 N, nothing else: it goes in", l, l < 0.05, "mm left", "< 0.05"); check("   comes out again", o, o > 25, "mm out", "> 25"); check("   and has slid in the pads", a, a < 0.5, "mm", "< 0.5"); note("the same with less force on the pads (friction 0.8): mm left, mm slid. After 0.5 mm they stand against the shoulder of the plug", {f: [round(v, 2) for v in q[:2]] for f, q in S.items()}, "N: mm, mm")
def feel(k, press=6.0):
    """Starts 5 mm to the side, presses lightly on the face and moves across. Returns mm from the face before and after, and after a full push."""
    s = Hand((k, 30.0), push=press); j = s.m.joint("give_y").qposadr[0]; s.m.qpos_spring[j] = s.d.qpos[j] = 0.005; mj.mj_forward(s.m, s.d); s.go(-18, 40, 0.1); a = -U.pose(s.m, s.d)[0][0]; s.go(-18, rest=0.7, aim=dict(give_y=(0.005, -0.002))); b = -U.pose(s.m, s.d)[0][0]; s.m.actuator_forcerange[0] = (-80, 80); s.go(3, 40, 0.1); return a, b, s.left()
a, b, c = feel(1000.0); check("5 mm to the side, pressed on with 6 N and moved across by a hand of 1,000 N/m: the earth pin drops into its hole", b, a > 22 and b < 20, "mm from the face", "< 20"); check("   and then it goes in", c, c < 0.05, "mm left", "< 0.05")
a, b, c = feel(200.0); note("the same with a hand of 200 N/m: friction holds the pin where it is", round(b, 1), "mm from the face")

# ---------------------------------------------------------------- 5. the files as they are
m = mj.MjModel.from_xml_path("uk_plug.xml"); d = mj.MjData(m); mj.mj_forward(m, d); a = d.body("plug").xpos.copy(); mj.mj_step(m, d, nstep=10000); check("uk_plug.xml: the plug lies on the table, after two seconds it has moved", np.linalg.norm(d.body("plug").xpos - a)*1e3, np.linalg.norm(d.body("plug").xpos - a) < 2e-4 and U.shutter_mm(m, d) < 0.05, "mm", "< 0.2")
m = mj.MjModel.from_xml_path("uk_plug_in.xml"); d = mj.MjData(m); mj.mj_step(m, d, nstep=5000); check("uk_plug_in.xml: after a second", U.left_mm(*U.pose(m, d)), U.is_in(m, d) and U.shutter_mm(m, d) > 5, "mm left", "< 0.5, shutters open")
m = mj.MjModel.from_xml_path("uk_plug_hand.xml"); d = mj.MjData(m); mj.mj_step(m, d, nstep=2500); a = U.left_mm(*U.pose(m, d))
for i in range(1200): d.ctrl[0] = min(m.actuator_ctrlrange[0, 1], i*4e-5); mj.mj_step(m, d, nstep=5)
check("uk_plug_hand.xml: the slider at its end", U.left_mm(*U.pose(m, d)), abs(a - 40) < 0.1 and U.left_mm(*U.pose(m, d)) < 0.05, "mm left", "40 at the start, < 0.05 at the end")

pts = lambda L: [[round(float(v), 3) for v in q[:3]] for q in L[::4]]
json.dump(dict(mujoco=mj.__version__, object="uk_plug", results=R), open("tests.json", "w"), indent=1); json.dump(dict(push=pts(IN), out=pts(OUT)), open("curves.json", "w"))
n = [r["ok"] for r in R if "ok" in r]; print(f"{sum(n)}/{len(n)} passed in {time.time() - T0:.0f} s"); sys.exit(not all(n))
