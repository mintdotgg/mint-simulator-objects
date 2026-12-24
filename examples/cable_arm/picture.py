"""cable_arm.png: the arm following the server, two endings that look alike, and what the check sees during the scripted run. Needs curves.json and tests.json. CC0 1.0 (public domain)."""
import json, math, sys
import numpy as np, mujoco as mj
import cable_arm as ca, endings as en, success as su
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

K = 0.5 if "draft" in sys.argv else 1.0; BIG, SMALL = (int(1500*K), int(1900*K)), (int(600*K), int(900*K))                # height, width


def dress(x):
    """White surroundings and even light; the bench becomes a plain white ground. Nothing that touches or moves is changed."""
    x = x.replace("<asset>", '<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="32" height="32"/>', 1).replace("<visual>", '<visual><headlight ambient="0.56 0.56 0.56" diffuse="0 0 0" specular="0 0 0"/>', 1)
    x = x.replace('<light pos="-0.4 -0.5 1.4" dir="0.5 0.45 -1" diffuse="0.6 0.6 0.6"/>', '<light pos="-0.3 -0.55 2.3" dir="0.36 0.24 -1" exponent="0" cutoff="50" diffuse="0.50 0.50 0.50" specular="0.3 0.3 0.3"/><light pos="-2.5 1.2 1.6" dir="0.8 -0.35 -0.5" exponent="0" cutoff="60" diffuse="0.26 0.26 0.26" specular="0.1 0.1 0.1" castshadow="false"/>').replace('<global offwidth="2000" offheight="1500"/>', '<global offwidth="2000" offheight="1600"/>')
    x = x.replace("<asset>", '<asset><material name="ground" rgba="1 1 1 1" emission="0.22"/>', 1); x = x.replace('name="black" rgba="0.17 0.18 0.2 1"', 'name="black" rgba="0.25 0.27 0.30 1"').replace('name="dark" rgba="0.1 0.11 0.12 1"', 'name="dark" rgba="0.15 0.16 0.18 1"')
    return x.replace("  <worldbody>", '  <worldbody>\n    <geom class="look" type="box" size="6 6 0.0005" pos="0 0 0.0002" material="ground"/>', 1)


def cam(at, dist, az, el): c = mj.MjvCamera(); c.lookat[:] = np.array(at)/1e3; c.distance = dist/1e3; c.azimuth = az; c.elevation = el; return c


def spot(p, c, size):
    """Where a point (mm) lands in a picture of that size taken with camera c."""
    a, e = math.radians(c.azimuth), math.radians(c.elevation); fw = np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)]); r = np.array([math.sin(a), -math.cos(a), 0]); u = np.cross(r, fw); q = np.array(p)/1e3 - (c.lookat - c.distance*fw); k = size[0]/2/math.tan(math.radians(22.5))/(q@fw); return np.array([size[1]/2 + k*(q@r), size[0]/2 - k*(q@u)])


def shot(m, d, c, size):
    o = mj.MjvOption(); o.sitegroup[:] = 0; o.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    for n in ("ground", "rack_bench"): m.geom(n).rgba[3] = 0; m.geom(n).matid[0] = -1
    with mj.Renderer(m, *size) as r: r.update_scene(d, c, o); return r.render().copy()


# ---- the pictures
plain = ca.mjcf; ca.mjcf = lambda *a, **k: dress(plain(*a, **k))                                     # the endings are built with the same white surroundings
m = mj.MjModel.from_xml_string(ca.mjcf()); d = mj.MjData(m); X = 360.0; E, yi, yo = en.triangle(np.array(ca.INNER_PIVOT) + [X, 0], np.array(ca.OUTER_PIVOT))
ca.put(m, d, elbow_xy=E, yaw=yi, open_deg=yo - yi, server=X, inner_clip=math.radians(-yi), outer_clip=math.radians(-yo)); view = cam((560, -8, 62), 850, 15, -40); big = shot(m, d, view, BIG)
close, wide, pair, far = cam((374, 215, 91), 98, 42, -28), cam((400, 0, 70), 760, 12, -42), [], {}
for n in en.ENDINGS:
    if n == "hinge_end_beside_bar": continue
    s = en.make(n, timestep=0.0004); far[n] = shot(s.m, s.d, wide, (360, 640)).astype(int)
    if n in ("right", "outer_not_latched"): pair.append((shot(s.m, s.d, close, SMALL), su.score(s.S()), su.clip_state(s.S(), "outer")[0]))
differ = {n: 100*float((np.abs(p - far["right"]).max(2) > 12).mean()) for n, p in far.items() if n != "right"}; print("pixels of a 640 x 360 view of the whole rear that differ from the right ending, %:", {n: round(v, 2) for n, v in differ.items()})

# ---- the page
R = {q["test"]: q["value"] for q in json.load(open("tests.json"))["results"]}; val = lambda key: next(v for k, v in R.items() if k.startswith(key))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5}); INK, GREY = "#1d2329", "#5b626a"; f = plt.figure(figsize=(16, 9.4), facecolor="white")
keep = np.argwhere((big < 250).any(2)); (y0, x0), (y1, x1) = keep.min(0), keep.max(0); o0 = np.array([max(0, x0 - 12), max(0, y0 - 12)]); big = big[o0[1]:y1 + 12, o0[0]:x1 + 12]; a = f.add_axes([0.012, 0.185, 0.545, 0.79]); a.imshow(big); a.axis("off")
W = 1900*K; P = lambda b, q: spot(np.array(d.body(b).xpos)*1e3 + np.array(d.body(b).xmat).reshape(3, 3)@(np.array(q, float) - su.ORIGIN[b]), view, BIG) - o0
for name, at, to in (("outer clip", P("outer_clip", (362, 218, 98)), (-0.015, 0.085)), ("inner clip", P("inner_clip", (410, 188, 98)), (-0.085, -0.075)), ("elbow", P("inner_basket", (389.5, -205, 100)), (0.045, -0.075)), ("support bar", P("bar", (395, 20, 57)), (-0.045, 0.085)), ("stop bracket", P("stop_bracket", (333, -200, 66)), (-0.115, 0.055)), ("server, pulled out 360 mm", P("server", (600, 30, 101)), (-0.02, -0.105)), ("rack post", P("rack", (465, -241, 236)), (0.03, -0.055))):
    q = at + np.array(to)*W; a.plot([at[0], q[0]], [at[1], q[1]], color="#7a828a", lw=1.0); a.plot(*at, "o", ms=3.4, color="#7a828a"); a.text(q[0], q[1] + (0.006*W if to[1] > 0 else -0.006*W), name, ha="center", va="top" if to[1] > 0 else "bottom", fontsize=11, color="#3a4148")
a.set_xlim(-0.03*W, big.shape[1]); a.set_ylim(big.shape[0] + 0.02*W, -0.06*W)
F = (f"{val('outer clip: push until'):.0f} and {val('inner clip: push until'):.0f} N", "push that snaps the\nouter and inner clip on"), (f"{val('outer clip: pulled with twice'):.1f} mm", "is all a clip gives\nat a pull of 100 N"), (f"{max(val('outer clip: press on'), val('inner clip: press on')):.0f} N", "on the yellow finger tab\nfree the catch"), (f"{val('scripted run, ten seeds'):.0f} of 10", "randomized runs with\ntwo grippers finish")
for i, (big_, small_) in enumerate(F): f.text(0.030 + i*0.135, 0.125, big_, fontsize=18, fontweight="bold", color=INK); f.text(0.030 + i*0.135, 0.108, small_, fontsize=10.5, color=GREY, va="top", linespacing=1.35)
f.text(0.585, 0.952, "Nearly the same picture, not the same ending", fontsize=15.5, fontweight="bold", color=INK); f.text(0.585, 0.924, f"The outer clip, close up. In a 640 x 360 view of the whole rear only {differ['outer_not_latched']:.1f} % of the pixels differ.", fontsize=10.3, color=GREY)
for i, (im, sc, v) in enumerate(pair):
    x = 0.585 + i*0.2055; a = f.add_axes([x, 0.652, 0.199, 0.25]); a.imshow(im, aspect="auto"); a.set_xticks([]); a.set_yticks([]); ok = sc == 1
    for q in a.spines.values(): q.set_color("#2f9e58" if ok else "#d1495b"); q.set_linewidth(2.2)
    f.text(x, 0.625, "Fitted: score 1" if ok else "Refused: score 1/3", fontsize=13, fontweight="bold", color="#23804a" if ok else "#b8324a"); f.text(x, 0.601, f"catch {v['catch_mm']:.1f} mm deep behind the tooth" if ok else f"{v['front_mm']:.1f} mm short, catch on top of the tooth", fontsize=10.3, color=GREY)

L = json.load(open("curves.json"))["run"]; t = np.array([q[0] for q in L]); a = f.add_axes([0.700, 0.105, 0.285, 0.40]); rows = [("bar_locked", "Support bar locked"), ("inner_clip", "Inner clip latched"), ("on_bar", "Hinge end on the bar"), ("outer_clip", "Outer clip latched"), ("stop_locked", "Stop bracket locked")]
f.text(0.585, 0.540, "What the check sees while two grippers fit the arm", fontsize=15.5, fontweight="bold", color=INK)
for i, (k, n) in enumerate(rows):
    y = len(rows) - i; on = np.array([k in q[2] for q in L]); a.add_patch(Rectangle((0, y - .3), t[-1], .6, color="#eef0f2", lw=0)); s = None
    for j in range(len(t)):
        if on[j] and s is None: s = t[j]
        if s is not None and (not on[j] or j == len(t) - 1): a.add_patch(Rectangle((s, y - .3), t[j] - s, .6, color="#1f6fd1", lw=0)); s = None
    a.text(-0.7, y, n, ha="right", va="center", fontsize=11.5, color=INK)
sc = np.array([q[1] for q in L]); a.step(t, sc*1.25 - 1.15, where="post", color="#e06a1a", lw=2.6); a.text(-0.7, -0.5, "Score", ha="right", va="center", fontsize=11.5, color="#c4570f", fontweight="bold")
for v, n in ((1/3, "1/3"), (2/3, "2/3"), (1, "1")): j = int(np.argmax(sc > v - .05)); a.text(t[j] - 0.35, v*1.25 - 1.15, n, ha="right", va="center", fontsize=11, color="#c4570f")
a.set_xlim(0, t[-1]); a.set_ylim(-1.35, len(rows) + 0.5); a.set_yticks([]); a.set_xlabel("Seconds"); a.spines[["top", "right", "left"]].set_visible(False)
f.text(0.985, 0.014, "Simulated in MuJoCo. No real part was measured. Main sizes: the task's own; spring forces, hinge drag and inner shapes are estimates.", ha="right", fontsize=9.5, color=GREY); f.savefig("cable_arm.png", dpi=100)
