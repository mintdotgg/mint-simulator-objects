"""busway_joint.png: the parts of the joint from below, the closed joint in cross section, how many of the 200 tries closed, and the force to seat a connector half. Run test_busway_joint.py first."""
import json, logging, numpy as np, mujoco as mj
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import busway_joint as b
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
INK, GREY, HAIR, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"
LIGHT = '<light pos="0 -2 -1.2" dir="0 0.85 0.5" diffuse="0.40 0.40 0.40" specular="0.15 0.15 0.15" castshadow="false"/><light pos="-1.2 -1.0 1.6" dir="0.5 0.45 -0.75" diffuse="0.50 0.50 0.50" specular="0.2 0.2 0.2" castshadow="false"/>'


def render(m, d, look, dist, az, el, w, h, fovy=45.0, hide=(), ss=3):
    """A picture on white, and a function that says where a point in mm lands on it."""
    m.vis.global_.offwidth, m.vis.global_.offheight = w*ss, h*ss; m.vis.global_.fovy = fovy; m.vis.quality.offsamples = 4; m.vis.map.znear = 0.003; m.vis.headlight.ambient[:] = 0.40; m.vis.headlight.diffuse[:] = 0.25; m.vis.headlight.specular[:] = 0.05
    for i in range(m.ngeom):
        if m.geom(i).name.startswith(tuple(hide)) or m.body(m.geom_bodyid[i]).name.startswith("hanger") or (m.geom_bodyid[i] == 0): m.geom_matid[i] = -1; m.geom_rgba[i] = 0
    o = mj.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[0] = o.geomgroup[1] = 1; o.sitegroup[:] = 0; c = mj.MjvCamera(); c.lookat[:] = look; c.distance = dist; c.azimuth = az; c.elevation = el
    with mj.Renderer(m, h*ss, w*ss) as r:
        r.update_scene(d, c, o); im = r.render().copy(); r.enable_segmentation_rendering(); r.update_scene(d, c, o); seg = r.render()[:, :, 0]
    im[seg < 0] = 255; im = im.reshape(h, ss, w, ss, 3).mean((1, 3)).astype(np.uint8)
    a, e = np.radians(az), np.radians(el); f = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]); u = np.array([-np.sin(e)*np.cos(a), -np.sin(e)*np.sin(a), np.cos(e)]); s = np.cross(f, u); p0 = np.array(look) - dist*f; k = h/2/np.tan(np.radians(fovy)/2)
    def at(x, y, z): q = np.array([x, y, z])/1e3 - p0; return w/2 + k*(q @ s)/(q @ f), h/2 - k*(q @ u)/(q @ f)
    return im, at


def note(ax, text, xy, to, ha="left", va="center"):
    ax.annotate(text, xy=xy, xytext=to, ha=ha, va=va, fontsize=15.5, color=INK, linespacing=1.25, arrowprops=dict(arrowstyle="-", color=GREY, lw=1.1, shrinkA=3, shrinkB=0, relpos=(0 if ha == "left" else 1 if ha == "right" else 0.5, 0.5 if va == "center" else 1 if va == "top" else 0))); ax.plot(*xy, "o", ms=4.5, color=GREY)


T = json.load(open("tests.json")); C = json.load(open("curves.json")); N = {r["test"]: r["value"] for r in T["results"]}; b.LEN = 335.0; far = dict(hang_x=(4000.0, 5000.0), rod_len=300.0, extra=LIGHT)
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 15.5, "axes.edgecolor": HAIR, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
fig = plt.figure(figsize=(16, 11.6), facecolor="white"); px = lambda x, y, w, h: fig.add_axes([x/1600, 1 - (y + h)/1160, w/1600, h/1160])

# the parts, seen from below, where the robot works
m = mj.MjModel.from_xml_string(b.mjcf(top_x=0, bottom_x=-185.0, ab=(0, 0, 0), cn=(0, 20, -135), tool_at=(205, 0, -165), **far)); d = mj.MjData(m); mj.mj_forward(m, d)
im, at = render(m, d, (0.030, 0, -0.030), 0.80, 65, 22, 1040, 640, hide=("B_wall_r", "B_line_r")); a = px(0, 0, 1040, 640); a.imshow(im); a.set_xlim(0, 1040); a.set_ylim(640, 0); a.axis("off")
note(a, "Top coupler goes on first,\\n12 set screws".replace("\\n", "\n"), at(62, -55, 125), (690, 62)); note(a, "Section A", at(-235, -55, 95), (330, 45)); note(a, "Section B, cut open:\nspring contacts for four blades", at(215, -34, 82), (770, 190))
note(a, "Connector half: goes up through\nthe slot, then sideways into\nboth sections at once", at(-60, -10, -100), (60, 470)); note(a, "Lever tool:\npresses it home", at(230, -61, -140), (830, 420)); note(a, "Bottom coupler goes on last", at(-225, -40, -6), (60, 345), va="center")

# the closed joint
m = mj.MjModel.from_xml_string(b.mjcf(**b.DONE, **far)); d = mj.MjData(m)
for c in ("top", "bottom"):
    for i in range(12): d.qpos[m.joint(f"{c}_screw_{'lr'[i // 6]}{i % 6}").qposadr[0]] = 0.001
mj.mj_forward(m, d); im, at = render(m, d, (0, 0, 0.064), 12.0, 0, 0, 500, 500, fovy=0.80, hide=("A_",)); a = px(1090, 60, 500, 500); a.imshow(im); a.set_xlim(0, 500); a.set_ylim(500, 0); a.axis("off"); a.set_title("Closed joint, cross section", fontsize=17, fontweight="bold", color=INK, pad=12)
fig.text(1340/1600, 1 - 603/1160, f"{b.W:g} x {b.H:g} mm. The orange block on the bottom\ncoupler only fits when both halves are home.", ha="center", va="center", fontsize=15, color=GREY, linespacing=1.35)

# how many close
tr = C["tries"]; edges = [(0, 1), (1, 1.75), (1.75, 2.51)]; n = [sum(lo < q[0] <= hi for q in tr) for lo, hi in edges]; k = [sum(lo < q[0] <= hi and q[2] for q in tr) for lo, hi in edges]; v = [100*x/y for x, y in zip(k, n)]; w = T["tolerance"]
a = px(95, 760, 640, 290); a.set_axisbelow(True); a.grid(axis="y", color=HAIR, lw=1)
a.bar(range(3), v, width=0.30, color=BLUE); [a.text(i, x + 2.5, f"{x:.0f}%", ha="center", va="bottom", fontsize=17, color=INK) for i, x in enumerate(v)]
a.set_xticks(range(3), [f"within the\ntolerance\n({n[0]} tries)"] + [f"{lo:g} to {min(hi, 2.5):g} times\nas far off\n({c} tries)" for (lo, hi), c in zip(edges[1:], n[1:])]); a.set_ylim(0, 116); a.set_yticks([0, 50, 100], ["0%", "50%", "100%"]); a.tick_params(length=0); a.spines[["top", "right", "left"]].set_visible(False)
fig.text(95/1600, 1 - 690/1160, "Joints that close when section B hangs badly", fontsize=19, fontweight="bold", va="center"); fig.text(95/1600, 1 - 722/1160, f"Tolerance, all at once: {w['z']:g} mm in height, {w['y']:g} mm sideways, {w['pitch']:g}\N{DEGREE SIGN} of tilt, roll and turn", fontsize=15, color=GREY, va="center")

# the force
q = np.array(C["ab"]); q = q[:int(np.argmax(q[:, 0] < 0.25)) + 1]; f = np.convolve(np.r_[q[:, 1], q[-1, 1]], np.ones(3)/3, "same")[:-1]; i = int(np.argmax(np.where(q[:, 0] > 1, f, 0))); a = px(905, 760, 640, 290); a.set_axisbelow(True); a.grid(axis="y", color=HAIR, lw=1); a.plot(21 - q[:, 0], f, color=BLUE, lw=2.6, solid_capstyle="round", solid_joinstyle="round"); xp = 21 - q[i, 0]
a.plot([xp], [f[i]], "o", ms=10, color=BLUE, mec="white", mew=2); a.annotate(f"{f[i]:.0f} N as the blades\nopen the spring contacts", (xp, f[i]), (xp + 0.9, f[i] + 35), va="center", fontsize=15.5); a.text(20.9, f[-1] + 45, "home", ha="right", va="center", fontsize=15.5, color=INK)
a.set_xlim(0, 21.4); a.set_ylim(0, 800); a.set_yticks([0, 200, 400, 600, 800], ["0", "200", "400", "600", "800 N"]); a.set_xticks([0, 5, 10, 15, 20]); a.set_xlabel("Travel of the connector half, mm"); a.tick_params(length=0); a.spines[["top", "right", "left"]].set_visible(False)
hand = max(r["value"] for r in T["results"] if "hand at the end" in r["test"]); fig.text(905/1600, 1 - 690/1160, "Force to press one connector half home", fontsize=19, fontweight="bold", va="center"); fig.text(905/1600, 1 - 722/1160, f"Pushed straight, clean joint. On the 300 mm lever of the tool: {hand:.0f} N", fontsize=15, color=GREY, va="center")
fig.text(1572/1600, 1 - 1140/1160, "Simulated in MuJoCo. Spring force, friction and play are estimates; no real part was measured.", ha="right", va="center", fontsize=13.5, color=GREY); fig.savefig("busway_joint.png", dpi=100)
