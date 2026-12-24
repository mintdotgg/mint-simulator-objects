"""python picture.py: server_strip.png. Left the server coming apart; right what the tests measured. Every number comes from tests.json, so run test_server_strip.py first."""
import json, math, os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco as mj, server_strip as S
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

INK, SOFT, LINE, BLUE, ORANGE = "#191919", "#5c5f66", "#e4e6ea", "#257de0", "#f47230"
NAMES = dict(shroud="Air shroud", bar="Retaining bar", riser="Riser board", fan="Fan", cage="Fan cage")


def scene(x):
    look = '<statistic extent="0.9" center="0.33 0 0.1"/><visual><map znear="0.01" shadowclip="1.1"/><global offwidth="2400" offheight="2000"/><quality shadowsize="16384" offsamples="8"/><headlight ambient="0.42 0.42 0.42" diffuse="0.24 0.24 0.24" specular="0.05 0.05 0.05"/></visual>'
    x = x.replace("<asset>", '<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>', 1)
    return x.replace("<worldbody>", look + '\n  <worldbody><light type="directional" pos="0.9 -0.9 1.8" dir="-0.30 0.42 -0.86" diffuse="0.62 0.62 0.62" castshadow="true"/><light type="directional" pos="-0.9 0.6 1.8" dir="0.5 -0.3 -0.8" diffuse="0.18 0.18 0.18" castshadow="false"/><geom type="box" size="1.5 1.5 0.001" pos="0.33 0 -0.002" rgba="1 1 1 1" contype="0" conaffinity="0"/>', 1)


def load(**kw): m = mj.MjModel.from_xml_string(scene(S.mjcf(**kw))); d = mj.MjData(m); mj.mj_forward(m, d); return m, d


def shot(m, d, look, dist, az, el, w=2000, h=1800, points=()):
    """A picture, and where the given points (mm) are in it, in pixels."""
    c = mj.MjvCamera(); c.lookat[:] = np.array(look)/1000; c.distance = dist; c.azimuth = az; c.elevation = el; o = mj.MjvOption(); o.sitegroup[:] = 0
    with mj.Renderer(m, h, w) as r:
        r.update_scene(d, c, o); im = r.render(); a, b = r.scene.camera[0], r.scene.camera[1]; pos = (a.pos + b.pos)/2; f, u = np.array(a.forward), np.array(a.up); t, q, n = a.frustum_top, a.frustum_bottom, a.frustum_near
    px = []
    for p in points: v = np.array(p)/1000 - pos; k = n/(v@f); x, y = (v@np.cross(f, u))*k, (v@u)*k; px.append((w/2 + x/(t - q)*h, h*(1 - (y - q)/(t - q))))
    return im, px


if __name__ == "__main__":
    T = json.load(open("tests.json")); worst = {r["test"]: r["worst"] for r in T["results"]}; find = lambda *w: next(v for k, v in worst.items() if all(q in k for q in w))
    out = {n: find(n + " comes out (") for n in S.PARTS}; held = {n: 2*S.HOLD_N[n] for n in S.PARTS}; grip = T["measured"]["riser_pull_by_place"]
    lift = dict(shroud=410, bar=250, riser=135, fan=150, cage=0); m, d = load(lift=lift)
    at = dict(shroud=(262, -205, 60 + 410), bar=(669, 150, 82 + 250), riser=(636, -44, 50 + 135), fan=(220, 40, 81 + 150), cage=(215, -196, 74)); tag = dict(shroud=(-170, -130), bar=(60, -230), riser=(560, 230), fan=(-420, -60), cage=(-420, -250))
    im, px = shot(m, d, (352, 0, 186), 1.24, 140, -30, points=[at[n] for n in S.PARTS])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK, "axes.edgecolor": LINE, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT}); F = plt.figure(figsize=(16, 9.4), facecolor="white")
    a = F.add_axes([0.0, 0.035, 0.605, 0.965]); a.imshow(im); a.axis("off")
    for i, n in enumerate(S.PARTS):
        (x, y), (dx, dy) = px[i], tag[n]; a.annotate(f"{i + 1}  {NAMES[n]}", (x, y), (x + dx, y + dy), fontsize=16, fontweight="bold", ha="center", va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=1.2, shrinkA=6, shrinkB=0), bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))

    b = F.add_axes([0.712, 0.575, 0.272, 0.315]); y = np.arange(5)[::-1]
    for k, n in zip(y, S.PARTS): b.plot([out[n], held[n]], [k, k], color=LINE, lw=3, zorder=1, solid_capstyle="round")
    b.scatter([out[n] for n in S.PARTS], y, s=110, color=BLUE, edgecolor="white", lw=2, zorder=3, label="Comes out, with its release"); b.scatter([held[n] for n in S.PARTS], y, s=110, color=ORANGE, edgecolor="white", lw=2, zorder=3, label="Still in place, without it")
    for k, n in zip(y, S.PARTS):
        lo, hi = sorted((out[n], held[n])); b.text(hi + 5, k, f"{hi:.0f} N" + dict(shroud=" sideways", riser=", no latch").get(n, ""), va="center", fontsize=12.5); b.text(lo - 5, k, f"{lo:.0f}", va="center", ha="right", fontsize=12.5)
    b.set_yticks(y, [f"{i + 1}  {NAMES[n]}" for i, n in enumerate(S.PARTS)], color=INK); b.set_xlim(-14, 178); b.set_ylim(-0.6, 4.6); b.set_xticks([0, 50, 100, 150]); b.set_xlabel("Pull, N", fontsize=11.5); b.grid(axis="x", color=LINE, lw=1); b.set_axisbelow(True); b.spines[:].set_visible(False); b.tick_params(length=0)
    F.text(0.622, 0.957, "Released, it comes out. Not released, it stays.", fontsize=16, fontweight="bold"); b.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.36, 1.0), ncols=2, fontsize=11.5, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1)

    c = F.add_axes([0.712, 0.115, 0.272, 0.285]); X = [p[0] - S.RISER_X[0] for p in grip]; Y = [p[1] for p in grip]; c.plot(X, Y, color=BLUE, lw=2, solid_joinstyle="round"); c.scatter(X, Y, s=62, color=BLUE, edgecolor="white", lw=1.6, zorder=3); j = int(np.argmax(Y)); plug = S.PLUG_X - S.RISER_X[0]
    c.axvline(plug, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=0); c.text(plug + 6, 3, "connector", fontsize=11.5, color=SOFT); c.text(X[j] + 9, Y[j] + 1.0, f"{Y[j]:.0f} N above the connector", fontsize=12.5); c.text(X[-1], Y[-1] - 6.4, f"{Y[-1]:.0f} N at the rear end", fontsize=12.5, ha="right")
    c.set_xlim(0, 262); c.set_ylim(0, 41); c.set_xticks([0, 50, 100, 150, 200, 250]); c.set_yticks([0, 10, 20, 30, 40]); c.set_xlabel("Where it is gripped, mm from the board's front end", fontsize=11.5); c.set_ylabel("Pull that frees it, N", fontsize=11.5); c.grid(axis="y", color=LINE, lw=1); c.set_axisbelow(True); c.spines[["top", "right", "left"]].set_visible(False); c.tick_params(length=0)
    F.text(0.622, 0.452, "The riser: where you grip it decides the force", fontsize=16, fontweight="bold")
    F.text(0.985, 0.014, f"Simulated in MuJoCo {T['mujoco']}, worst of five seeds. Riser curve: one point pulled straight up, the board free to turn. We chose the connector, latch and friction values; no real server was measured.", ha="right", fontsize=10.5, color=SOFT)
    F.savefig("server_strip.png", dpi=100)
