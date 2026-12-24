"""uk_plug.png: the plug in front of its socket, a cut through both half way in, the force on the way in and out, and how far off a hand may be.
Every number in it comes from curves.json (test_uk_plug.py) and tolerance.json (tolerance.py)."""
import json
import numpy as np, mujoco as mj
import uk_plug as U
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def cut(bodies):
    """Takes the near half of the looks away: down to the middle of the earth pin above, down to the middle of the neutral pin below."""
    for b in bodies:
        G = []
        for q in b.geoms:
            if not getattr(q, "look", 0): continue
            if b.name.startswith("line") or q.name.endswith("_line") or q.name.startswith(("screw", "slot", "box_")): continue
            if q.name.startswith("look_") and q.kind == "box" and b.name == "socket":
                y = q.lim[1]; at = U.YL if q.lim[2][1] <= -1.9 else 0.0
                if y[1] <= at: continue
                q.lim = (q.lim[0], (max(y[0], at), y[1]), q.lim[2]); q.mat = "steel"
            elif q.name == "look_rim":
                q.F = q.F[(q.V[q.F][:, :, 1] > 0).any(1)]; q.V = np.c_[q.V[:, 0], np.maximum(q.V[:, 1], 0.0), q.V[:, 2]]
                G += [U.box(f"look_end_{i}", (0.4, U.PLATE_T), (-0.05, 0.3), sorted((k*39.4, k*42.9)), mat="steel", look=1) for i, k in enumerate((1, -1))]
            elif q.name == "look_body": q.V = np.c_[q.V[:, 0], np.maximum(q.V[:, 1], 0.0), q.V[:, 2]]
            G.append(q)
        b.geoms = G
    return bodies


def shot(x, look, size, az, el, w, h, section=False, start=()):
    """A picture of w x h pixels. size: height of the picture in mm for a section (seen without perspective), distance in mm otherwise."""
    sb, pb = U.socket_bodies, U.plug_body
    if section: U.socket_bodies = lambda *k: cut(sb(*k)); U.plug_body = lambda *k: cut([pb(*k)])[0]
    try: xml = U.mjcf(x)
    finally: U.socket_bodies, U.plug_body = sb, pb
    if not section: import re; xml = re.sub(r'<geom name="box_\w+"[^>]*/>', "", xml).replace("</worldbody>", '<geom type="box" size="0.0002 0.02 0.02" pos="0.0092 0 0" rgba="0.16 0.17 0.19 1" contype="0" conaffinity="0"/></worldbody>')
    else: xml = xml.replace(f'name="plate" rgba="{U.g(*U.COLORS["plate"])} 1"', 'name="plate" rgba="0.86 0.89 0.93 1"').replace('<geom name="look_stem"', '<geom name="look_stem" rgba="0.93 0.45 0.12 0.28"')
    a, b = (0.55, 0.30) if section else (0.45, 0.35); far = 3.0                                                    # the cut is seen from 3 m through a narrow lens: practically without perspective
    V = f'<visual><map znear="{0.9*far/0.15 if section else 0.01:g}" shadowscale="0.9"/><global offwidth="{2*w}" offheight="{2*h}" fovy="{2*np.degrees(np.arctan(size/2e3/far)) if section else 28:.6g}"' + f'/><quality shadowsize="8192" offsamples="8"/><headlight ambient="{a} {a} {a}" diffuse="{b} {b} {b}" specular="0.12 0.12 0.12"/></visual><statistic extent="0.15" center="0 0 0"/>'
    L = f'<light pos="-0.32 {-0.30 if not section else -0.5} 0.42" dir="0.55 {0.5 if not section else 0.8} -0.72" diffuse="{0.5 if not section else 0.12} {0.5 if not section else 0.12} {0.5 if not section else 0.12}" specular="0.15 0.15 0.15" castshadow="{"false" if section else "true"}"/>'
    sky = '<texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="16" height="96"/>'
    m = mj.MjModel.from_xml_string(xml.replace("<asset>", "<asset>" + sky, 1).replace("<worldbody>", V + "<worldbody>" + L, 1)); d = mj.MjData(m)
    for j, v in start: d.joint(j).qpos[0] = v/1e3
    mj.mj_forward(m, d); c = mj.MjvCamera(); c.lookat[:] = np.array(look)/1e3; c.distance, c.azimuth, c.elevation = far if section else size/1e3, az, el
    with mj.Renderer(m, 2*h, 2*w) as r: r.update_scene(d, c); im = r.render().reshape(h, 2, w, 2, 3).mean((1, 3))/255
    return np.clip(im, 0, 1), lambda X, Z: (w/2 + (X - look[0])*h/size, h/2 - (Z - look[2])*h/size)


def bars(a, rows, T, top, title):
    """Two bars per row, the soft hand above the stiff one, with the value at the end."""
    H = 0.27
    for i, (key, name) in enumerate(rows):
        for k, (kind, col) in enumerate((("soft", BLUE), ("stiff", ORANGE))):
            v = T[key][kind]["up_to"]; same = T[key]["soft"]["up_to"] == T[key]["stiff"]["up_to"]; y = -i + (0.17 if k == 0 else -0.17); r = 0.012*top
            a.add_patch(FancyBboxPatch((-top*0.2, y - H/2), v + top*0.2 - r, H, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=H/0.16/top*0.5, fc=col, ec="none", clip_on=True)); (k and same) or a.text(v + 0.015*top, -i if same else y, f"{v:.1f}" if top < 2 else f"{v:g}", va="center", fontsize=12, color=INK)
    a.set_xlim(0, top); a.set_ylim(-len(rows) + 0.45, 0.55); a.set_yticks([-i for i in range(len(rows))], [n for _, n in rows]); a.tick_params(length=0); a.spines[["top", "right", "bottom"]].set_visible(False); a.spines["left"].set_color("#b5b5b5"); a.set_xticks([]); a.text(-0.012, 1.07, title, transform=a.transAxes, ha="right", fontsize=12.5, color=MUTE)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.5, "text.color": INK, "axes.labelcolor": MUTE})
    C = json.load(open("curves.json")); J = json.load(open("tolerance.json")); T = J["table"]; f = plt.figure(figsize=(16, 11.6), facecolor="white"); P, O = np.array(C["push"]), np.array(C["out"])
    # ---- the object
    a = f.add_axes([0.0, 0.475, 0.50, 0.47]); im, _ = shot(-36, (-18, -2, -9), 262, 54, -17, 1000, 682); a.imshow(im); a.axis("off")
    # ---- the cut
    x = -12.0; op = float(P[np.abs(P[:, 0] + x).argmin(), 2]); b = f.add_axes([0.50, 0.475, 0.50, 0.47]); im, at = shot(x, (3.0, 0, -0.5), 97, 90, 0, 1000, 682, True, [("shutter", op)]); b.imshow(im); b.axis("off")
    def tag(text, xy, to, ha="left"): b.annotate(text, xy=at(*xy), xytext=at(*to), ha=ha, va="center", fontsize=12.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTE, lw=1.1, shrinkA=3, shrinkB=0))
    tag("Earth pin, 5 mm longer:\narrives first", (6, 13.5), (33, 34)); tag("Ramp: the pin\npushes it down", (7.2, 3.6), (33, 2.5)); tag("Shutters go down with it", (6.1, -17.2), (33, -26)); tag("Sprung contacts", (16.0, -9.0), (33, -11)); tag("Line and\nneutral\nfollow", (-5, -12.2), (-9.3, -30), "center")
    # ---- force
    c = f.add_axes([0.052, 0.075, 0.395, 0.315]); P = P[P[:, 0] > 0.35]; c.plot(P[:, 0], P[:, 1], color=BLUE, lw=2, solid_capstyle="round", label="Pushing in"); O = O[O[:, 0] > 0.03]; c.plot(O[:, 0], np.maximum(-O[:, 1], -2), color=ORANGE, lw=2, solid_capstyle="round", label="Pulling out"); i = P[:, 1].argmax(); q = P[(P[:, 0] > 13.5) & (P[:, 0] < 20)]
    c.axhline(36, color=MUTE, lw=1.5, ls=(0, (6, 4)), zorder=1); c.text(23.8, 36.9, "36 N: the most it may take to pull a plug out (BS 1363-2)", color=MUTE, fontsize=11.5, va="bottom")
    c.annotate(f"{P[i, 1]:.0f} N", (P[i, 0], P[i, 1]), (0, 6), textcoords="offset points", ha="center", fontsize=12.5, fontweight="bold"); c.text(16.7, q[:, 1].max() + 1.6, f"Shutters open: {q[:, 1].max():.1f} N", ha="center", fontsize=12); c.text(7.6, 19.3, "Earth touches", ha="right", fontsize=12); c.text(3.75, 28, "Line and\nneutral touch", ha="right", va="center", fontsize=12); w = O[O[:, 0] < 1.2]; k = w[:, 1].argmin(); c.annotate(f"{-w[k, 1]:.0f} N", (0, -w[k, 1]), (5, 0), textcoords="offset points", va="center", fontsize=12.5, fontweight="bold")
    c.set_xlim(24, 0); c.set_ylim(-3, 48); c.set_yticks([0, 10, 20, 30, 40]); c.set_xticks([20, 15, 10, 5, 0]); c.set_xlabel("Millimetres left to go"); c.set_ylabel("Force, N"); c.spines[["top", "right"]].set_visible(False); c.spines[["left", "bottom"]].set_color("#b5b5b5"); c.yaxis.grid(True, color=GRID, lw=1); c.set_axisbelow(True); c.tick_params(length=0, colors=MUTE); c.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.70), fontsize=12.5)
    c.set_title("Force on the way in and out", loc="left", fontsize=15, fontweight="bold", pad=14)
    # ---- how far off
    X, W = 0.615, 0.372; f.text(0.512, 0.419, "How far off may the hand be?", fontsize=15, fontweight="bold", va="center")
    f.text(0.512, 0.392, "The largest error at which at least 95 of 100 random tries go fully in", fontsize=12.5, color=MUTE, va="center"); ly = 0.364; H = J["hands"]
    for t, col, k in ((0.512, BLUE, "soft"), (0.745, ORANGE, "stiff")): f.patches.append(plt.Rectangle((t, ly - 0.007), 0.011, 0.014, transform=f.transFigure, fc=col, ec="none")); f.text(t + 0.017, ly, f"{k.capitalize()} hand: {H[k]['N_per_m']:,.0f} N/m, {H[k]['Nm_per_rad']:g} N m/rad", fontsize=12, va="center")
    bars(f.add_axes([X, 0.222, W, 0.098]), (("sideways", "Sideways"), ("up", "Up"), ("down", "Down")), T, 1.62, "Shifted, mm"); bars(f.add_axes([X, 0.052, W, 0.130]), (("tilt_top_first", "Top leaning in"), ("tilt_foot_first", "Foot leaning in"), ("turned_sideways", "Turned sideways"), ("roll", "Rolled")), T, 6.48, "Turned, degrees")
    A = J["all_at_once_percent"]; e = "1 mm, 2 degrees"; f.text(0.512, 0.028, f"All of it at once, up to 1 mm and 2°: {A['soft'][e][0]} % go in with the soft hand, {A['stiff'][e][0]} % with the stiff one", fontsize=12, va="center")
    f.text(0.018, 0.968, "UK three-pin plug and wall socket with safety shutters", fontsize=21, fontweight="bold", va="center"); f.text(0.018, 0.938, "Pin and hole sizes from public BS 1363 test reports. Shutters and contacts move by contact alone.", fontsize=13.5, color=MUTE, va="center")
    f.text(0.985, 0.008, "Simulated in MuJoCo; no real plug was measured. A simulation object, not an electrical product.", ha="right", fontsize=10.5, color=MUTE); f.savefig("uk_plug.png", dpi=100)


if __name__ == "__main__": main()
