"""solar_clamp.png: the clamp cut through its bolt, the module on its piece of tracker, and the yaw curve of the tolerance table. Needs tests.json."""
import json, math
import numpy as np, mujoco as mj, solar_clamp as sc
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = sc.sizes(); INK, GREY, BLUE, ORANGE = "#1d2329", "#5b626a", "#1f6fd1", "#d9661c"
EXTRA = dict(cut=(.93, .56, .22), cut2=(.55, .60, .66), pane=(.55, .74, .78), film=(.10, .12, .20))


def scene(parts, light=(-.35, -.5, .8)):
    A, G = [], []
    for q in parts:
        q = dict(q, hit=False)
        if q["kind"] == "mesh": A.append(f'<mesh name="{q["name"]}" vertex="{sc.mm(q["v"])}" face="{" ".join(map(str, q["f"].ravel()))}" inertia="shell"/>')
        G.append(sc.geom(q))
    m = "".join(f'<material name="{n}" rgba="{sc.g(*c, 1)}" specular="{.6 if n in ("alu", "clamp", "steel", "zinc", "bolt") else .1}" shininess="0.5"/>' for n, c in dict(sc.COLORS, **EXTRA).items()); L = " ".join(map(str, light)); D = " ".join(str(-v) for v in light)
    return f'''<mujoco><compiler angle="radian"/><statistic extent="1" center="0 0 0"/><visual><map znear="0.01" zfar="40"/><global offwidth="2400" offheight="1800"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.40 0.40 0.40" diffuse="0.42 0.42 0.42" specular="0.15 0.15 0.15"/></visual>
<default><default class="look"><geom contype="0" conaffinity="0" group="1"/></default></default><asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>{m}{"".join(A)}</asset>
<worldbody><light pos="{L}" dir="{D}" diffuse="0.45 0.45 0.45" castshadow="true"/>{"".join(G)}</worldbody></mujoco>'''


def shot(parts, look, dist, az, el, w, h, fov=30, light=(-.35, -.5, .8)):
    m = mj.MjModel.from_xml_string(scene(parts, light)); m.vis.global_.fovy = fov; d = mj.MjData(m); mj.mj_forward(m, d); c = mj.MjvCamera(); c.lookat[:] = np.array(look)/1e3; c.distance = dist/1e3; c.azimuth = az; c.elevation = el
    with mj.Renderer(m, h, w) as r: r.update_scene(d, c); im = r.render().copy()
    a, e = math.radians(az), math.radians(el); f = np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)]); right = np.array([math.sin(a), -math.cos(a), 0]); up = np.cross(right, f); eye = np.array(look) - dist*f; k = h/2/math.tan(math.radians(fov)/2)
    def pixel(v): u = np.array(v, float) - eye; return w/2 + k*(u@right)/(u@f), h/2 - k*(u@up)/(u@f)
    return im, pixel


def cut_parts(y0=-200.0, far=140.0):
    """Everything behind the plane y = y0, which goes through the axis of bolt 1; what is cut is coloured."""
    xj = -P["XJ"]; face = -P["W"]/2; other = xj - P["GAP"]/2; T = []; flat = lambda n, ring, mat, d=.12: T.append(sc.mesh(n, *sc.loft([[(x, y, z) for x, z in ring] for y in (y0 - d, y0)]), mat)); rect = lambda a, b, c, d: [(a, c), (b, c), (b, d), (a, d)]
    T += [sc.mesh("own", *sc.bar(P, "left", y0, y0 + far + 900)), sc.mesh("next", *sc.bar(P, "right", y0, y0 + far + 900, x0=other))]; k = 1; ring = sc.FRAME[:k + 1] + [sc.HOLLOW[0], sc.HOLLOW[3], sc.HOLLOW[2], sc.HOLLOW[1], sc.HOLLOW[0]] + sc.FRAME[k:]
    flat("own_cut", [(face + a, z) for a, z in ring], "cut"); flat("next_cut", [(other - a, z) for a, z in ring], "cut")
    for n, s, x in (("own", 1, face), ("next", -1, other)):
        T.append(sc.box(n + "_pane", x + 2*s, x + 330*s, y0, y0 + 1040, P["BACK"], P["GLASS_TOP"], "glass")); g = P["GLASS"]
        for m, a, b in (("back", P["BACK"], P["BACK"] + g), ("film", P["BACK"] + g, P["GLASS_TOP"] - g), ("front", P["GLASS_TOP"] - g, P["GLASS_TOP"])): flat(f"{n}_{m}", rect(*sorted((x + 2*s, x + 330*s)), a, b), "film" if m == "film" else "pane")
        for j in range(1, 9): T.append(sc.box(f"{n}_line_{j}", *sorted((x + 16*s, x + 330*s)), y0 + 40 + 106.2*j, y0 + 41.4 + 106.2*j, P["GLASS_TOP"], P["GLASS_TOP"] + .06, "line"))
        T.append(sc.box(f"{n}_long", *sorted((x + (P["W"]/2 - 424)*s, x + (P["W"]/2 - 422)*s)), y0, y0 + 1040, P["GLASS_TOP"], P["GLASS_TOP"] + .06, "line"))
    for i, y in ((1, -200), (2, 200)):
        for q in sc.clamp_parts(P, i): lo, hi = [np.array(q[a], float) + (xj, y, P["H"]) for a in ("lo", "hi")]; lo[1] = max(lo[1], y0); T.append(dict(q, lo=tuple(lo), hi=tuple(hi))); i == 1 and flat(q["name"] + "_cut", rect(lo[0], hi[0], lo[2], hi[2]), "cut2")
        for q in sc.bolt_parts(P, i):
            if q["kind"] == "mesh": T.append(dict(q, v=q["v"] + (xj, y, P["H"] + P["PLATE"])))
    T.append(sc.mesh("rail", *sc.rail_look(P, xj, y0), "zinc")); w = P["RAIL_W"]/2; flat("rail_cut", [(xj - w, -22), (xj - w, 0), (xj + w, 0), (xj + w, -22), (xj + w - 2, -22), (xj + w - 2, -2), (xj - w + 2, -2), (xj - w + 2, -22)], "cut2")
    R = P["TUBE_D"]/2; zt = -P["RAIL_H"] - R; ringx = lambda x, r: [(x, r*math.cos(a), zt + r*math.sin(a)) for a in np.linspace(0, 2*math.pi, 64, endpoint=False)]; T.append(sc.mesh("tube", *sc.loft([ringx(-1000, R), ringx(-300, R)]), "steel")); T.append(sc.mesh("nut", *sc.hexagon(xj, 13/math.sqrt(3), 6.5, y=-200, z=-2 - 6.5 - 1.6), "bolt")); return T


def whole():
    T = sc.tracker_parts(P) + sc.module_parts(P); T = [q for q in T if not (q["kind"] == "mesh" and q["hit"]) and q.get("look") is not False and not q["name"].startswith(tuple(f"{s}_" for s in sc.SIDES)) and not any(q["name"].endswith(e) for e in ("_flange", "_wall", "_chamber", "_lip", "_near", "_far", "_middle") if q["kind"] == "box" and not q["name"].startswith("box_"))]
    for i, (s, r) in sc.CLAMPS.items():
        at = np.array([s*P["XJ"], r*P["B"]/2, P["H"]]); T += [dict(q, lo=tuple(np.array(q["lo"]) + at), hi=tuple(np.array(q["hi"]) + at)) for q in sc.clamp_parts(P, i)] + [dict(q, v=q["v"] + at + (0, 0, P["PLATE"])) for q in sc.bolt_parts(P, i) if q["kind"] == "mesh"]
    return T


if __name__ == "__main__":
    J = json.load(open("tests.json")); N = J["measured"]; val = lambda n: next(r["value"] for r in J["results"] if r["test"].startswith(n)); plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY}); xj = -P["XJ"]
    big, px = shot(cut_parts(), (xj + 8, -200, -8), 480, 78, -15, 1920, 1620, 24, (-.5, -.9, .9)); small, _ = shot(whole(), (40, 60, -20), 4300, 122, -30, 1500, 1000, 30, (-1.2, -1.6, 3))
    f = plt.figure(figsize=(16, 9.4), facecolor="white"); a = f.add_axes([0, .045, .60, .87]); a.imshow(big); a.axis("off"); h, w = big.shape[:2]
    def tag(text, at, to, ha="left", color=INK, line=GREY): x, y = px(at); a.annotate(text, (x, y), (to[0]*w, to[1]*h), fontsize=12.5, color=color, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=line, lw=1.1, shrinkA=3, shrinkB=0)); a.plot([x], [y], "o", ms=4.5, color=line)
    W_ = "white"; tag(f"M8 bolt, {val('bolt torque'):.0f} Nm\nclamp force {val('clamp force it gives'):,.0f} N", (xj - 3, -200, 46), (.045, .115), color=W_, line=W_); tag("Clamp reaches 11.5 mm\nover the frame, 10 needed", (-640.6, -200, 38), (.60, .115), color=W_, line=W_)
    tag("Glass 2.0 + 2.0 mm", (-585, -200, 30.5), (.76, .215), color=W_, line=W_); tag("Frame 30 x 35 mm,\nsection of the data sheet", (-641.5, -200, 12), (.685, .40)); tag("Module that lies\nthere already", (-694, -200, 28), (.03, .43)); tag("Rail, 2 mm steel", (xj + 51.5, -200, -12), (.74, .555)); tag("Tube, 125 mm", (xj + 78, -60, -100), (.74, .685))
    b = f.add_axes([.60, .455, .40, .47]); b.imshow(small); b.axis("off"); b.text(.5, .985, "2,384 x 1,303 mm, 37.9 kg", transform=b.transAxes, ha="center", va="top", fontsize=12.5); T = [q for q in N["tolerance"] if q["error"] == "yaw"]; x = [0] + [q["value"] for q in T]; c = f.add_axes([.665, .115, .315, .295]); c.plot(x, [100] + [100*q["any_grip"]/q["tries"] for q in T], color=GREY, lw=2, marker="o", ms=4.5); c.plot(x, [100] + [100*q["reached"]/q["tries"] for q in T], color=ORANGE, lw=2.6, marker="o", ms=5.5)
    c.set_xlim(0, 2.05); c.set_ylim(0, 108); c.set_yticks([0, 50, 100]); c.set_xticks([0, .5, 1, 1.5, 2]); c.set_xlabel("Module turned when it is let down, degrees"); c.set_ylabel("Tries out of 100"); c.spines[["top", "right"]].set_visible(False); c.grid(axis="y", color="#e9ebee"); c.set_axisbelow(True); c.text(.62, 30, "clamp holds 10 mm or more", color=ORANGE, fontsize=11.5); c.text(.80, 87, "clamp grips at all", color=GREY, fontsize=11.5); c.set_title("Let down, slid home, let go", loc="left", fontsize=13, fontweight="bold")
    f.text(.018, .955, "A 37.9 kg solar module on its tracker rail, cut through the clamp", fontsize=17, fontweight="bold", va="center"); f.text(.018, .022, "Simulated in MuJoCo; no real module was measured. Module sizes from a public data sheet, clamp and tracker partly estimated (see README).", fontsize=10, color=GREY); f.savefig("solar_clamp.png", dpi=100)
