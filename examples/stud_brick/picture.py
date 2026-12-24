"""picture.py: stud_brick.png. Left: the brick between the pads, and one that shows its underside. Right: the pull that the two grasps stand, by collision shape (grasp.json, tests_ovphysx.json)."""
import json, math, sys, numpy as np, mujoco as mj, stud_brick as sb, grasp as gr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = sb.SIZE[16]; f = lambda *v: sb.g(*(x/1000 for x in v))


def render(bodies, brick, look, dist, az, el, w, h, group=(1, 1, 1, 0), extra="", fovy=30):
    x = sb.world(brick, bodies, floor=False, extra=extra).replace("<worldbody>", f'<statistic extent="0.15" center="0 0 0"/><visual><map znear="0.01" zfar="60"/><global offwidth="{w}" offheight="{h}" fovy="{fovy}"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.46 0.46 0.46" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05"/></visual>\n  <worldbody><light directional="true" pos="-0.18 -0.30 0.50" dir="0.30 0.50 -0.95" diffuse="0.62 0.62 0.62" specular="0.2 0.2 0.2" castshadow="true"/><geom type="plane" size="4 4 0.01" rgba="1 1 1 1" contype="0" conaffinity="0"/>', 1)
    m = mj.MjModel.from_xml_string(x); d = mj.MjData(m); mj.mj_forward(m, d); c = mj.MjvCamera(); c.lookat[:] = np.array(look)/1000; c.distance = dist/1000; c.azimuth = az; c.elevation = el; o = mj.MjvOption(); o.geomgroup[:] = 0
    for i, v in enumerate(group): o.geomgroup[i] = v
    with mj.Renderer(m, h, w) as r: r.update_scene(d, c, o); return r.render().copy()


def pads(y, z0, rgba="0.24 0.25 0.27 1", h=34):
    """The two finger pads, faces at +-y, lower edge at z0 (mm)."""
    o = ""
    for sg in (-1, 1):
        o += f'<geom type="box" size="{f(gr.PAD_W/2, 1.5, h/2)}" pos="{f(0, sg*(y + 1.5), z0 + h/2)}" rgba="{rgba}" contype="0" conaffinity="0"/>'
    return o


def color_pieces(x, pre):
    """Every convex piece in a colour of its own."""
    import re, colorsys; n = [0]
    def one(m): n[0] += 1; r, g_, b = colorsys.hls_to_rgb((n[0]*0.381966) % 1, 0.62, 0.55); return re.sub(r'(material="\w+"|group="3")', f'group="0" rgba="{r:.3f} {g_:.3f} {b:.3f} 1"', m.group(0))
    return re.sub(rf'<geom name="{pre}(?!look)[^>]*>', one, x)


if __name__ == "__main__":
    views = "--views" in sys.argv; b = sb.Brick(16); half = S["P"]/2 + S["SD"]/2
    if views:                                                          # look at it from every side before believing a test
        V = []
        for az, el, up in ((40, -35, 0), (130, -20, 0), (215, -35, 0), (0, -8, 0), (40, -40, math.pi), (150, -70, math.pi), (90, -12, math.pi), (300, -30, math.pi)):
            V.append(render(lambda: b.body("a", (0, 0, 0 if not up else S["H"] + S["SH"]), (up, 0, 0), free=False), b, (0, 0, 11), 190, az, el, 640, 480))
        xs = sb.Brick(16); C = []
        for az, el, up in ((40, -35, 0), (40, -50, math.pi), (150, -75, math.pi), (90, -10, math.pi)):
            class B2(sb.Brick):
                def geoms(s, pre="a_", mat="a"): return color_pieces(super().geoms(pre, mat), pre)
            q = B2(16); C.append(render(lambda: q.body("a", (0, 0, 0 if not up else S["H"] + S["SH"]), (up, 0, 0), free=False), q, (0, 0, 11), 190, az, el, 640, 480, group=(1, 0, 0, 0)))
        plt.imsave("views.png", np.vstack([np.hstack(V[:4]), np.hstack(V[4:]), np.hstack(C)])); sys.exit()
    D = json.load(open("grasp.json")); med = lambda s, h, t: [x["pull"] for x in D if (x["shape"], x["grasp"], x["pad"], x["travel"], x["mu"]) == (s, h, "sprung", t, 0.45)]; ov = next(r["value"] for r in json.load(open("tests_ovphysx.json"))["results"] if str(r.get("measured", "")).startswith("pull in OvPhysX"))
    big = render(lambda: b.body("a", (0, 0, 0), (0, 0, math.radians(0)), free=False) + b.body("b", (74, -22, S["W"]/2), (math.radians(-90), math.radians(-24), 0), free=False), b, (43, -5, 17), 242, 128, -27, 1500, 1240, extra=pads(half, S["H"] + 1.2, h=32))
    class Pieces(sb.Brick):
        def geoms(s, pre="a_", mat="a"): return color_pieces(super().geoms(pre, mat), pre)
    q = Pieces(16); bx = sb.Brick(16, shape="box"); small = [render(lambda: bx.body("a", free=False), bx, (0, 0, 19), 150, 128, -20, 760, 460, extra=pads(S["W"]/2, S["H"] + 1.2, h=22)), render(lambda: q.body("a", free=False), q, (0, 0, 19), 150, 128, -20, 760, 460, group=(1, 0, 0, 0), extra=pads(half, S["H"] + 1.2, h=22))]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": "#1f2328", "axes.labelcolor": "#1f2328"}); F = plt.figure(figsize=(16, 8.4), facecolor="white")
    a = F.add_axes((0.0, 0.03, 0.56, 0.94)); a.imshow(big); a.axis("off")
    c = F.add_axes((0.60, 0.375, 0.385, 0.335)); col = {"sides": "#2a78d6", "studs": "#eb6834"}; w = 0.24; GR = (("box", 12.9, "one box", "pads give 12.9 mm"), ("true", 12.9, "51 convex pieces", "pads give 12.9 mm"), ("true", 12.5, "51 convex pieces", "pads give 12.5 mm"))
    for i, (s, t, n1, n2) in enumerate(GR):
        for j, h in enumerate(("sides", "studs")):
            v = med(s, h, t); x = i + (j - 0.5)*(w + 0.03); m = float(np.median(v)); c.bar(x, m, w, color=col[h], label={"sides": "held by its long sides", "studs": "pinched at its studs"}[h] if i == 0 else None); c.plot([x, x], [min(v), max(v)], color="#1f2328", lw=1.6); c.text(x, max(v) + 0.5, f"{m:.1f}", ha="center", va="bottom", fontsize=14, fontweight="bold")
    c.set_xlim(-0.5, 2.5); c.set_ylim(0, 21.5); c.set_xticks([]); c.set_yticks([0, 5, 10, 15, 20]); c.tick_params(length=0, colors="#5b626a"); c.grid(axis="y", color="#e9ebee"); c.set_axisbelow(True); c.spines[["top", "right", "left"]].set_visible(False); c.spines["bottom"].set_color("#b8bec5"); c.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, fontsize=12.5, handlelength=1.0, handleheight=1.0, columnspacing=1.6)
    F.text(0.585, 0.945, "Pull that the grasp withstands, N", fontsize=17.5, fontweight="bold"); F.text(0.585, 0.800, "20 N a finger, friction 0.45, sprung pads. Over the studs the brick is\nonly 25.4 mm wide: with pads that give more than half of that (12.7 mm)\nthe jaws are fully shut before the pads press hard, and the pinch is weak.\nA box has no narrow place, so it hides this.", fontsize=12, color="#5b626a", linespacing=1.4)
    for i, (s, t, n1, n2) in enumerate(GR): k = F.add_axes((0.6037 + 0.1283*i, 0.185, 0.121, 0.165)); k.imshow(small[s == "true"]); k.axis("off"); F.text(0.6642 + 0.1283*i, 0.118, n1 + "\n" + n2, ha="center", fontsize=12, linespacing=1.4)
    o = {k: float(np.median(v)) for k, v in ov.items()}
    F.text(0.585, 0.020, f"Simulated in MuJoCo; median of 20 random offsets, thin line: lowest to highest.\nOvPhysX, 10 offsets, pinched at the studs: {o['box sprung studs']:.1f}, {o['true sprung studs']:.1f} and {o['true sprung 12.5 mm studs']:.1f} N. Pad spring (0.4 N/mm), travel\nand squeeze are assumptions. No real brick or gripper was measured.", fontsize=9.6, color="#5b626a", linespacing=1.5)
    F.savefig("stud_brick.png", dpi=100, facecolor="white")
