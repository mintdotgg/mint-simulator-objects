"""toaster.py: a two-slice toaster for MuJoCo whose slots take a slice of bread that arrives off line, and the slice.
  python toaster.py                                             writes toaster.xml: toaster, slice, table
  python toaster.py --slots-only --width 36 --length 138 --pitch 54 --depth 82     prints only the contact shapes of the slots, to paste into your own toaster (origin: middle of the slots, at the height of the rim)
All sizes in millimetres. Origin of toaster.xml: middle of the toaster on the table, slots along X, lever at +X, Z up. [E] marks an estimate."""
import argparse, math

SIZE = (250.0, 150.0, 180.0)          # length, width, height
SLOT = dict(width=34.0, length=135.0, pitch=54.0, depth=82.0, lip=5.0, cage=29.0, flare=14.0)   # opening; distance between the slots; rim to carriage; radius of the rolled edge; room between the wires; height of their sloped tops
SLICE = (114.0, 114.0, 13.0)          # wide, high, thick: a slice of sandwich bread
TRAVEL = 58.0                         # way of the lever
SPRING = (4.0, 7.5)                   # [E] force of the lever's spring at the top and at the bottom, N
DAMP = 10.0                           # [E] damping of the lever, N s/m: the slice hops, but stays in
MAGNET = 15.0                         # [E] holding force of the electromagnet, N
MASS = dict(body=1.25, lever=0.09, slice=0.032)            # [E] kg; the slice is its volume at 0.19 g/cm3
MU = dict(slot=0.5, bread=0.5, feet=0.9, lever=0.5)        # [E] friction; MuJoCo takes the larger value of the two shapes that touch
SOFT = 'solref="0.009 2" solimp="0.2 0.8 0.006" solmix="1000"'       # [E] the edge of a slice gives way under a push, but stops a slice that falls; measured numbers in the README
MESHES = ("body_white", "body_dark", "body_wire", "body_grey", "body_rubber", "lever_grey", "lever_wire", "slice_crumb", "slice_crust")
LOOK = dict(white="0.90 0.90 0.88", grey="0.62 0.64 0.65", dark="0.05 0.05 0.055", wire="0.55 0.55 0.56", rubber="0.1 0.1 0.1", crust="0.60 0.34 0.13", crumb="0.93 0.84 0.66", wood="0.80 0.66 0.47")
mm = lambda *v: " ".join(f"{x / 1000:.6g}" for x in v)
def size(S): return max(SIZE[0], S["length"] + 115), max(SIZE[1], S["pitch"] + S["width"] + 2 * S["lip"] + 45), SIZE[2]          # longer or wider slots: a longer or wider toaster


def box(c, h, a=""): return f'<geom type="box" pos="{mm(*c)}" size="{mm(*h)}" {a}/>'
def rod(p, q, r, a=""): return f'<geom type="capsule" fromto="{mm(*p)} {mm(*q)}" size="{mm(r)}" {a}/>'


def slot(S, y=0.0, rim=0.0, mu=None):
    """the contact shapes of one slot: a rolled edge all round (four rods), the sloped tops of the guide wires, the wires as two flat plates, the two ends"""
    f = f'class="contact" friction="{MU["slot"] if mu is None else mu} 0.005 0.0001"'; w, l, r = S["width"] / 2, S["length"] / 2, S["lip"]; c = min(S["cage"], S["width"]) / 2; low = -(S["depth"] + TRAVEL + 6); z1, z2 = -r, -r - S["flare"]; T = 3.0; o = []
    for s in (-1, 1):
        o += [rod((-l - r, y + s * (w + r), rim - r), (l + r, y + s * (w + r), rim - r), r, f), rod((s * (l + r), y - w - r, rim - r), (s * (l + r), y + w + r, rim - r), r, f)]
        d = math.hypot(w - c, z1 - z2); e = math.atan2(w - c, z1 - z2) / 2; n = (z1 - z2) / d, (w - c) / d                      # the slope: its face runs from (w, z1) to (c, z2); n points away from the slot and down
        o.append(f'<geom type="box" pos="{mm(0, y + s * ((w + c) / 2 + n[0] * T), rim + (z1 + z2) / 2 - n[1] * T)}" size="{mm(l + r, T, d / 2)}" quat="{math.cos(e):.6g} {-s * math.sin(e):.6g} 0 0" {f}/>')
        o += [box((0, y + s * (c + T), rim + (z2 + low) / 2), (l + r, T, (z2 - low) / 2), f), box((s * (l + T), y, rim + (low - r) / 2), (T, w + r, (-r - low) / 2), f)]
    return "\n".join(o)


def slots(S=SLOT, rim=SIZE[2], n=2, mu=None): return "\n".join(slot(S, (i - (n - 1) / 2) * S["pitch"], rim, mu) for i in range(n))


def plain(S=SLOT, rim=SIZE[2], n=2, mu=None):
    """for comparison: the same openings from plain boxes, with square edges and straight walls"""
    f = f'class="contact" friction="{MU["slot"] if mu is None else mu} 0.005 0.0001"'; w, l, h = S["width"] / 2, S["length"] / 2, (S["depth"] + TRAVEL + 6) / 2; W = size(S)[1] / 2 - 8; m = [(i - (n - 1) / 2) * S["pitch"] for i in range(n)]; e = [-W] + [q for y in m for q in (y - w, y + w)] + [W]
    return "\n".join([box((0, (a + b) / 2, rim - h), (l + 8, (b - a) / 2, h), f) for a, b in zip(e[::2], e[1::2])] + [box((s * (l + 4), 0, rim - h), (4, W, h), f) for s in (-1, 1)])


def bread(mu=None, kind="round"):
    """a slice: a flat box with a rod of its own thickness along every edge; it gives way a little where it is touched"""
    W, H, T = SLICE; f = f'class="contact" friction="{MU["bread"] if mu is None else mu} 0.005 0.0001"'; r = T / 2; w, h = W / 2 - r, H / 2 - r
    if kind == "box": return box((0, 0, 0), (W / 2, r, H / 2), f)
    f += " " + SOFT; return "\n".join([box((0, 0, 0), (w, r, h), f)] + [q for s in (-1, 1) for q in (rod((-w, 0, s * h), (w, 0, s * h), r, f), rod((s * w, 0, -h), (s * w, 0, h), r, f))])


def cover(S=SLOT, whole=True):
    """the housing: bottom, feet, two ends, and beside the slots a closed top"""
    L, W, H = size(S); f = 'class="contact" friction="0.4 0.005 0.0001"'; a = S["length"] / 2 + S["lip"]; b = S["pitch"] / 2 + S["width"] / 2 + S["lip"]; m = S["pitch"] / 2 - S["width"] / 2 - S["lip"]; o = [box((0, 0, 17), (L / 2 - 14, W / 2 - 8, 5), f)]
    o += [f'<geom type="cylinder" pos="{mm(i * (L / 2 - 33), j * (W / 2 - 25), 6)}" size="{mm(11, 6)}" class="contact" friction="{MU["feet"]} 0.005 0.0001"/>' for i in (-1, 1) for j in (-1, 1)]
    o += [box((s * (a + L / 2) / 2, 0, (H + 12) / 2), ((L / 2 - a) / 2, W / 2 - 14, (H - 12) / 2), f) for s in (-1, 1)]
    if whole: o += [box((0, s * (b + W / 2) / 2, (H + 12) / 2), (a, (W / 2 - b) / 2, (H - 12) / 2), f) for s in (-1, 1)] + ([box((0, 0, H - 8), (a, m, 8), f)] if m > 0.2 else [])
    return "\n".join(o)


def looks(part, *names): return "\n".join(f'<geom class="look" mesh="{part}_{n}" material="{n}"/>' for n in names)


def toaster(S=SLOT, mu=None, kind="lips", visual=True, free=True):
    """the toaster as one body; kind "plain" is the comparison"""
    L, W, H = size(S); up = H - S["depth"]; k = (SPRING[1] - SPRING[0]) / (TRAVEL / 1000); m = MASS["body"]; I = " ".join(f"{m / 12 * (b * b + c * c) / 1e6:.5g}" for b, c in ((W, H), (L, H), (L, W))); f = f'class="contact" friction="{MU["slot"] if mu is None else mu} 0.005 0.0001"'; x = L / 2 - 22; NL = "\n"
    return f'''<body name="toaster">
{'<freejoint name="toaster_free"/>' if free else ''}
<inertial pos="0 0 0.085" mass="{m}" diaginertia="{I}"/>
{looks("body", "white", "dark", "wire", "grey", "rubber") if visual else ''}
{cover(S, kind == "lips")}
{slots(S, H, 2, mu) if kind == "lips" else plain(S, H, 2, mu)}
<geom name="magnet" type="box" pos="{mm(x, 0, up - TRAVEL - 4)}" size="{mm(6, 6, 2)}" class="contact" contype="0" conaffinity="0"/>
<body name="lever">
<inertial pos="{mm(40, 0, up)}" mass="{MASS['lever']}" diaginertia="0.00006 0.0004 0.0004"/>
<joint name="lever" type="slide" axis="0 0 -1" range="0 {(TRAVEL + 2) / 1000:.5g}" stiffness="{k:.4g}" springref="{-SPRING[0] / k:.5g}" damping="{DAMP:g}" frictionloss="0.2" armature="0.01" solreflimit="0.004 1" solimplimit="0.95 0.99 0.0005"/>
{looks("lever", "grey", "wire") if visual else ''}
{NL.join(box((0, s * S["pitch"] / 2, up - 4), (S["length"] / 2 - 3, 7, 4), f) for s in (-1, 1))}
<geom name="lever_knob" type="box" pos="{mm(L / 2 + 13, 0, up + 22)}" size="{mm(11, 22, 7)}" class="contact" friction="{MU['lever']} 0.005 0.0001"/>
<body name="armature" pos="{mm(x, 0, up)}"><geom name="armature" type="box" size="{mm(5, 5, 2)}" class="contact" contype="0" conaffinity="0" mass="0.004"/></body>
</body>
</body>'''


def a_slice(name="slice", pos=(0, 0, 0), quat="1 0 0 0", mu=None, kind="round", visual=True):
    m = MASS["slice"]; W, H, T = SLICE; I = " ".join(f"{m / 12 * (b * b + c * c) / 1e6:.5g}" for b, c in ((T, H), (W, H), (W, T)))
    return f'''<body name="{name}" pos="{mm(*pos)}" quat="{quat}">
<freejoint name="{name}_free"/>
<inertial pos="0 0 0" mass="{m}" diaginertia="{I}"/>
{looks("slice", "crumb", "crust") if visual else ''}
{bread(mu, kind)}
</body>'''


def model(bodies, visual=True, more=""):
    a = "" if not visual else "<asset>\n" + "\n".join(f'<material name="{n}" rgba="{c} 1" specular="0.3" shininess="0.4"/>' for n, c in LOOK.items()) + "\n" + "\n".join(f'<mesh name="{n}" file="{n}.obj"/>' for n in MESHES) + "\n</asset>"
    s = f'''<mujoco model="toaster">
<!-- made by toaster.py; metres; origin: middle of the toaster on the table, slots along X, lever at +X -->
<compiler angle="radian" meshdir="meshes" autolimits="true"/>
<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<default>
<default class="look"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default>
<default class="contact"><geom group="{3 if visual else 0}" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="{'0.2 0.6 1 0.35' if visual else '0.78 0.80 0.82 1'}" mass="0"/></default>
</default>
{a}
<worldbody>
{'<light pos="0.4 -0.6 1.2" dir="-0.3 0.45 -1" diffuse="0.7 0.7 0.7"/><light pos="-0.6 0.3 1.0" dir="0.5 -0.2 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>' if visual else ''}
<geom name="table" type="plane" size="0.6 0.4 0.01" friction="0.6 0.005 0.0001"{' material="wood"' if visual else ''}/>
{bodies}
</worldbody>
<contact><pair geom1="magnet" geom2="armature" condim="1" solref="0.004 1" solimp="0.95 0.99 0.0005"/></contact>
<actuator><adhesion name="magnet" body="armature" ctrlrange="0 1" gain="{MAGNET:g}"/></actuator>
<sensor><jointpos name="lever" joint="lever"/></sensor>
{more}
</mujoco>'''
    return "\n".join(q for q in s.splitlines() if q.strip()) + "\n"


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--slots-only", action="store_true"); a.add_argument("--out", default="toaster.xml"); a.add_argument("--slots", type=int, default=2)
    for k, v in SLOT.items(): a.add_argument("--" + k, type=float, default=v)
    a = a.parse_args(); S = {k: getattr(a, k) for k in SLOT}
    if a.slots_only: print(slots(S, 0.0, a.slots).replace('class="contact"', 'condim="4"'))
    else:
        v = S == SLOT          # meshes/ belongs to the standard size; other sizes show their contact shapes
        open(a.out, "w").write(model(toaster(S, visual=v) + "\n" + a_slice(pos=(-10, -size(S)[1] / 2 - 125, SLICE[2] / 2 + 0.5), quat="0.69631 0.69631 0.12311 0.12311", visual=v), v)); print("wrote", a.out)
