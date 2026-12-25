"""hatch.py: a deck hatch for robot simulation, as MJCF. A handwheel pulls in three dogs, then the lid swings up on a counterbalanced hinge and stays open.
Metres, kilograms, newtons. Z is up, the hinge is at +Y. Clear opening 600 x 600 mm. General dimensions, no maker's product. Every number a trainer may want to vary is a parameter."""
import math
P0 = dict(lid_mass=37.2, wheel_friction=3.0, wheel_damping=0.4, hinge_friction=2.0, hinge_damping=4.0, spring=60.0, spring_rest=1.60)
IN, WALL, RIM, HY, LID, STROKE, TURN = 0.300, 0.008, 0.160, 0.360, 0.006, 0.026, math.radians(120)     # half opening, wall, coaming height, hinge line, half lid thickness, dog stroke, wheel turn
WR, WH, DZ = 0.150, 0.085, -0.045                                    # wheel radius and height over the lid, height of the dogs under it
STEEL = 7850.0                                                       # kg/m3
g = lambda *v: " ".join(f"{x:.6g}" for x in v)
def solid(s, rho=STEEL):
    """Mass and the three moments of inertia of a full box with half sizes s: what a part of this shape and material really has."""
    x, y, z = (2*v for v in s); m = rho*x*y*z; return m, (m*(y*y + z*z)/12, m*(x*x + z*z)/12, m*(x*x + y*y)/12)
box = lambda n, s, p, m, **k: f'<geom name="{n}" type="box" size="{g(*s)}" pos="{g(*p)}" material="{m}"' + "".join(f' {a}="{b}"' for a, b in k.items()) + "/>"


def mjcf(**over):
    p = dict(P0, **over); o = IN + WALL; c = []; tip = 0.292; L = 0.110; st = 0.0055
    for n, s, q in (("wall_front", (o, WALL/2, RIM/2), (0, -IN - WALL/2, -RIM/2)), ("wall_back", (o, WALL/2, RIM/2), (0, IN + WALL/2, -RIM/2)), ("wall_l", (WALL/2, IN, RIM/2), (-IN - WALL/2, 0, -RIM/2)), ("wall_r", (WALL/2, IN, RIM/2), (IN + WALL/2, 0, -RIM/2))): c.append(box(n, s, q, "coaming"))
    for n, s, q in (("deck_front", (0.55, 0.120, 0.004), (0, -o - 0.120, -RIM - 0.004)), ("deck_back", (0.55, 0.120, 0.004), (0, o + 0.120, -RIM - 0.004)), ("deck_l", ((0.55 - o)/2, o, 0.004), (-(0.55 + o)/2, 0, -RIM - 0.004)), ("deck_r", ((0.55 - o)/2, o, 0.004), ((0.55 + o)/2, 0, -RIM - 0.004))): c.append(box(n, s, q, "deck"))
    zs = DZ + 0.006 + 0.0005 + 0.005                                 # strikers: the dogs stand 0.5 mm below them
    for n, s, q in (("striker_front", (0.040, 0.010, 0.005), (0, -IN + 0.010, zs)), ("striker_l", (0.010, 0.040, 0.005), (-IN + 0.010, 0, zs)), ("striker_r", (0.010, 0.040, 0.005), (IN - 0.010, 0, zs))): c.append(box(n, s, q, "steel"))
    w = 0.345; h = LID; lid = [box("lid_plate", (w, w, h), (0, -HY, h), "lid"), box("grip_l", (0.007, 0.007, 0.022), (-0.075, -HY - 0.295, 2*h + 0.022), "steel"), box("grip_r", (0.007, 0.007, 0.022), (0.075, -HY - 0.295, 2*h + 0.022), "steel"), f'<geom name="grip" type="capsule" size="0.009" fromto="{g(-0.075, -HY - 0.295, 2*h + 0.050, 0.075, -HY - 0.295, 2*h + 0.050)}" material="steel"/>']
    for sx in (-1, 1): lid.append(box(f"knuckle_{sx}", (0.030, 0.018, 0.010), (sx*0.2, -0.012, 0.010), "steel"))
    for x, y in ((0, -0.215), (-0.215, 0), (0.215, 0)): lid.append(box(f"guide_{x:g}_{y:g}", (0.018, 0.018, -DZ/2 + 0.004), (x, -HY + y, DZ/2 - 0.004), "lid", contype=0, conaffinity=0))      # what carries the dogs, looks only
    dogs = ""; eq = ""
    for n, ax, y in (("front", (0, -1, 0), 1), ("l", (-1, 0, 0), 0), ("r", (1, 0, 0), 0)):
        s = [0.012]*3; s[1 if y else 0] = L/2; s[2] = 0.006; e = [a*(tip - L/2) for a in ax]; dm, di = solid(s)
        dogs += f'''
        <body name="dog_{n}" pos="{g(0, -HY, DZ)}"><inertial mass="{dm:.6g}" pos="{g(*e)}" diaginertia="{g(*di)}"/>
          <joint name="dog_{n}" type="slide" axis="{g(*(-a for a in ax))}" range="-0.001 {STROKE + 0.002:.6g}" damping="20" armature="0.05"/>{box("dog_" + n, s, e, "steel")}</body>'''
        eq += f'\n    <joint name="dog_{n}_follows_wheel" joint1="dog_{n}" joint2="wheel" polycoef="0 {STROKE/TURN:.6g} 0 0 0" solref="0.004 1"/>'
    N = 20; pt = lambda i: (WR*math.cos(2*math.pi*i/N), WR*math.sin(2*math.pi*i/N), WH); wheel = "".join(f'<geom name="rim_{i}" type="capsule" size="0.011" fromto="{g(*pt(i), *pt(i + 1))}" material="wheel"/>' for i in range(N))
    wheel += "".join(f'<geom name="spoke_{i}" type="capsule" size="0.008" fromto="{g(0, 0, WH - 0.012, *pt(i*20/3 + 0))}" material="wheel"/>' for i in range(3)) + f'<geom name="stem" type="cylinder" size="0.016" fromto="0 0 0.002 0 0 {WH - 0.004:.6g}" material="steel"/>'
    I = p["lid_mass"]; return f'''<mujoco model="deck_hatch">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default><geom friction="0.5 0.005 0.0001" solref="0.004 1"/></default>
  <asset><material name="coaming" rgba="0.55 0.60 0.63 1"/><material name="deck" rgba="0.33 0.38 0.41 1"/><material name="lid" rgba="0.80 0.82 0.82 1"/><material name="steel" rgba="0.30 0.32 0.34 1"/><material name="wheel" rgba="0.78 0.16 0.12 1"/></asset>
  <worldbody>
    <body name="coaming" pos="0 0 {RIM + 0.008:.6g}">
      {chr(10).join("      " + x for x in c).strip()}
      <body name="lid" pos="0 {HY} 0">
        <inertial mass="{I:.6g}" pos="0 {-HY} {LID:.6g}" diaginertia="{g(I*0.0397, I*0.0397, I*0.0794)}"/>
        <joint name="hinge" type="hinge" axis="-1 0 0" range="0 1.75" frictionloss="{p["hinge_friction"]:.6g}" damping="{p["hinge_damping"]:.6g}" stiffness="{p["spring"]:.6g}" springref="{p["spring_rest"]:.6g}"/>
        <site name="grip" pos="{g(0, -HY - 0.295, 2*LID + 0.050)}" size="0.004" rgba="0 0 0 0"/>
        {chr(10).join("        " + x for x in lid).strip()}
        <body name="wheel" pos="{g(0, -HY, 2*LID)}"><inertial mass="2.4" pos="0 0 0.07" diaginertia="0.018 0.018 0.034"/>
          <joint name="wheel" type="hinge" axis="0 0 1" range="0 {TURN:.6g}" frictionloss="{p["wheel_friction"]:.6g}" damping="{p["wheel_damping"]:.6g}" armature="0.02"/>
          {wheel}</body>{dogs}
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="coaming" body2="lid"/><exclude body1="dog_front" body2="dog_l"/><exclude body1="dog_front" body2="dog_r"/><exclude body1="dog_l" body2="dog_r"/></contact>
  <equality>{eq}
  </equality>
</mujoco>
'''


if __name__ == "__main__": open("deck_hatch.xml", "w").write(mjcf())
