"""
Build a MuJoCo model (MJCF) of the HipV5 digitigrade biped for RL balance and locomotion.

Inputs : cad_stl/*.stl   parts exported from HipV5.FCStd (CAD frame, millimetres)
Outputs: hipv5.xml, assets/*.stl (parts re-expressed in each body's frame, metres)

Frames
  CAD    : x right(+)/left(-), y forward, z up, hips centred on x = 95.
  MuJoCo : x forward, y left, z up.   (x,y,z)_mj = (y, -x, z)_cad / 1000

Kinematic tree (per leg)
  torso
   +- hip_roll_{L,R}  hinge about x (fwd)   motor 1, under the pelvis box, swings the whole leg out/in
       +- thigh_{L,R} hinge about y (left)  motor 2, upper servo in the hip box, leg fwd/back
           +- shank_{L,R} hinge about y     motor 3, lower servo in the hip box, drives the knee through
                                            a lever + belt + pulley (abstracted: actuator gear + joint armature)
              foot: rigid geometry of the shank (no ankle joint)

Sign conventions (right-hand rule about the joint axis)
  hip_roll : +q moves the foot to +y (left). Left leg: + = abduction (out). Right leg: + = adduction (in).
  hip_pitch: +q = leg swings backward (extension), -q = forward (flexion).
  knee     : q = bend angle. 0 = thigh and shank collinear (straight), + = shank folds back. pi = fully folded.
             The CAD pose is q = KNEE_CAD_BEND (46.8 deg).

Edit the PARAMETERS block and rerun:  python build_mjcf.py

How the script works (it runs top to bottom, there is no main function)
  1. PARAMETERS      measured masses, servo torques, servo stiffness, joint limits, timestep.
  2. Geometry        joint centres in CAD coordinates (ORIGIN) and the CAD -> MuJoCo axis conversion.
  3. Meshes          each CAD part in PARTS is moved into the frame of the body it belongs to and saved to
                     assets/; it becomes a visual geom that carries the part's mass.
  4. Bodies          leg() writes the XML for one leg: hip_roll -> thigh -> shank bodies, their hinge joints,
                     simple collision shapes (boxes, capsules) and the sole site used by the touch sensor.
  5. Actuators and sensors   one position servo per joint; IMU, torso, joint and touch sensors.
  6. Keyframes       the CAD pose, and a "stand" pose found by solve_stand() (centre of mass over the feet).
  7. Write           hipv5.xml.
Note: biped_env.py and the trained policies use the hipv5.xml in this folder. Changing a parameter here and
rebuilding changes the robot, so the policies would need retraining.
"""
import os, sys, numpy as np, trimesh

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # cad_stl/, assets/ and OUT_XML are next to this script

# ================================================================= PARAMETERS
MASS = dict(                 # kg, measured
    box       = 0.056,       # hip box ("Box-L" / "Box-R"), houses motors 2 and 3
    servo_20  = 0.070,       # 20 kg.cm servo
    servo_35  = 0.060,       # 35 kg.cm servo
    thigh_in  = 0.056,
    thigh_out = 0.055,
    shank     = 0.026,       # per shank plate, two plates per leg
    foot      = 0.015,
    head      = 0.780,       # enclosure with everything inside + pelvis box, one rigid block
)
SERVO_AT = dict(hip_roll="servo_35", hip_pitch="servo_35", knee="servo_20")
TORQUE   = dict(servo_20=1.96, servo_35=3.43)   # N.m at the servo horn (20 and 35 kg.cm)

# --- transmission abstraction (no belt/equality constraints in the model)
KNEE_GEAR = 1.0              # knee angle per servo-horn angle is 1/KNEE_GEAR; knee torque = KNEE_GEAR * servo torque.
                             # 20T -> 60T belt would be 3.0. Lever + belt as built: measure horn sweep vs knee sweep.
SERVO_REFLECTED_J = 0.005    # kg.m^2, rotor + gear-train inertia reflected at the servo horn (~1e-7 * 300^2)
                             # joint armature = SERVO_REFLECTED_J * gear^2 (knee), * 1 (direct-drive hips)

# --- servo position loop (per joint, at the joint)
KP, KV = 30.0, 1.0           # N.m/rad, N.m.s/rad. Torque saturates at TORQUE beyond ~4 deg of error, like a real servo.
JOINT_DAMPING = 0.05         # N.m.s/rad, passive (bearing/belt losses), keeps free oscillation from ringing forever
FRICTIONLOSS  = 0.01         # N.m, dry friction in the gear train (small so the robot collapses when unpowered)

# --- joint limits, degrees (mechanical, from mesh interference sweeps of the CAD)
ROLL_ABDUCTION = 30.0        # hip box touches the pelvis at 32 deg
ROLL_ADDUCTION = 90.0        # the feet touch at ~20 deg of adduction (both legs); this wider limit relies on L/R leg
                             #   collision as the backstop. hipv5.xml and the trained policies use this value.
HIP_PITCH      = (-45, 45)   # no self-collision anywhere; this is the 180 deg servo travel centred on the CAD pose
KNEE_BEND      = (0.0, 180.0)    # as specified: straight (0) to fully folded (180). The plates physically
KNEE_MECH_MAX  = 110.0           #   interfere at 110 deg of bend; set KNEE_BEND = (0, KNEE_MECH_MAX) for sim-to-real.

TIMESTEP = 0.002             # 500 Hz physics; run the policy at 50 Hz with frame_skip = 10
FOOT_FRICTION = "1.0 0.02 0.001"
OUT_XML = "hipv5.xml"
# =============================================================================

# ---- coordinate helpers
R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)     # cad -> mujoco axes
# mj: a CAD point or offset (mm) -> MuJoCo axes (m).  fmt: a vector -> "x y z" text for the XML.
# mirror: a left-side CAD point -> the matching right-side point (the robot is symmetric about CAD x = 95).
def mj(p_cad):   return (R @ np.asarray(p_cad, float)) / 1000.0
def fmt(v):      return " ".join(f"{x:.5f}" for x in v)
def mirror(p):   return (190.0 - p[0], p[1], p[2])           # left -> right, CAD

# joint centres in CAD mm (left leg), from hole/axle centres in HipV5.FCStd
ORIGIN = dict(
    torso    = (95.0, 11.0, -25.0),     # mid-hip, on the hip-pitch axis
    hip_roll = (14.0, 11.0, -24.0),     # Box-L horn cup / S007 output shaft, axis along CAD y
    thigh    = (-73.0, 11.0, -25.0),    # thigh axle (Tube022), axis along CAD x
    shank    = (-78.0, 127.0, -224.0),  # knee axle (Fusion035/050), axis along CAD x
)
ANKLE_CAD = (-78.0, 64.0, -436.0)       # ankle axle (Cylinder131), unused as a joint, kept for reference
SOLE_Z, SOLE_TOP = -453.8, -444.0       # foot shell bottom / top of the flat sole skirt, CAD mm

# knee bend at the CAD pose = angle between hip->knee and knee->ankle lines
_t = np.array(ORIGIN["shank"]) - np.array(ORIGIN["thigh"]); _s = np.array(ANKLE_CAD) - np.array(ORIGIN["shank"])
KNEE_CAD_BEND = float(np.arccos(np.dot(_t, _s) / np.linalg.norm(_t) / np.linalg.norm(_s)))   # rad, 0.817 = 46.8 deg

# servo(k): mass of the servo that drives joint type k ("hip_roll", "hip_pitch" or "knee")
def servo(k): return MASS[SERVO_AT[k]]
# CAD object -> (body, mass_kg, asset name).  cad name "~X" = mirror of X about the CAD midplane.
PARTS = {
    "Fusion048":   ("torso", 0.0, "pelvis_box"),
    "Fusion065":   ("torso", 0.0, "head_wall_left"),
    "Fusion064":   ("torso", 0.0, "head_wall_right"),
    "Cut147":      ("torso", 0.0, "head_wall_back"),
    "Fusion014":   ("torso", 0.0, "head_wall_front"),
    "Fusion025":   ("torso", 0.0, "head_wall_top"),
    "DS3218MG007": ("torso", servo("hip_roll"), "servo_hip_roll_L"),
    "DS3218MG002": ("torso", servo("hip_roll"), "servo_hip_roll_R"),

    "Fusion059":   ("hip_roll_L", MASS["box"],        "box_L"),
    "DS3218MG008": ("hip_roll_L", servo("hip_pitch"), "servo_hip_pitch_L"),
    "DS3218MG006": ("hip_roll_L", servo("knee"),      "servo_knee_L"),
    "Fusion058":   ("hip_roll_R", MASS["box"],        "box_R"),
    "DS3218MG009": ("hip_roll_R", servo("hip_pitch"), "servo_hip_pitch_R"),
    "DS3218MG005": ("hip_roll_R", servo("knee"),      "servo_knee_R"),

    "Thgh_L_IN":   ("thigh_L", MASS["thigh_in"],  "thigh_in_L"),
    "Thgh_L_OUT":  ("thigh_L", MASS["thigh_out"], "thigh_out_L"),
    "Fusion035":   ("thigh_L", 0.0, "knee_axle_a_L"),
    "Fusion050":   ("thigh_L", 0.0, "knee_axle_b_L"),
    "Scale031":    ("thigh_L", 0.0, "knee_cap_L"),
    "Thgh_R_IN":   ("thigh_R", MASS["thigh_in"],  "thigh_in_R"),
    "Thgh_R_OUT":  ("thigh_R", MASS["thigh_out"], "thigh_out_R"),
    "Part__Mirroring003": ("thigh_R", 0.0, "knee_axle_a_R"),
    "Part__Mirroring004": ("thigh_R", 0.0, "knee_axle_b_R"),
    "Part__Mirroring007": ("thigh_R", 0.0, "knee_cap_R"),

    "Shank_L_IN":  ("shank_L", MASS["shank"], "shank_in_L"),
    "Shank_L_OUT": ("shank_L", MASS["shank"], "shank_out_L"),
    "GT2_20T":     ("shank_L", 0.0, "ankle_pulley_L"),
    "Cylinder131": ("shank_L", 0.0, "ankle_axle_L"),
    "Foot_L":      ("shank_L", MASS["foot"], "foot_L"),
    "Shank_R_IN":  ("shank_R", MASS["shank"], "shank_in_R"),
    "Shank_R_OUT": ("shank_R", MASS["shank"], "shank_out_R"),
    "~GT2_20T":    ("shank_R", 0.0, "ankle_pulley_R"),
    "~Cylinder131":("shank_R", 0.0, "ankle_axle_R"),
    "Foot_R":      ("shank_R", MASS["foot"], "foot_R"),
}

def body_origin_cad(body):
    """CAD position (mm) of a body's origin, i.e. its joint centre. Right-side bodies ("..._R") are the
    mirror image of the left-side joint centres in ORIGIN."""
    if body == "torso": return ORIGIN["torso"]
    base, side = body.rsplit("_", 1)
    return mirror(ORIGIN[base]) if side == "R" else ORIGIN[base]

# ---- meshes, re-expressed in body frames
# Each CAD part is shifted so that its body's joint centre is the origin, rotated into MuJoCo axes, scaled to
# metres, and saved as assets/<name>.stl. Its XML is collected per body for the tree below.
os.makedirs("assets", exist_ok=True)
mesh_xml, geom_by_body = [], {}
for cad, (body, m, name) in PARTS.items():
    src = f"cad_stl/{cad.lstrip('~')}.stl"
    if not os.path.exists(src):   # a missing part would leave a broken mesh reference and lose its mass
        sys.exit(f"error: {src} not found (needed for the '{name}' mesh of body '{body}')")
    tm = trimesh.load(src)
    v, f = tm.vertices.copy(), tm.faces.copy()
    if cad.startswith("~"):       # mirror left -> right, and flip the faces to keep normals outward
        v[:, 0] = 190.0 - v[:, 0]; f = f[:, ::-1]
    v = (v - np.array(body_origin_cad(body))) @ R.T / 1000.0
    trimesh.Trimesh(v, f, process=False).export(f"assets/{name}.stl")
    mesh_xml.append(f'    <mesh name="{name}" file="{name}.stl"/>')
    geom_by_body.setdefault(body, []).append(f'<geom class="visual" mesh="{name}" mass="{m:.4f}"/>')

# rel: position of a child body's origin in its parent's frame (the "pos" of a <body>).
# in_body: a CAD point expressed in a body's frame (used to place collision shapes and sites).
def rel(child, parent): return mj(np.array(body_origin_cad(child)) - np.array(body_origin_cad(parent)))
def in_body(p_cad, body): return mj(np.array(p_cad) - np.array(body_origin_cad(body)))
def rad(d): return np.radians(d)

def leg(s):
    """XML for one leg, s = "L" or "R": hip_roll body (hinge about x) -> thigh (hip_pitch, hinge about y)
    -> shank (knee, hinge about y) with the foot rigidly attached. Each body gets its visual meshes and simple
    collision shapes: a box for the hip box, capsules for thigh and shank, a thin box for the sole, plus a
    slightly larger sole site that the touch sensor reads."""
    M = mirror if s == "R" else (lambda p: p)
    ind = lambda n, lines: "\n".join(" " * n + l for l in lines)
    # collision primitives, CAD numbers mapped into each body
    hipbox_c = in_body(M((-11.0, 10.0, -37.0)), f"hip_roll_{s}")                 # Box + the two servos on its outboard face
    thigh_a, thigh_b = in_body(M(ORIGIN["thigh"]), f"thigh_{s}"), in_body(M(ORIGIN["shank"]), f"thigh_{s}")
    shank_a, shank_b = in_body(M(ORIGIN["shank"]), f"shank_{s}"), in_body(M(ANKLE_CAD), f"shank_{s}")
    sole_c = in_body(M((-78.5, 58.0, 0.5 * (SOLE_Z + SOLE_TOP))), f"shank_{s}")
    sole_h = (0.028, 0.0265, 0.5 * (SOLE_TOP - SOLE_Z) / 1000)                   # half sizes: fwd, lateral, thick
    roll_lo, roll_hi = (-ROLL_ADDUCTION, ROLL_ABDUCTION) if s == "L" else (-ROLL_ABDUCTION, ROLL_ADDUCTION)
    col = "leg_L" if s == "L" else "leg_R"
    return f"""
      <body name="hip_roll_{s}" pos="{fmt(rel(f'hip_roll_{s}', 'torso'))}">
        <joint name="hip_roll_{s}" class="hip" axis="1 0 0" range="{rad(roll_lo):.4f} {rad(roll_hi):.4f}"/>
{ind(8, geom_by_body[f'hip_roll_{s}'])}
        <geom class="{col}" type="box" pos="{fmt(hipbox_c)}" size="0.036 0.039 0.025"/>
        <body name="thigh_{s}" pos="{fmt(rel(f'thigh_{s}', f'hip_roll_{s}'))}">
          <joint name="hip_pitch_{s}" class="hip" axis="0 1 0" range="{rad(HIP_PITCH[0]):.4f} {rad(HIP_PITCH[1]):.4f}"/>
{ind(10, geom_by_body[f'thigh_{s}'])}
          <geom class="{col}" type="capsule" fromto="{fmt(thigh_a)} {fmt(thigh_b)}" size="0.024"/>
          <body name="shank_{s}" pos="{fmt(rel(f'shank_{s}', f'thigh_{s}'))}">
            <joint name="knee_{s}" class="knee" axis="0 1 0" ref="{KNEE_CAD_BEND:.5f}" range="{rad(KNEE_BEND[0]):.4f} {rad(KNEE_BEND[1]):.4f}"/>
{ind(12, geom_by_body[f'shank_{s}'])}
            <geom class="{col}" type="capsule" fromto="{fmt(shank_a)} {fmt(shank_b)}" size="0.015"/>
            <geom name="sole_{s}" class="{col}" type="box" pos="{fmt(sole_c)}" size="{fmt(sole_h)}" friction="{FOOT_FRICTION}"/>
            <site name="sole_{s}" type="box" pos="{fmt(sole_c)}" size="{fmt([h + 0.002 for h in sole_h])}" rgba="0 1 0 0.15"/>
          </body>
        </body>
      </body>"""

# ---- torso collision shapes, IMU site, and the starting height
head_c, head_h = in_body((95, 57.5, 60), "torso"),    (0.0525, 0.095, 0.060)   # 190 x 105 x 120 mm shell, z 0..120
pelv_c, pelv_h = in_body((95, 57.5, -27.5), "torso"), (0.0475, 0.090, 0.0425)  # 180 x 95 x 85 mm box, z -70..15
imu = in_body((95, 57.5, 30), "torso")
cad_z = (ORIGIN["torso"][2] - SOLE_Z) / 1000.0 + 0.002     # torso height with the CAD pose standing on the floor

def actuator(name, key):
    """XML for the position servo of one joint: stiffness KP and damping KV (divided by gear^2 so they are
    the same at the joint), torque limited to the servo's rating, control range = joint range x gear."""
    g = KNEE_GEAR if key == "knee" else 1.0
    tq = TORQUE[SERVO_AT[key]]
    lo, hi = {"hip_roll": (-max(ROLL_ABDUCTION, ROLL_ADDUCTION), max(ROLL_ABDUCTION, ROLL_ADDUCTION)),
              "hip_pitch": HIP_PITCH, "knee": KNEE_BEND}[key]
    return (f'    <position name="{name}" joint="{name}" gear="{g}" kp="{KP / g**2:.4f}" kv="{KV / g**2:.4f}" '
            f'forcerange="{-tq:.3f} {tq:.3f}" ctrlrange="{rad(lo) * g:.4f} {rad(hi) * g:.4f}"/>')
# joint names in actuator order: hip_roll_L, hip_pitch_L, knee_L, hip_roll_R, hip_pitch_R, knee_R
JOINTS = [f"{j}_{s}" for s in "LR" for j in ("hip_roll", "hip_pitch", "knee")]
acts = "\n".join(actuator(j, j.rsplit("_", 1)[0]) for j in JOINTS)
sens = "\n".join(f'    <jointpos name="{j}_pos" joint="{j}"/>\n    <jointvel name="{j}_vel" joint="{j}"/>\n'
                 f'    <actuatorfrc name="{j}_frc" actuator="{j}"/>' for j in JOINTS)

# ---- the whole model; the __CAD__, __STAND_QPOS__ ... placeholders are filled in by the keyframe code below
xml = f"""<mujoco model="hipv5_biped">
  <!-- Generated by build_mjcf.py from HipV5.FCStd. Units: m, kg, s, rad. x forward, y left, z up.
       Joints: hip_roll (about x), hip_pitch (about y, + = leg back), knee (about y, 0 = straight, + = bend).
       Knee servo drives the joint through a belt: actuator gear = pulley ratio, joint armature = reflected inertia. -->
  <compiler angle="radian" meshdir="assets" autolimits="true" inertiafromgeom="auto"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast" solver="Newton" iterations="50" tolerance="1e-8"
          cone="pyramidal" jacobian="dense" gravity="0 0 -9.81"/>
  <size memory="4M"/>
  <visual><global offwidth="1280" offheight="960"/><map znear="0.01"/></visual>

  <default>
    <!-- contact bitmasks: bit0 floor, bit1 torso, bit2 left leg, bit3 right leg.
         A leg collides with the floor and the other leg only; torso only with the floor.
         Adjacent links (torso/hip box/thigh/shank) never collide, so joint limits alone stop self-intersection. -->
    <geom condim="3" friction="0.8 0.02 0.001" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2"/>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2" rgba="0.75 0.75 0.78 1"/>
    </default>
    <default class="torso_col">
      <geom contype="2" conaffinity="1" group="3" mass="0" rgba="0.3 0.6 0.9 0.3"/>
    </default>
    <default class="leg_L">
      <geom contype="4" conaffinity="9" group="3" mass="0" rgba="0.9 0.5 0.2 0.4"/>
    </default>
    <default class="leg_R">
      <geom contype="8" conaffinity="5" group="3" mass="0" rgba="0.9 0.5 0.2 0.4"/>
    </default>
    <default class="hip">
      <joint type="hinge" damping="{JOINT_DAMPING}" armature="{SERVO_REFLECTED_J:.5f}" frictionloss="{FRICTIONLOSS}"/>
    </default>
    <default class="knee">
      <joint type="hinge" damping="{JOINT_DAMPING}" armature="{SERVO_REFLECTED_J * KNEE_GEAR**2:.5f}" frictionloss="{FRICTIONLOSS}"/>
    </default>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.7 0.9" rgb2="0.1 0.1 0.2" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.3 0.35" rgb2="0.35 0.4 0.45" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="4 4" reflectance="0.1"/>
{chr(10).join(mesh_xml)}
  </asset>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <light pos="1 1 2" dir="-1 -1 -2"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="grid" contype="1" conaffinity="15" friction="{FOOT_FRICTION}"/>

    <body name="torso" pos="0 0 {cad_z:.4f}">
      <freejoint name="root"/>
      <site name="imu" pos="{fmt(imu)}" size="0.005"/>
      <camera name="track" mode="trackcom" pos="0 -1.2 0.4" xyaxes="1 0 0 0 0.3 1"/>
{chr(10).join('      ' + g for g in geom_by_body['torso'])}
      <geom class="torso_col" type="box" pos="{fmt(head_c)}" size="{fmt(head_h)}" mass="{MASS['head']:.4f}"/>
      <geom class="torso_col" type="box" pos="{fmt(pelv_c)}" size="{fmt(pelv_h)}"/>
{leg('L')}
{leg('R')}
    </body>
  </worldbody>

  <actuator>
{acts}
  </actuator>

  <sensor>
{sens}
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <framezaxis name="torso_up" objtype="xbody" objname="torso"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso"/>
    <framelinvel name="torso_vel" objtype="xbody" objname="torso"/>
    <touch name="touch_L" site="sole_L"/>
    <touch name="touch_R" site="sole_R"/>
  </sensor>

  <keyframe>
    <key name="cad_pose" qpos="0 0 {cad_z:.4f} 1 0 0 0 __CAD__" ctrl="__CADCTRL__"/>
    <key name="stand" qpos="__STAND_QPOS__" ctrl="__STAND_CTRL__"/>
  </keyframe>
</mujoco>
"""

# ---- keyframes: CAD pose, and a static stand (feet flat, COM over the sole centre)
# ctrl_of: joint angles -> actuator controls
def ctrl_of(q):        # joint angles -> actuator ctrl (knee ctrl is the servo-horn angle = gear * knee angle)
    return [q[i] * (KNEE_GEAR if i % 3 == 2 else 1.0) for i in range(6)]

def solve_stand(xml):
    """Find a static standing pose: feet flat, with the whole robot's centre of mass straight above the soles.
    For a hip pitch hp the knee is set to KNEE_CAD_BEND - hp, which keeps the soles level; a bisection search
    (60 halvings) finds the hp that puts the centre of mass over the sole centre.
    Returns the "stand" keyframe's qpos and ctrl as XML text."""
    import mujoco
    tmp = xml.replace("__CAD__", " ".join(["0"] * 6)).replace("__CADCTRL__", " ".join(["0"] * 6))
    tmp = tmp.replace("__STAND_QPOS__", " ".join(["0"] * 13)).replace("__STAND_CTRL__", " ".join(["0"] * 6))
    m = mujoco.MjModel.from_xml_string(tmp); d = mujoco.MjData(m)
    def pose(hp):                                   # level sole: knee = KNEE_CAD_BEND - hip_pitch
        leg = [0.0, hp, KNEE_CAD_BEND - hp]
        return leg + leg
    def com_err(hp):                                # (COM x - sole x, sole height) for this hip pitch
        d.qpos[:] = [0, 0, cad_z, 1, 0, 0, 0] + pose(hp); mujoco.mj_forward(m, d)
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sole_L")
        return d.subtree_com[1][0] - d.geom_xpos[gid][0], d.geom_xpos[gid][2]
    lo, hi = rad(-40), rad(40)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if com_err(mid)[0] > 0: hi = mid      # COM ahead of the sole: swing the leg forward (lower hip_pitch)
        else: lo = mid
    hp = 0.5 * (lo + hi); e, sole_z = com_err(hp)
    # torso height that puts the bottom of the soles 1 mm above the floor
    z = cad_z - (sole_z - 0.5 * (SOLE_TOP - SOLE_Z) / 1000) + 0.001
    q = pose(hp)
    print(f"stand pose: hip_pitch={np.degrees(hp):.1f} deg, knee bend={np.degrees(q[2]):.1f} deg, torso z={z:.4f} m, COM offset {e*1000:.2f} mm")
    return " ".join(f"{v:.5f}" for v in [0, 0, z, 1, 0, 0, 0] + q), " ".join(f"{v:.5f}" for v in ctrl_of(q))

# ---- fill in the keyframes and write the file
cad_q = [0.0, 0.0, KNEE_CAD_BEND] * 2
xml_out = xml.replace("__CAD__", " ".join(f"{v:.5f}" for v in cad_q)).replace("__CADCTRL__", " ".join(f"{v:.5f}" for v in ctrl_of(cad_q)))
qs, cs = solve_stand(xml_out)
xml_out = xml_out.replace("__STAND_QPOS__", qs).replace("__STAND_CTRL__", cs)
open(OUT_XML, "w").write(xml_out)
print(f"wrote {OUT_XML} and {len(PARTS)} meshes in assets/   (knee CAD bend = {np.degrees(KNEE_CAD_BEND):.1f} deg)")