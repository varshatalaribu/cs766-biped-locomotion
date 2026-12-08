"""Sanity checks for hipv5.xml: masses, static stand, collapse when unpowered, push recovery, no jitter.
usage: python check_model.py [hipv5.xml]

Part of Stage 1 of the pipeline: run it after build_mjcf.py to confirm the model behaves like the real robot
before any training. Each check prints one line:
  1. stand 4 s       the servos hold the stand keyframe: torso barely sinks, joints stop moving, both feet loaded
  2. push            a 4 N, 0.1 s push tips it over (so balance has to be learned, not just held)
  3. unpowered       with the servos off the robot collapses (the servos, not friction, hold it up)
  4. knee step       a 30 deg knee command is reached quickly with little overshoot, like a hobby servo
"""
import mujoco, numpy as np, sys
path = sys.argv[1] if len(sys.argv) > 1 else "hipv5.xml"
m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m)
J = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]   # joint names (skip the free joint)
# pitch_deg: torso pitch from its quaternion (exact when the torso only pitches, which is the case here)
def pitch_deg(): q = d.qpos[3:7]; return np.degrees(2 * np.arctan2(q[2], q[0]))
# sensor: current reading of a named sensor
def sensor(name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name); return d.sensordata[m.sensor_adr[i]:m.sensor_adr[i] + m.sensor_dim[i]]
def run(T, ctrl=None, push=None):
    """Simulate T seconds. ctrl: servo targets held constant; push: (n physics steps, force vector) applied
    to the torso (body 1) at the start."""
    for k in range(int(T / m.opt.timestep)):
        if ctrl is not None: d.ctrl[:] = ctrl
        if push is not None and k < push[0]: d.xfrc_applied[1, :3] = push[1]
        else: d.xfrc_applied[1, :3] = 0
        mujoco.mj_step(m, d)

print(f"total mass {m.body_subtreemass[1]:.3f} kg, dt {m.opt.timestep}, integrator {['Euler','RK4','implicit','implicitfast'][m.opt.integrator]}")
for i in range(1, m.nbody): print(f"  {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i):11s} {m.body_mass[i]*1000:6.1f} g")

# 1. static stand: hold the keyframe targets for 4 s
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id); mujoco.mj_forward(m, d)
z0 = d.qpos[2]; run(4.0, d.ctrl.copy())
print(f"\n[stand 4 s] torso z {z0:.3f} -> {d.qpos[2]:.3f} m, pitch {pitch_deg():.2f} deg, x drift {d.qpos[0]*1000:.1f} mm")
print(f"   joint angles deg: {dict(zip(J, np.degrees(d.qpos[7:]).round(2)))}")
print(f"   joint speeds rad/s (should be ~0): {np.abs(d.qvel[6:]).max():.2e}   foot forces L {sensor('touch_L')[0]:.2f} N  R {sensor('touch_R')[0]:.2f} N")

# 2. push: 0.1 s, 4 N backward at the torso, then 3 s (above the ~2 N tipping threshold, so it should fall cleanly)
run(0.1, d.ctrl.copy(), push=(int(0.1 / m.opt.timestep), [-4, 0, 0])); run(3.0, d.ctrl.copy())
print(f"[push 4 N x 0.1 s] pitch {pitch_deg():.2f} deg, torso z {d.qpos[2]:.3f}, max joint speed {np.abs(d.qvel[6:]).max():.2e}")

# 3. unpowered: actuator gains off, robot must collapse under its own weight
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
gain, bias = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
m.actuator_gainprm[:] = 0; m.actuator_biasprm[:] = 0
run(3.0)
print(f"[unpowered 3 s] torso z {z0:.3f} -> {d.qpos[2]:.3f} m, knees at {np.degrees(d.qpos[[9, 12]]).round(1)} deg (bend limit {np.degrees(m.jnt_range[3][1]):.0f})")
m.actuator_gainprm[:] = gain; m.actuator_biasprm[:] = bias          # servos back on

# 4. joint step response (servo behaviour): knee from stand to +30 deg
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
c = d.ctrl.copy(); c[2] += np.radians(30) * m.actuator_gear[2][0]; c[5] = c[2]   # both knees +30 deg
hist = []                                                   # left knee angle (qpos[9]) at every physics step
for k in range(int(0.6 / m.opt.timestep)):
    d.ctrl[:] = c; mujoco.mj_step(m, d); hist.append(np.degrees(d.qpos[9]))
hist = np.array(hist); target = hist[0] + 30
reached = hist > hist[0] + 27                               # 90% of the 30 deg step
rise = f"{np.argmax(reached) * m.opt.timestep * 1000:.0f} ms" if reached.any() else "not reached in 0.6 s"
print(f"[knee step +30 deg] 90% rise {rise}, overshoot {max(0, hist.max() - target):.2f} deg, final error {hist[-1] - target:.2f} deg")
