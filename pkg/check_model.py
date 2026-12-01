"""Sanity checks for hipv5.xml: masses, static stand, collapse when unpowered, push recovery, no jitter.
usage: python check_model.py [hipv5.xml]"""
import mujoco, numpy as np, sys
path = sys.argv[1] if len(sys.argv) > 1 else "hipv5.xml"
m = mujoco.MjModel.from_xml_path(path); d = mujoco.MjData(m)
J = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
def pitch_deg(): q = d.qpos[3:7]; return np.degrees(2 * np.arctan2(q[2], q[0]))
def sensor(name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name); return d.sensordata[m.sensor_adr[i]:m.sensor_adr[i] + m.sensor_dim[i]]
def run(T, ctrl=None, push=None):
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
m.actuator_gainprm[:] = gain; m.actuator_biasprm[:] = bias

# 4. joint step response (servo behaviour): knee from stand to +30 deg
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
c = d.ctrl.copy(); c[2] += np.radians(30) * m.actuator_gear[2][0]; c[5] = c[2]
hist = []
for k in range(int(0.6 / m.opt.timestep)):
    d.ctrl[:] = c; mujoco.mj_step(m, d); hist.append(np.degrees(d.qpos[9]))
hist = np.array(hist); target = hist[0] + 30
t90 = np.argmax(hist > hist[0] + 27) * m.opt.timestep
print(f"[knee step +30 deg] 90% rise {t90*1000:.0f} ms, overshoot {max(0, hist.max() - target):.2f} deg, final error {hist[-1] - target:.2f} deg")
