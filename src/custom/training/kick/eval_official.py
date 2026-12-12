"""Sim-to-sim check of a kick ONNX policy in plain MuJoCo with the official HAIC G1
model, the official ball (0.43 kg, r 0.11 m, friction 0.62/0.02/0.01) and the
/g1/joint_command control path: PD at every 2 ms physics step with the walking
policy gains, policy at 50 Hz, no standing-assist wrench.

    python eval_official.py <policy.onnx> [--trials 40] [--seed 0]

After the 2.5 s kick the official simulator hands control back to the walking
policy, which pins a standing robot in place; here the ball keeps rolling for
3 s more and only the kick window decides falls.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import JOINTS, DEFAULT_POS, KP, KD, ACTION_SCALE  # noqa: E402

ASSET = Path("/home/aril/rai-worktrees/ywj-m6-20261202/src/environment/robots/mujoco/g1/models/"
             "g1_dex_sensors_missions.xml")
EPISODE_S, DT, DECIMATION = 2.5, .002, 10


def build(ball_xy):
    spec = mujoco.MjSpec.from_file(str(ASSET))
    spec.option.gravity = [0, 0, -9.8]
    spec.option.timestep = DT
    spec.option.impratio = 10
    spec.option.iterations = 100
    spec.option.ls_iterations = 50
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, .1])
    ball = spec.worldbody.add_body(name="ball", pos=[ball_xy[0], ball_xy[1], .11])
    ball.add_freejoint()
    ball.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.11, 0, 0], mass=.43,
                  friction=[.62, .02, .01], solref=[.008, 1], condim=6, priority=1)
    m = spec.compile()
    return m, mujoco.MjData(m)


def run_trial(session, offset, measured, angle, rng, imu_gravity=True, latency=0):
    m, d = build(offset)
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])
    dadr = np.array([m.jnt_dofadr[j] for j in jid])
    act = np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j) for j in jid])
    for a, p, k in zip(act, KP, KD):
        m.actuator_gainprm[a, 0] = p
        m.actuator_biasprm[a, 1] = -p
        m.actuator_biasprm[a, 2] = -k
    root = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                and m.body(m.jnt_bodyid[j]).name == "pelvis")
    rq, rv = m.jnt_qposadr[root], m.jnt_dofadr[root]
    pelvis = m.jnt_bodyid[root]
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    bq, bv = m.jnt_qposadr[m.body_jntadr[bid]], m.jnt_dofadr[m.body_jntadr[bid]]
    d.qpos[rq:rq+3] = [0, 0, .79]
    d.qpos[rq+3:rq+7] = [1, 0, 0, 0]
    d.qpos[qadr] = DEFAULT_POS + rng.uniform(-.03, .03, 29)
    mujoco.mj_forward(m, d)
    low = min(d.geom_xpos[g][2]-m.geom_rbound[g] if m.geom_type[g] != 6 else d.geom_xpos[g][2]
              for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, bid) and m.geom_contype[g])
    d.qpos[rq+2] -= max(0., low)
    mujoco.mj_forward(m, d)
    direction = np.array([math.cos(angle), math.sin(angle)])
    last = np.zeros(29, dtype=np.float32)
    steps = int(EPISODE_S/(DT*DECIMATION))
    worst_tilt, fell = 0., False
    # The sim's /imu has gyro+accel only: start from the at-rest accel direction
    # (= true gravity here) and integrate the 100 Hz gyro, as mission code must.
    g_est = d.xmat[pelvis].reshape(3, 3).T @ np.array([0, 0, -1.])
    for k in range(steps):
        R = d.xmat[pelvis].reshape(3, 3)
        gravity = g_est if imu_gravity else R.T @ np.array([0, 0, -1.])
        ang = d.qvel[rv+3:rv+6]
        command = [measured[0], measured[1], math.cos(angle), math.sin(angle), k/steps]
        obs = np.concatenate((ang, gravity, d.qpos[qadr]-DEFAULT_POS, d.qvel[dadr], last, command)).astype(np.float32)
        last = session.run(None, {"obs": obs[None]})[0][0].astype(np.float32)
        for i in range(DECIMATION):
            if i == latency:  # ROS round trip: the new target lands a few physics steps late
                d.ctrl[act] = DEFAULT_POS + ACTION_SCALE*last
            mujoco.mj_step(m, d)
            if (i+1) % 5 == 0:  # 100 Hz IMU sample
                w = d.qvel[rv+3:rv+6]*.01
                th = np.linalg.norm(w)
                if th > 1e-12:
                    a = -w/th  # rotate g by -w*dt (Rodrigues)
                    g_est = (g_est*math.cos(th) + np.cross(a, g_est)*math.sin(th)
                             + a*(a @ g_est)*(1-math.cos(th)))
        tilt = math.degrees(math.acos(np.clip(d.xmat[pelvis][8], -1, 1)))
        worst_tilt = max(worst_tilt, tilt)
        if tilt > 50 or d.xpos[pelvis][2] < .55:
            fell = True
            break
    end_pose_err = float(np.linalg.norm(d.qpos[qadr]-DEFAULT_POS))
    end_speed = float(np.linalg.norm(d.qvel[rv:rv+3]))
    drift = float(np.linalg.norm(d.qpos[rq:rq+2]))
    # The ball rolls on; freeze the robot (the walking policy would pin it).
    hold = d.qpos[rq:rq+7].copy()
    for _ in range(int(6./DT)):
        d.qvel[rv:rv+6] = 0
        d.qpos[rq:rq+7] = hold
        mujoco.mj_step(m, d)
    ball = d.qpos[bq:bq+2]-np.asarray(offset)
    return {"fell": fell, "max_tilt_deg": round(worst_tilt, 1),
            "ball_along_m": round(float(ball @ direction), 2),
            "ball_across_m": round(float(direction[0]*ball[1]-direction[1]*ball[0]), 2),
            "end_pose_err": round(end_pose_err, 3), "end_root_speed": round(end_speed, 3),
            "stance_drift_m": round(drift, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latency", type=int, default=0, help="physics steps (2 ms) before a new action applies")
    ap.add_argument("--true-gravity", action="store_true", help="use ground-truth tilt instead of IMU integration")
    args = ap.parse_args()
    session = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(args.seed)
    results = []
    for i in range(args.trials):
        offset = (rng.uniform(.24, .42), rng.uniform(-.22, .22))
        measured = np.asarray(offset) + rng.normal(0, .03, 2)
        angle = rng.uniform(-.35, .35)
        r = run_trial(session, offset, measured, angle, rng, imu_gravity=not args.true_gravity, latency=args.latency)
        r.update(offset=[round(v, 3) for v in offset], angle=round(angle, 3))
        results.append(r)
    ok = [r for r in results if not r["fell"]]
    summary = {"policy": args.policy, "trials": len(results), "falls": len(results)-len(ok),
               "median_ball_along_m": float(np.median([r["ball_along_m"] for r in results])),
               "kicks_over_3m_upright": sum(r["ball_along_m"] >= 3 for r in ok),
               "median_abs_across_m": float(np.median([abs(r["ball_across_m"]) for r in results])),
               "gravity": "true" if args.true_gravity else "imu", "latency_steps": args.latency,
               "median_end_pose_err": float(np.median([r["end_pose_err"] for r in ok])) if ok else None}
    print(json.dumps(summary, indent=2))
    out = Path(args.policy).with_name(f"eval_official{f'_lat{args.latency}' if args.latency else ''}.json")
    out.write_text(json.dumps({"summary": summary, "trials": results}, indent=2))


if __name__ == "__main__":
    main()
