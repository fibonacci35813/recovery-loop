"""The simulated place: a Franka arm, a light bulb in a holder, and a lamp.

What is real physics here (MuJoCo): the arm and its motors, the grip, the weight of the
bulb, contact, slipping, falling and rolling.

What is a RULE written by us: the screw thread. Simulating the real shape of a thread is
slow and fragile, so the bulb catches when it is pressed in and turned to the start of the
thread. If it is straight it sinks 3.62 mm per turn. If it leans more than 3 degrees when it
catches, it jams after a short turn, like a cross-threaded screw, until it is turned back.
"""
from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np

PANDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets/franka_emika_panda/panda.xml")

# ---- sizes (metres) ----
PITCH = 0.00362                  # an E27 thread sinks this much per turn
TURNS = 2.5                      # turns from the first catch until the bulb is fully in
CAP_R, HOLE_R = 0.0130, 0.0145   # metal cap of the bulb, hole of the lamp: 1.5 mm of play
LAMP_TOP = 0.080                 # height of the hole above the table, if the lamp stands at height 0
CATCH_DEPTH = 0.008              # the cap goes this far in before the thread starts
CROOKED = np.deg2rad(3)          # more lean than this when it catches: cross-threaded
JAM_TURN = np.deg2rad(50)        # a cross-threaded bulb turns this far and then sits stuck
GRIP_Z = 0.070                   # the fingers hold the bulb here, measured from its metal tip

# ---- time ----
DT = 0.002                       # one physics step
STEPS = 10                       # physics steps per motor command, so 50 commands a second

HARD = [.99, .9995, .0005, .5, 2]     # a real thread and a real socket floor do not give way
SOFT_RED, WHITE, LIT = [.85, .1, .1, 1], [.97, .97, .94, 1], [1, .86, .35, 1]


@dataclass
class Physics:
    """Everything that may differ between the robot's own world and our copy of it."""
    finger_grip: float = 1.0      # friction of the finger pads
    arm_stiffness: float = 1.0    # how hard the arm motors pull towards their target, 1 = factory model
    delay: float = 0.0            # seconds between a command and the moment the motors get it
    lamp_height: float = 0.0      # the lamp stands this much higher than we think (metres)
    bulb_mass: float = 0.060      # kilograms. Cannot be seen in a video: use a kitchen scale
    joint_friction: float = 0.0   # dry friction in the arm joints (newton metres)
    squeeze: float = 1.0          # force of the gripper, 1 = data sheet. Our copy trusts the data sheet, so an error ends up in finger_grip


@dataclass
class Sight:
    """How wrong the robot's eyes are. Constant during one try, different in the next one, plus a little flicker."""
    lamp_height: float = 0.0      # what the robot believes: the lamp stands this much higher than in the drawing (metres)
    place: float = 0.0            # metres, for lamp, holder and bulb
    lean: float = 0.0             # radians, for the lean of the bulb
    flicker: float = 0.0          # metres, new in every reading


def _ring(body, r, top, depth, name, rgba, n=16, th=0.004):
    """a round hole made of n small boxes"""
    for i in range(n):
        a = 2 * np.pi * i / n
        body.add_geom(name=f"{name}{i}", type=mj.mjtGeom.mjGEOM_BOX, rgba=rgba, friction=[.25, .005, .0001],
                      size=[th / 2, (r + th) * np.tan(np.pi / n), depth / 2],
                      pos=[(r + th / 2) * np.cos(a), (r + th / 2) * np.sin(a), top - depth / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])


def build_model() -> mj.MjModel:
    s = mj.MjSpec.from_file(PANDA)
    for k in list(s.keys):
        s.delete(k)
    s.option.timestep = DT
    s.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.noslip_iterations = 5              # stops a held object from creeping out of the grip
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    s.visual.headlight.ambient = [.35] * 3
    s.visual.headlight.diffuse = [.45] * 3
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1                       # the real arm carries its own weight
    grip = s.actuator("actuator8")               # the public model squeezes with 3 N, the real hand goes up to 70 N
    grip.gainprm[0] *= 8
    grip.biasprm[1] *= 8
    grip.biasprm[2] *= 8
    G = mj.mjtGeom
    for f in ("left_finger", "right_finger"):    # one flat rubber pad per finger instead of rounded meshes
        fb = s.body(f)
        for g in list(fb.geoms):
            if g.contype:
                g.contype = g.conaffinity = 0
        fb.add_geom(name=f + "_pad", type=G.mjGEOM_BOX, size=[.010, .004, .0095], pos=[0, .0055, .0445], mass=0,
                    friction=[1.0, .02, .001], condim=4, priority=1, solref=[.004, 1],
                    solimp=[.98, .999, .0005, .5, 2], rgba=[.25, .25, .27, 1])
    hand = s.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, .1034], size=[.003] * 3, rgba=[0, 0, 0, 0])
    hand.add_camera(name="wrist", pos=[.075, 0, .02], xyaxes=[0, 1, 0, .88, 0, .47], fovy=75)

    w = s.worldbody
    s.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[.86, .89, .91], rgb2=[.62, .68, .72], width=256, height=256)
    w.add_light(pos=[.3, -.8, 1.6], dir=[.1, .45, -.9], diffuse=[.6] * 3, castshadow=True)
    w.add_geom(name="table", type=G.mjGEOM_BOX, size=[.45, .6, .02], pos=[.45, 0, -.02], rgba=[.78, .69, .57, 1])

    holder = w.add_body(name="holder", mocap=True)
    _ring(holder, .018, .022, .022, "holder", [.35, .4, .45, 1], th=.006)
    _ring(holder, .012, .003, .003, "floor", [.30, .35, .40, 1], th=.006)      # a low step: the cap stands on it, the button hangs free

    lamp = w.add_body(name="lamp", mocap=True)
    lamp.add_geom(type=G.mjGEOM_CYLINDER, size=[.05, .0075, 0], pos=[0, 0, .0075], rgba=[.16, .3, .36, 1])
    lamp.add_geom(type=G.mjGEOM_CYLINDER, size=[.017, .02, 0], pos=[0, 0, .034], rgba=[.16, .3, .36, 1])
    _ring(lamp, HOLE_R, LAMP_TOP, .026, "socket", [.93, .92, .88, 1])
    lamp.add_geom(name="ledge", type=G.mjGEOM_CYLINDER, size=[.012, .010, 0], pos=[0, 0, LAMP_TOP - CATCH_DEPTH - .010],
                  rgba=[.7, .55, .3, 0], friction=[.15, .001, .0001], priority=2, solref=[.004, 1], solimp=HARD)

    bulb = w.add_body(name="bulb")               # its zero point is the metal tip
    bulb.add_freejoint(name="bulb")
    metal = [.72, .73, .75, 1]

    def part(name, kind, size, z, mass, rgba, **k):
        bulb.add_geom(name=name, type=kind, size=size, pos=[0, 0, z], mass=mass, rgba=rgba, **k)

    part("cap", G.mjGEOM_CYLINDER, [CAP_R, .0110, 0], .0140, .02, metal, friction=[.25, .005, .0001])
    part("contact", G.mjGEOM_CYLINDER, [.005, .0015, 0], .0015, 0, metal, friction=[.25, .005, .0001])   # the small button below: a bulb does not stand by itself
    for i in range(4):
        part(f"rib{i}", G.mjGEOM_CYLINDER, [CAP_R + .0004, .0007, 0], .005 + .005 * i, 0, [.5, .51, .54, 1], contype=0, conaffinity=0)
    part("neck", G.mjGEOM_CYLINDER, [.019, .011, 0], .036, .01, WHITE)
    part("glass", G.mjGEOM_CAPSULE, [.030, .007, 0], .068, .03, WHITE, friction=[.9, .01, .0008], condim=6)
    bulb.add_geom(name="dot", type=G.mjGEOM_SPHERE, size=[.0045, 0, 0], pos=[.020, 0, .0965], mass=0, rgba=SOFT_RED, contype=0, conaffinity=0)

    # The thread rule uses a tiny invisible nut that can only turn and sink together. When the thread catches, the bulb is tied to it.
    nut = w.add_body(name="nut", gravcomp=1)
    nut.add_joint(name="nut_z", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], armature=.2)
    nut.add_joint(name="nut_a", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], armature=2e-4, frictionloss=.03, damping=.003,
                  limited=mj.mjtLimited.mjLIMITED_TRUE, range=[-1e4, 1e4])
    nut.add_geom(type=G.mjGEOM_SPHERE, size=[.002, 0, 0], mass=.005, rgba=[0] * 4, contype=0, conaffinity=0)
    e = s.add_equality(name="screw", type=mj.mjtEq.mjEQ_JOINT, objtype=mj.mjtObj.mjOBJ_JOINT, name1="nut_z", name2="nut_a",
                       solref=[.004, 1], solimp=HARD)
    e.data[:5] = [0, PITCH / 2 / np.pi, 0, 0, 0]
    e = s.add_equality(name="grab", type=mj.mjtEq.mjEQ_WELD, objtype=mj.mjtObj.mjOBJ_BODY, name1="nut", name2="bulb", active=False,
                       solref=[.004, 1], solimp=HARD)
    e.data[10] = 1

    w.add_camera(name="front", pos=[1.05, -.42, .48], xyaxes=[.55, .835, 0, -.33, .217, .919], fovy=38)
    return s.compile()


def yaw_of(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a) -> float:
    """the same angle, between -pi and pi"""
    return (a + np.pi) % (2 * np.pi) - np.pi


class World:
    """One table with one robot. Use reset() for a new start, command() to move the hand, save() and load() to jump back to a moment."""

    HOME = np.array([0, 0.1, 0, -2.1, 0, 2.2, -.7853])
    # everything besides MuJoCo's own numbers that makes up a moment
    MEMORY = ["lamp", "holder", "thread_start", "thread", "turned", "time", "q_target", "sight_error", "torque", "_last_yaw", "_yaw0", "_tick", "_queue"]

    def __init__(self, physics: Physics | None = None, sight: Sight | None = None, model: mj.MjModel | None = None):
        self.m = model or build_model()
        self.d, self.k = mj.MjData(self.m), mj.MjData(self.m)       # k is a scratch copy for the arm's arithmetic
        m, O = self.m, mj.mjtObj

        def find(kind, name):
            return mj.mj_name2id(m, kind, name)

        self.bulb, self.nut, self.tcp = find(O.mjOBJ_BODY, "bulb"), find(O.mjOBJ_BODY, "nut"), find(O.mjOBJ_SITE, "tcp")
        jb = find(O.mjOBJ_JOINT, "bulb")
        self.qb, self.vb = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
        self.jz, self.ja = find(O.mjOBJ_JOINT, "nut_z"), find(O.mjOBJ_JOINT, "nut_a")
        self.eq_screw, self.eq_grab = find(O.mjOBJ_EQUALITY, "screw"), find(O.mjOBJ_EQUALITY, "grab")
        self.ledge = find(O.mjOBJ_GEOM, "ledge")
        self.glow = [find(O.mjOBJ_GEOM, x) for x in ("neck", "glass")]
        self.pads = [find(O.mjOBJ_GEOM, f + "_pad") for f in ("left_finger", "right_finger")]
        self.m_holder, self.m_lamp = (m.body_mocapid[find(O.mjOBJ_BODY, x)] for x in ("holder", "lamp"))
        self._eq0, self._mass0, self._in0 = m.eq_data.copy(), float(m.body_mass[self.bulb]), m.body_inertia[self.bulb].copy()
        self._grip_act = find(O.mjOBJ_ACTUATOR, "actuator8")
        self._gain0, self._bias0 = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
        self._jac = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self._wrist = m.jnt_range[6, 0] + .02, m.jnt_range[6, 1] - .02
        self.on_step = None                                         # called after every motor command, for filming
        self.sight = sight or Sight()
        self.set_physics(physics or Physics())

    # ------------------------------------------------------------------ physics and start
    def set_physics(self, p: Physics):
        m = self.m
        self.physics = p
        m.geom_friction[self.pads] = [p.finger_grip, .02, .001]
        m.body_mass[self.bulb] = p.bulb_mass
        m.body_inertia[self.bulb] = self._in0 * p.bulb_mass / self._mass0
        m.actuator_gainprm[:7, 0] = self._gain0[:7, 0] * p.arm_stiffness
        m.actuator_biasprm[:7, 1] = self._bias0[:7, 1] * p.arm_stiffness
        m.actuator_biasprm[:7, 2] = self._bias0[:7, 2] * np.sqrt(p.arm_stiffness)
        m.dof_frictionloss[:7] = p.joint_friction
        a = self._grip_act
        m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = self._gain0[a, 0] * p.squeeze, self._bias0[a, 1] * p.squeeze
        mj.mj_setConst(m, self.k)                                   # uses the scratch copy, the real state is not touched
        self.hole = LAMP_TOP + p.lamp_height                        # true height of the hole

    def reset(self, seed: int = 0):
        """a new start: lamp and holder move by up to 4 cm, the bulb and the start of the thread are turned at random"""
        r = np.random.default_rng(seed)
        m, d = self.m, self.d
        m.geom_contype[self.ledge] = m.geom_conaffinity[self.ledge] = 1
        m.jnt_range[self.ja] = [-1e4, 1e4]
        self._light(False)
        m.eq_data[:] = self._eq0
        mj.mj_resetData(m, d)
        mj.mj_resetData(m, self.k)                                  # nothing may leak in from the last try
        self.lamp = np.array([.50, .13]) + r.uniform(-.04, .04, 2)
        self.holder = np.array([.50, -.13]) + r.uniform(-.04, .04, 2)
        self._place_furniture()
        self.thread_start = r.uniform(-np.pi, np.pi)
        a = r.uniform(-np.pi, np.pi)
        d.qpos[self.qb:self.qb + 7] = [*self.holder, .001, np.cos(a / 2), 0, 0, np.sin(a / 2)]
        d.qpos[:7] = d.ctrl[:7] = self.q_target = self.HOME.copy()
        d.qpos[7:9], d.ctrl[7] = .04, 255
        s = self.sight
        self.sight_error = np.r_[r.normal(0, s.place, 6), r.normal(0, s.lean, 2)]
        self._flicker = np.random.default_rng(seed + 77)
        self.thread, self.turned, self.time, self._tick, self._yaw0 = "loose", 0., 0., 0, 0.
        self._queue = []
        self.torque = 0.                                            # of the wrist, smoothed over about 0.05 s like a real sensor
        self.on_step = None
        mj.mj_forward(m, d)
        self._last_yaw = yaw_of(self.bulb_R())
        for _ in range(10):
            self.step()
        return self

    def _place_furniture(self):
        self.d.mocap_pos[self.m_lamp] = [*self.lamp, self.physics.lamp_height]
        self.d.mocap_pos[self.m_holder] = [*self.holder, 0]
        self.m.body_pos[self.nut] = [*self.lamp, 0]

    def move_lamp(self, xy):
        """somebody moves the lamp (only while nothing is screwed in)"""
        assert self.thread == "loose"
        self.lamp = np.array(xy, float)
        self._place_furniture()

    def set_bulb(self, pos, R):
        """put the bulb somewhere, at rest"""
        q = np.zeros(4)
        mj.mju_mat2Quat(q, np.asarray(R, float).ravel())
        self.d.qpos[self.qb:self.qb + 7] = [*pos, *q]
        self.d.qvel[self.vb:self.vb + 6] = 0
        mj.mj_forward(self.m, self.d)
        self._last_yaw = yaw_of(self.bulb_R())

    def set_screwed_in(self, turns, yaw=0.):
        """put the bulb straight into the lamp, as if somebody had already turned it in by `turns`"""
        m, d = self.m, self.d
        c, s = np.cos(yaw), np.sin(yaw)
        self._let_loose()
        self.set_bulb([*self.lamp, self.hole - CATCH_DEPTH - PITCH * turns], [[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self._catch(self.bulb_pos(), yaw)
        self._yaw0 = yaw + 2 * np.pi * turns
        m.jnt_range[self.ja] = [self._yaw0 - TURNS * 2 * np.pi, self._yaw0 + 1]
        self.turned = float(turns)
        mj.mj_forward(m, d)

    # ------------------------------------------------------------------ the truth (a robot does not see this directly)
    def bulb_pos(self): return self.d.xpos[self.bulb].copy()
    def bulb_R(self): return self.d.xmat[self.bulb].reshape(3, 3).copy()
    def hand_pos(self): return self.d.site_xpos[self.tcp].copy()
    def hand_R(self): return self.d.site_xmat[self.tcp].reshape(3, 3).copy()
    def gap(self): return float(self.d.qpos[7] + self.d.qpos[8])
    def grip_point(self): return self.bulb_pos() + self.bulb_R()[:, 2] * GRIP_Z
    def lean(self): return float(np.arccos(np.clip(self.bulb_R()[2, 2], -1, 1)))
    def depth(self): return float(self.hole - self.bulb_pos()[2])
    def gone(self): return bool(self.bulb_pos()[2] < -.15)       # fell off the table
    def finished(self): return self.thread == "straight" and self.turned >= TURNS - .06
    def held(self): return .052 < self.gap() < .0625 and np.linalg.norm(self.hand_pos() - self.grip_point()) < .02

    # ------------------------------------------------------------------ the thread rule
    def _thread_rule(self):
        m, d = self.m, self.d
        B = d.xmat[self.bulb]
        y = float(np.arctan2(B[3], B[0]))
        if self.thread == "loose":
            if self.hole - d.xpos[self.bulb][2] > CATCH_DEPTH - .0015:
                p, dy = self.bulb_pos(), wrap(y - self._last_yaw)
                pressed = np.linalg.norm(p[:2] - self.lamp) < .004 and self.lean() < np.deg2rad(20)
                before, after = wrap(self._last_yaw - self.thread_start), wrap(y - self.thread_start)
                if pressed and dy < 0 and before >= 0 > after and before < 1:
                    self._catch(p, y)
        else:
            self.turned = (self._yaw0 - d.qpos[m.jnt_qposadr[self.ja]]) / 2 / np.pi
            if self.turned < -.03:
                self._let_loose()
        self._last_yaw = y
        self._light(self.finished())

    def _catch(self, p, y):
        m, d = self.m, self.d
        crooked = self.lean() > CROOKED
        self.thread, self._yaw0 = "crooked" if crooked else "straight", y
        az, aa = m.jnt_qposadr[self.jz], m.jnt_qposadr[self.ja]
        d.qpos[az], d.qpos[aa] = p[2], y
        d.qvel[m.jnt_dofadr[self.jz]] = d.qvel[m.jnt_dofadr[self.ja]] = 0
        m.eq_data[self.eq_screw, 0] = p[2] - PITCH / 2 / np.pi * y
        m.jnt_range[self.ja] = [y - (JAM_TURN if crooked else TURNS * 2 * np.pi), y + 1]
        q = np.array([1., 0, 0, 0])
        if crooked:
            mj.mju_mulQuat(q, np.array([np.cos(y / 2), 0, 0, -np.sin(y / 2)]), d.xquat[self.bulb])
        m.eq_data[self.eq_grab, :6] = 0
        m.eq_data[self.eq_grab, 6:10] = q
        d.eq_active[self.eq_grab] = 1
        m.geom_contype[self.ledge] = m.geom_conaffinity[self.ledge] = 0

    def _let_loose(self):
        self.d.eq_active[self.eq_grab] = 0
        self.m.geom_contype[self.ledge] = self.m.geom_conaffinity[self.ledge] = 1
        self.m.jnt_range[self.ja] = [-1e4, 1e4]
        self.thread, self.turned = "loose", 0.

    def _light(self, on):
        self.m.geom_rgba[self.glow] = LIT if on else WHITE

    # ------------------------------------------------------------------ moving
    def step(self):
        for _ in range(STEPS):
            mj.mj_step(self.m, self.d)
            if self.d.warning[mj.mjtWarning.mjWARN_BADQACC].number:
                raise RuntimeError("the physics became unstable")
            self.torque += .04 * (self.d.qfrc_actuator[6] - self.torque)
            self._tick += 1
            if self._tick % 2 == 0:
                self._thread_rule()
        self.time += DT * STEPS
        if self.on_step:
            self.on_step(self)

    def command(self, pos, R, closed):
        """One motor command (1/50 s): bring the fingertips to pos with rotation R, fingers open or closed."""
        m, k = self.m, self.k
        k.qpos[:] = self.d.qpos
        k.qpos[:7] = self.q_target
        jp, jr = self._jac
        for _ in range(3):
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            E = R @ k.site_xmat[self.tcp].reshape(3, 3).T
            e = np.array([*(pos - k.site_xpos[self.tcp]), .5 * (E[2, 1] - E[1, 2]), .5 * (E[0, 2] - E[2, 0]), .5 * (E[1, 0] - E[0, 1])])
            axis = k.site_xmat[self.tcp].reshape(3, 3)[:, 2]         # the last joint turns the hand around this line
            more = e[3:] @ axis
            if (k.qpos[6] > self._wrist[1] - .001 and more > 0) or (k.qpos[6] < self._wrist[0] + .001 and more < 0):
                e[3:] -= more * axis                                # at the end of its range the wrist stops. The rest of the arm must not twist to help
            if np.abs(e).max() < 5e-5:
                break
            mj.mj_jacSite(m, k, jp, jr, self.tcp)
            J = np.concatenate([jp[:, :7], jr[:, :7]])
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-5 * np.eye(6))
            q = k.qpos[:7]
            rest = self.HOME.copy()
            rest[6] = q[6]
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (.05 * (rest - q))  # second part: keep the elbow in a comfortable place
            k.qpos[:7] = np.clip(q + np.clip(dq, -.15, .15), m.jnt_range[:7, 0] + .02, m.jnt_range[:7, 1] - .02)
        self.q_target = k.qpos[:7].copy()
        self._queue.append((self.q_target, 0 if closed else 255))
        late = int(round(self.physics.delay / (DT * STEPS)))
        if len(self._queue) > late:
            self.d.ctrl[:7], self.d.ctrl[7] = self._queue.pop(0)
        self.step()

    # ------------------------------------------------------------------ jump back to a moment
    def save(self) -> dict:
        m, d = self.m, self.d
        return dict(q=d.qpos.copy(), v=d.qvel.copy(), c=d.ctrl.copy(), warm=d.qacc_warmstart.copy(), mocap=d.mocap_pos.copy(),
                    eq=m.eq_data.copy(), on=d.eq_active.copy(), range=m.jnt_range.copy(), ledge=int(m.geom_contype[self.ledge]),
                    nut=m.body_pos[self.nut].copy(), physics=asdict(self.physics),
                    memory={k: copy.deepcopy(getattr(self, k)) for k in self.MEMORY})

    def load(self, s: dict):
        m, d = self.m, self.d
        self.set_physics(Physics(**s["physics"]))
        mj.mj_resetData(m, d)
        mj.mj_resetData(m, self.k)
        m.eq_data[:], m.jnt_range[:], m.body_pos[self.nut] = s["eq"], s["range"], s["nut"]
        m.geom_contype[self.ledge] = m.geom_conaffinity[self.ledge] = s["ledge"]
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = s["q"], s["v"], s["c"], s["warm"]
        d.mocap_pos[:], d.eq_active[:] = s["mocap"], s["on"]
        for k in self.MEMORY:
            setattr(self, k, copy.deepcopy(s["memory"][k]))
        self._flicker = np.random.default_rng(self._tick + 77)
        self.on_step = None
        mj.mj_forward(m, d)
        self._light(self.finished())
