"""Differentiable twins of the dm_control Pendulum / CartPole / Reacher.

Constants come from the compiled MuJoCo models (swm/*DMControl-v0 wrappers),
read on the box on 2026-11-20. Integration replicates MuJoCo:
  * Pendulum, Reacher: integrator 0 (semi-implicit Euler with implicit joint
    damping: (M + h D) dv = h (tau - D v - bias), then q += h v_new).
  * CartPole: integrator 1 (RK4), damping explicit.
Contacts are disabled in all three models (disableflags 16). Joint limits
(Reacher wrist +-160 deg, CartPole slider +-1.8 m) are NOT modelled; the
data generator flags windows that hit them.

theta = dimensionless SCALES relative to the stock model (nominal = 1):
  pendulum: (pole_mass, damping)          mass scales mass and inertia
  cartpole: (cart_mass, pole_mass)
  reacher:  (arm_mass, hand_mass, damping) hand includes the fingertip body
Optional extra last entry (stress test "dummy parameter", controls.py): a
scale on a constant that is FIXED in the data -- gravity (pendulum,
cartpole) or upper-arm length (reacher). Absent = 1, unchanged behaviour.
One world-model step = frameskip (5) wrapper steps x action_repeat (2)
physics steps; the action block is the 5 wrapper actions concatenated.
"""

import math

import torch
from torch import nn

G = 9.81


class DMCSolver(nn.Module):
    theta_names: tuple = ()
    state_names: tuple = ()
    action_dim: int = 1
    dt: float = 0.02
    action_repeat: int = 2
    frameskip: int = 5
    lo, hi = 0.2, 5.0
    v_max = 200.0

    def __init__(self):
        super().__init__()
        k = len(self.theta_names)
        self.register_buffer('theta_lo', torch.full((k,), self.lo))
        self.register_buffer('theta_hi', torch.full((k,), self.hi))
        self.register_buffer('theta_nominal', torch.ones(k))

    @property
    def theta_dim(self):
        return len(self.theta_names)

    # bounded parametrisation in log space
    def bound(self, raw):
        llo, lhi = math.log(self.lo), math.log(self.hi)
        return torch.exp(llo + (lhi - llo) * torch.sigmoid(raw))

    def raw_for(self, theta):
        llo, lhi = math.log(self.lo), math.log(self.hi)
        p = ((theta.clamp(self.lo * 1.0001, self.hi * 0.9999).log() - llo)
             / (lhi - llo))
        return torch.log(p / (1 - p))

    def forward(self, state, action_block, theta):
        """state (..., S), action_block (..., frameskip*A), theta (..., K)."""
        q, v = self.to_qv(state)
        a = action_block.reshape(*action_block.shape[:-1], self.frameskip,
                                 self.action_dim)
        for k in range(self.frameskip):
            u = a[..., k, :]
            for _ in range(self.action_repeat):
                q, v = self.step(q, v, u, theta)
                # far outside the data (|v| < ~30); only stops extreme theta
                # guesses from diverging to inf/NaN during probe training
                v = v.clamp(-self.v_max, self.v_max)
        return self.from_qv(q, v)


class PendulumDMC(DMCSolver):
    """Hinge about +y at the pivot; q = 0 upright (com straight above)."""

    theta_names = ('pole_mass', 'damping')
    state_names = ('cos', 'sin', 'qdot')
    action_dim = 1
    dt = 0.02
    m0, d, icom, b0, gear = 1.0, 0.5, 0.001, 0.1, 1.0

    def to_qv(self, s):
        return torch.atan2(s[..., 1], s[..., 0]), s[..., 2]

    def from_qv(self, q, v):
        return torch.stack([torch.cos(q), torch.sin(q), v], -1)

    def step(self, q, v, u, th):
        s, sb = th[..., 0], th[..., 1]
        m = self.m0 * s
        J = self.icom * s + m * self.d ** 2
        b = self.b0 * sb
        h = self.dt
        g = G * th[..., 2] if th.shape[-1] > 2 else G
        f = self.gear * u[..., 0] - b * v + m * g * self.d * torch.sin(q)
        v = v + h * f / (J + h * b)
        return q + h * v, v


class CartpoleDMC(DMCSolver):
    """Cart on a slider (x), pole hinge about +y at the cart; q = 0 upright."""

    theta_names = ('cart_mass', 'pole_mass')
    state_names = ('x', 'cos', 'sin', 'xdot', 'qdot')
    action_dim = 1
    dt = 0.01
    mc0, mp0, d, ip0 = 1.0, 0.1, 0.5, 0.009424592767295598
    bx, bq, gear = 0.0005, 2e-6, 10.0

    def to_qv(self, s):
        q = torch.stack([s[..., 0], torch.atan2(s[..., 2], s[..., 1])], -1)
        return q, s[..., 3:5]

    def from_qv(self, q, v):
        x, a = q[..., 0], q[..., 1]
        return torch.stack([x, torch.cos(a), torch.sin(a), v[..., 0],
                            v[..., 1]], -1)

    def acc(self, q, v, u, th):
        mc, mp = self.mc0 * th[..., 0], self.mp0 * th[..., 1]
        ip = self.ip0 * th[..., 1]
        a, xd, ad = q[..., 1], v[..., 0], v[..., 1]
        c, s = torch.cos(a), torch.sin(a)
        m11, m12, m22 = mc + mp, mp * self.d * c, ip + mp * self.d ** 2
        f1 = self.gear * u[..., 0] - self.bx * xd + mp * self.d * s * ad ** 2
        g = G * th[..., 2] if th.shape[-1] > 2 else G
        f2 = -self.bq * ad + mp * g * self.d * s
        det = m11 * m22 - m12 * m12
        return torch.stack([(m22 * f1 - m12 * f2) / det,
                            (m11 * f2 - m12 * f1) / det], -1)

    def step(self, q, v, u, th):
        h = self.dt
        k1q, k1v = v, self.acc(q, v, u, th)
        k2q, k2v = v + h / 2 * k1v, self.acc(q + h / 2 * k1q, v + h / 2 * k1v, u, th)
        k3q, k3v = v + h / 2 * k2v, self.acc(q + h / 2 * k2q, v + h / 2 * k2v, u, th)
        k4q, k4v = v + h * k3v, self.acc(q + h * k3q, v + h * k3v, u, th)
        q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        return q, v


class ReacherDMC(DMCSolver):
    """Planar 2-link arm, hinges about +z; wrist angle relative to arm."""

    theta_names = ('arm_mass', 'hand_mass', 'damping')
    state_names = ('cos1', 'sin1', 'cos2', 'sin2', 'q1dot', 'q2dot')
    action_dim = 2
    dt = 0.02
    l1 = 0.12
    m1, r1, i1 = 0.04188790204786391, 0.06, 6.33135639453463e-05
    mh, rh, ih = 0.03560471674068432, 0.05, 3.9175660390264734e-05
    mf, rf, if_ = 0.004188790204786391, 0.12, 1.6755160819145565e-07
    b0, gear = 0.01, 0.05

    def to_qv(self, s):
        q = torch.stack([torch.atan2(s[..., 1], s[..., 0]),
                         torch.atan2(s[..., 3], s[..., 2])], -1)
        return q, s[..., 4:6]

    def from_qv(self, q, v):
        return torch.stack([torch.cos(q[..., 0]), torch.sin(q[..., 0]),
                            torch.cos(q[..., 1]), torch.sin(q[..., 1]),
                            v[..., 0], v[..., 1]], -1)

    def step(self, q, v, u, th):
        s1, s2, sb = th[..., 0], th[..., 1], th[..., 2]
        m1, i1 = self.m1 * s1, self.i1 * s1
        mh, mf = self.mh * s2, self.mf * s2
        m2 = mh + mf
        r2 = (mh * self.rh + mf * self.rf) / m2
        i2 = (self.ih * s2 + mh * (self.rh - r2) ** 2
              + self.if_ * s2 + mf * (self.rf - r2) ** 2)
        b = self.b0 * sb
        l1 = self.l1 * th[..., 3] if th.shape[-1] > 3 else self.l1
        w1, w2 = v[..., 0], v[..., 1]
        c2, s2_ = torch.cos(q[..., 1]), torch.sin(q[..., 1])
        a22 = i2 + m2 * r2 ** 2
        m11 = i1 + m1 * self.r1 ** 2 + a22 + m2 * (l1 ** 2 + 2 * l1 * r2 * c2)
        m12 = a22 + m2 * l1 * r2 * c2
        hh = m2 * l1 * r2 * s2_
        t1 = self.gear * u[..., 0] - b * w1 + hh * (2 * w1 * w2 + w2 * w2)
        t2 = self.gear * u[..., 1] - b * w2 - hh * w1 * w1
        h = self.dt
        # implicit damping: (M + h b I) dv = h t
        A11, A12, A22 = m11 + h * b, m12, a22 + h * b
        det = A11 * A22 - A12 * A12
        dv1 = h * (A22 * t1 - A12 * t2) / det
        dv2 = h * (A11 * t2 - A12 * t1) / det
        v = torch.stack([w1 + dv1, w2 + dv2], -1)
        return q + h * v, v


DUMMY = {'pendulum': 'gravity', 'cartpole': 'gravity', 'reacher': 'arm_length'}


def with_dummy(task):
    """Solver with one extra theta entry that the data held fixed at 1."""
    base = SOLVERS[task]

    class Dummy(base):
        theta_names = base.theta_names + (DUMMY[task],)
    return Dummy()


class PushTSlideSolver(DMCSolver):
    """R17 PushT-Slide: free sliding of the block under linear / angular floor drag.

    Pymunk sub-step order (cpSpaceStep): positions move with the current velocity, then the
    velocity function scales velocity by r = exp(-c dt). Over n = 10 sub-steps of dt = 0.01 s
    (one 10 Hz control step): x' = x + v dt sum_{k<n} r^k, v' = v r^n; same for the angle with the
    angular coefficient. Exact while the block touches nothing; contact steps are masked (limit=1).
    State: block x, y (px), cos a, sin a, vx, vy (px/s), w (rad/s). θ scales c_lin = 2 /s, c_ang = 3 /s.
    """
    theta_names = ('lin_drag', 'ang_drag')
    state_names = ('x', 'y', 'cos_a', 'sin_a', 'vx', 'vy', 'w')
    action_dim = 2
    frameskip = 1
    action_repeat = 1
    dt = 0.01
    n_sub = 10
    c0 = (2.0, 3.0)
    v_max = 5000.0

    def forward(self, state, action_block, theta):
        s = self.step(state, None, None, theta)[0]
        return torch.cat([s[..., :4], s[..., 4:].clamp(-self.v_max, self.v_max)], -1)

    def step(self, s, v, u, th):
        cl, ca = self.c0[0] * th[..., 0], self.c0[1] * th[..., 1]
        rl, ra = torch.exp(-cl * self.dt), torch.exp(-ca * self.dt)
        n = self.n_sub
        gl = (1 - rl ** n) / (1 - rl).clamp_min(1e-9) * self.dt  # dt * sum_{k<n} r^k
        ga = (1 - ra ** n) / (1 - ra).clamp_min(1e-9) * self.dt
        x, y, c, sn, vx, vy, w = s.unbind(-1)
        x, y = x + vx * gl, y + vy * gl
        da = w * ga
        c, sn = c * torch.cos(da) - sn * torch.sin(da), sn * torch.cos(da) + c * torch.sin(da)
        vx, vy, w = vx * rl ** n, vy * rl ** n, w * ra ** n
        return torch.stack([x, y, c, sn, vx, vy, w], -1), None


SOLVERS = {'pendulum': PendulumDMC, 'cartpole': CartpoleDMC,
           'reacher': ReacherDMC, 'pusht_slide': PushTSlideSolver}
ENV_IDS = {'pendulum': 'swm/PendulumDMControl-v0',
           'cartpole': 'swm/CartpoleDMControl-v0',
           'reacher': 'swm/ReacherDMControl-v0'}
