"""Figure catalogue for the PhysWM paper: every figure idea in
'Figure Design Guide for a Paper on Unread Physics in Video World Models.md',
drawn once, labelled. Run: python3 paper/figure_catalog/make_figs.py
Writes paper/figure_catalog/figs/*.pdf (then compile catalog.tex).

Status of each figure is stated in catalog.tex:
  REAL    numbers from notes/realwm-findings.md / runs/
  TOY     curves from a small pendulum / block simulation, for illustration
  SCHEMA  concept drawing, no data
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patches as P  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
os.makedirs(OUT, exist_ok=True)

# ---------------- palette (from the guide's global vocabulary) ----------------
AMBER = '#E69F00'   # physical parameters / dials
AMB_L = '#FBE3B0'
BLUE = '#3B6FB6'    # high-level semantics / predictor
BLUE_L = '#D6E4F5'
ICE = '#7FC8E8'     # frozen model outline
ICE_L = '#EEF7FB'
GREEN = '#2E9E44'   # probe
GREY = '#8A8A8A'    # equation, default physics
GREY_L = '#EDEDED'
ORANGE = '#E8590C'  # recovered physics rollout
RED = '#D9534F'     # error
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def canvas(w, h, W=10, H=None):
    fig, ax = plt.subplots(figsize=(w, h))
    H = H if H is not None else W * h / w
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


def callout(ax, n, x, y, col='black'):
    """Numbered label marker (explained in the catalogue text)."""
    ax.add_patch(P.Circle((x, y), 0.17, fc='white', ec=col, lw=1.0, zorder=20))
    ax.text(x, y, str(n), ha='center', va='center', fontsize=6.5, fontweight='bold', color=col, zorder=21)


# ---------------- icons ----------------
def dial(ax, x, y, r, frac, label, col=AMBER, unplugged=False, fs=7):
    fc = GREY_L if unplugged else AMB_L
    ec = GREY if unplugged else col
    ax.add_patch(P.Circle((x, y), r, fc=fc, ec=ec, lw=1.2, zorder=5))
    for k in range(9):
        a = np.deg2rad(225 - 270 * k / 8)
        ax.plot([x + 0.78 * r * np.cos(a), x + 0.95 * r * np.cos(a)],
                [y + 0.78 * r * np.sin(a), y + 0.95 * r * np.sin(a)], color=ec, lw=0.6, zorder=6)
    a = np.deg2rad(225 - 270 * frac)
    ax.plot([x, x + 0.7 * r * np.cos(a)], [y, y + 0.7 * r * np.sin(a)], color='black', lw=1.3, zorder=7)
    ax.add_patch(P.Circle((x, y), 0.08 * r, fc='black', zorder=8))
    ax.text(x, y - r - 0.15, label, ha='center', va='top', fontsize=fs, color='black' if not unplugged else GREY)


def padlock(ax, x, y, s=0.25):
    ax.add_patch(P.FancyBboxPatch((x - s, y - s * 0.9), 2 * s, 1.4 * s, boxstyle='round,pad=0.01',
                                  fc=GREY, ec='black', lw=0.8, zorder=10))
    ax.add_patch(P.Arc((x, y + 0.5 * s), 1.2 * s, 1.4 * s, theta1=0, theta2=180, lw=1.4, color='black', zorder=10))
    ax.add_patch(P.Circle((x, y - 0.25 * s), 0.15 * s, fc='black', zorder=11))


def snowflake(ax, x, y, s=0.22, col=ICE):
    for k in range(3):
        a = np.pi * k / 3
        dx, dy = s * np.cos(a), s * np.sin(a)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=col, lw=1.4, zorder=12, solid_capstyle='round')
        for sgn in (1, -1):
            bx, by = x + sgn * 0.6 * dx, y + sgn * 0.6 * dy
            for b in (np.pi / 4, -np.pi / 4):
                aa = a + (0 if sgn > 0 else np.pi) + b
                ax.plot([bx, bx + 0.3 * s * np.cos(aa)], [by, by + 0.3 * s * np.sin(aa)], color=col, lw=1, zorder=12)


def loupe(ax, x, y, r=0.3, col=GREEN):
    ax.add_patch(P.Circle((x, y), r, fc='white', ec=col, lw=2.2, alpha=0.95, zorder=13))
    ax.plot([x + 0.7 * r, x + 1.6 * r], [y - 0.7 * r, y - 1.6 * r], color=col, lw=3.2, zorder=13,
            solid_capstyle='round')


def box(ax, x, y, w, h, text='', fc='white', ec='black', lw=1.0, ls='-', fs=7.5, z=1, tc='black', round_=True):
    ax.add_patch(P.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02' if round_ else 'square,pad=0',
                                  fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, zorder=z + 1, color=tc)


def arrow(ax, x0, y0, x1, y1, col='black', lw=1.2, ls='-', rad=0.0, hw=6, z=4):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle=f'-|>,head_width={hw / 20},head_length={hw / 12}', color=col, lw=lw,
                                ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def pendulum(ax, x, y, L, ang, col='#333333', r=0.16, alpha=1.0, lw=1.4):
    bx, by = x + L * np.sin(ang), y - L * np.cos(ang)
    ax.plot([x - 0.25, x + 0.25], [y, y], color=GREY, lw=2, alpha=alpha)
    ax.plot([x, bx], [y, by], color=col, lw=lw, alpha=alpha)
    ax.add_patch(P.Circle((bx, by), r, fc=col, ec=col, alpha=alpha, zorder=5))


def tower(ax, x, y, w=1.6, fh=0.55, n=4, bottom_fill=1.0, upper_fill=(1.0, 1.0, 1.0), gap=False,
          dials=False, width_bottom=None):
    """Abstraction tower: floor 0 = low-level physics (amber), floors 1.. = semantics (blue).
    width = how filled a level is (the reference post's 'width')."""
    for i in range(n):
        fy = y + i * fh + (0.4 if (gap and i > 0) else 0)
        if i == 0:
            ww = w * (width_bottom if width_bottom is not None else 1)
            ax.add_patch(P.Rectangle((x + (w - ww) / 2, fy), ww, fh * 0.9, fc='white', ec=AMBER, lw=1.0))
            ax.add_patch(P.Rectangle((x + (w - ww) / 2, fy), ww * bottom_fill, fh * 0.9, fc=AMB_L, ec='none'))
            if dials and bottom_fill > 0.4:
                for k, lab in enumerate(['m', 'c', r'$\mu$']):
                    dial(ax, x + (w - ww) / 2 + ww * (k + 0.5) / 3, fy + fh * 0.45, fh * 0.3,
                         [0.3, 0.6, 0.8][k], '', fs=5)
        else:
            f = upper_fill[i - 1] if i - 1 < len(upper_fill) else 1.0
            ww = w * (1 - 0.12 * i)
            ax.add_patch(P.Rectangle((x + (w - ww) / 2, fy), ww, fh * 0.9, fc='white', ec=BLUE, lw=1.0))
            ax.add_patch(P.Rectangle((x + (w - ww) / 2, fy), ww * f, fh * 0.9, fc=BLUE_L, ec='none'))
    return y + n * fh + (0.4 if gap else 0)


def pend_sim(c=0.3, m=1.0, g_l=9.81, T=6.0, dt=0.01, th0=0.8, w0=0.0, u=None, steps=None):
    """Forced damped pendulum  m*th'' = u(t) - c*th' - m*g/l*sin(th)  (RK4)."""
    n = steps or int(T / dt)
    th, w = th0, w0
    out = np.zeros(n)
    tt = np.arange(n) * dt
    uu = u(tt) if u is not None else np.zeros(n)

    def f(th, w, uk):
        return w, (uk - c * w) / m - g_l * np.sin(th)

    for k in range(n):
        out[k] = th
        k1 = f(th, w, uu[k])
        k2 = f(th + dt / 2 * k1[0], w + dt / 2 * k1[1], uu[k])
        k3 = f(th + dt / 2 * k2[0], w + dt / 2 * k2[1], uu[k])
        k4 = f(th + dt * k3[0], w + dt * k3[1], uu[k])
        th += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return tt, out


# ================= REAL NUMBERS (notes/realwm-findings.md) =================
TASKS = ['Pendulum', 'CartPole', 'Reacher']
DEFAULT = np.array([0.044, 0.146, 0.297])
E12 = {  # probe error, mean of 3 seeds
    'raw pixels 16x16': [0.034, 0.111, 0.189],
    'autoencoder (no dynamics)': [0.044, 0.093, 0.149],
    'V-JEPA 2-L': [0.035, 0.093, 0.161],
    'V-JEPA 2-H': [0.035, 0.095, 0.174],
    'V-JEPA 2-G': [0.035, 0.099, 0.163],
    'DINO-WM': [0.031, 0.091, 0.130],
    'PLDM': [0.025, 0.075, 0.155],
    'LeWM': [0.018, 0.060, 0.108],
}
CTRL = {'LeWM': [0.018, 0.060, 0.108], 'untrained LeWM': [0.045, 0.155, 0.303],
        'scrambled time': [0.050, 0.155, 0.268]}
TC = {'control': [1.11, 1.16, 0.87], 'probe': [0.56, 0.51, 0.36], 'oracle': [0.08, 0.41, 0.10]}
IDENT = [  # (model, task, param, CRLB std log theta, latent R2, true-state R2)
    ('lewm', 'pendulum', 'pole mass', 0.0197, 0.77, 0.83), ('lewm', 'pendulum', 'damping', 0.0528, 0.55, 0.31),
    ('lewm', 'cartpole', 'cart mass', 0.0047, 0.83, 0.98), ('lewm', 'cartpole', 'pole mass', 0.0686, -0.17, -0.11),
    ('lewm', 'reacher', 'arm mass', 0.0487, -0.18, -0.07), ('lewm', 'reacher', 'hand mass', 0.0116, 0.20, 0.56),
    ('lewm', 'reacher', 'damping', 0.0023, 0.94, 0.98),
    ('dinowm', 'pendulum', 'pole mass', 0.0197, 0.28, 0.83), ('dinowm', 'pendulum', 'damping', 0.0528, 0.32, 0.31),
    ('dinowm', 'cartpole', 'cart mass', 0.0047, 0.56, 0.98), ('dinowm', 'cartpole', 'pole mass', 0.0686, -0.27, -0.11),
    ('dinowm', 'reacher', 'arm mass', 0.0487, -0.32, -0.07), ('dinowm', 'reacher', 'hand mass', 0.0116, 0.09, 0.56),
    ('dinowm', 'reacher', 'damping', 0.0023, 0.90, 0.98),
    ('lewmft', 'reacher', 'arm mass', 0.0487, -0.25, -0.07), ('lewmft', 'reacher', 'hand mass', 0.0116, 0.22, 0.56),
    ('lewmft', 'reacher', 'damping', 0.0023, 0.96, 0.98),
    ('lewmpre', 'reacher', 'arm mass', 0.0487, -0.22, -0.07), ('lewmpre', 'reacher', 'hand mass', 0.0116, 0.18, 0.56),
    ('lewmpre', 'reacher', 'damping', 0.0023, 0.95, 0.98)]


def removed(err):
    return 100 * (1 - np.asarray(err) / DEFAULT)


# =====================================================================
# FIG 1A  four towers
# =====================================================================
def fig1a():
    fig, ax = canvas(7.2, 2.9, W=14.4)
    titles = ['(i) Ideal:\nfull and tall', '(ii) Tall but thin\nat the bottom', '(iii) What we find:\nfilled but unread',
              '(iv) Connected\n(our feedback)']
    xs = [0.6, 4.2, 7.8, 11.4]
    for i, (x, t) in enumerate(zip(xs, titles)):
        bf = [1.0, 0.25, 1.0, 1.0][i]
        top = tower(ax, x, 0.9, w=2.2, fh=0.7, n=4, bottom_fill=bf, gap=(i == 2), dials=(i in (2, 3)),
                    width_bottom=[1.0, 0.45, 1.0, 1.0][i])
        ax.text(x + 1.1, 0.45, t, ha='center', va='top', fontsize=7.5, fontweight='bold' if i == 2 else None)
        if i == 2:
            # the break between the physics floor and the floors above
            gy = 0.9 + 0.7 * 0.9 + 0.2
            ax.plot([x - 0.1, x + 2.3], [gy, gy], color=RED, lw=1.2, ls='--')
            ax.text(x + 2.35, gy, 'no\nconnection', fontsize=5.5, color=RED, va='center')
            box(ax, x + 0.2, top + 0.12, 1.8, 0.42, 'next frame \u2713', fc=BLUE_L, ec=BLUE, fs=6.5)
            box(ax, x + 0.2, top + 0.65, 1.8, 0.42, 'why? \u2717', fc='white', ec=RED, fs=6.5, ls='--')
            callout(ax, 3, x - 0.15, 1.25)
            callout(ax, 4, x - 0.15, gy + 0.05)
            callout(ax, 5, x - 0.05, top + 0.6)
        if i == 3:
            loupe(ax, x + 2.55, 1.25, r=0.2)
            arrow(ax, x + 2.65, 1.5, x + 2.0, 2.65, col=GREEN, lw=1.6, rad=0.35)
            ax.text(x + 1.1, top + 0.25, '5-step error \u00f7 2\u20133', ha='center', fontsize=7, color=GREEN,
                    fontweight='bold')
            callout(ax, 6, x + 2.95, 1.0)
        if i == 1:
            callout(ax, 2, x - 0.15, 1.25)
            ax.text(x + 1.1, top + 0.3, 'what people assume\nabout SSL video encoders', ha='center', fontsize=6,
                    style='italic', color=GREY)
        if i == 0:
            callout(ax, 1, x - 0.15, 1.25)
    ax.text(0.1, 1.2, 'physics', rotation=90, fontsize=6, color=AMBER, va='center')
    ax.text(0.1, 2.7, 'semantics', rotation=90, fontsize=6, color=BLUE, va='center')
    save(fig, 'f1a_towers')


# =====================================================================
# FIG 1B  same next step, different why (ice vs rubber)
# =====================================================================
def fig1b():
    fig, ax = canvas(7.2, 3.0, W=14.4)
    t = np.linspace(0, 1, 6)
    for row, (lab, mu, yb) in enumerate([('ice  (low \u03bc)', 0.15, 3.4), ('rubber  (high \u03bc)', 0.9, 0.9)]):
        ax.plot([0.5, 8.2], [yb, yb], color='black', lw=1)
        ax.text(0.5, yb + 1.45, lab, fontsize=8, fontweight='bold')
        x0 = 0.8

        def slide(D):  # stops after distance D, decelerating uniformly
            return x0 + D * (1 - (1 - t) ** 2)
        true_x = slide(6.3 if mu < 0.5 else 2.2)
        pred_x = slide(4.2)  # predictor: average friction for both
        for k, (tx, px) in enumerate(zip(true_x, pred_x)):
            a = 0.25 + 0.75 * k / 5
            ax.add_patch(P.Rectangle((tx, yb), 0.5, 0.42, fc='#555555', alpha=a, ec='none'))
            ax.add_patch(P.Rectangle((px, yb + 0.55), 0.5, 0.42, fc='none', ec=BLUE, ls='--', lw=0.9, alpha=a))
        ax.text(8.3, yb + 0.2, 'true', fontsize=6.5, color='#555555', va='center')
        ax.text(8.3, yb + 0.76, 'predicted', fontsize=6.5, color=BLUE, va='center')
        # probe readout
        box(ax, 10.6, yb + 0.1, 1.6, 0.9, 'frozen\nencoder', fc=ICE_L, ec=ICE, lw=1.4)
        snowflake(ax, 12.05, yb + 0.85, s=0.16)
        loupe(ax, 12.7, yb + 0.6, r=0.2)
        dial(ax, 13.6, yb + 0.55, 0.35, 0.15 if mu < 0.5 else 0.85, r'$\hat\mu$ ' + ('low' if mu < 0.5 else 'high'))
        arrow(ax, 9.5, yb + 0.55, 10.55, yb + 0.55, lw=0.8)
    callout(ax, 1, 0.25, 3.6)
    callout(ax, 2, 8.05, 4.35)
    callout(ax, 3, 8.05, 3.15)
    callout(ax, 4, 12.7, 4.45)
    ax.text(7.2, 0.05, 'The latent contains \u03bc.  The predictor ignores it.', ha='center', fontsize=8.5,
            fontweight='bold')
    save(fig, 'f1b_ice_rubber')


# =====================================================================
# FIG 2  probing process, key for a fixed lock
# =====================================================================
def fig2():
    fig = plt.figure(figsize=(7.4, 2.9))
    ax = fig.add_axes([0, 0, 0.66, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10 * 2.9 / (7.4 * 0.66))
    ax.set_aspect('equal')
    ax.axis('off')
    # filmstrip
    for k in range(4):
        ax.add_patch(P.Rectangle((0.15 + k * 0.05, 2.6 - k * 0.55), 0.9, 0.5, fc='white', ec='black', lw=0.7))
        pendulum(ax, 0.6 + k * 0.05, 3.03 - k * 0.55, 0.3, 0.7 * np.cos(1.2 * k), r=0.05, lw=0.8)
    ax.text(0.6, 3.25, 'video', ha='center', fontsize=7)
    callout(ax, 1, 0.1, 3.3)
    # frozen WM
    box(ax, 1.6, 1.3, 2.1, 1.9, '', fc=ICE_L, ec=ICE, lw=1.8)
    ax.text(2.45, 2.95, 'frozen world model', ha='center', fontsize=6.5)
    snowflake(ax, 3.5, 2.95, s=0.13)
    for j in range(8):
        ax.add_patch(P.Rectangle((1.8 + j * 0.21, 1.75), 0.19, 0.4,
                                 fc=plt.cm.Blues(0.25 + 0.6 * ((j * 37) % 8) / 8), ec='white'))
    ax.text(2.65, 1.5, 'latent z', ha='center', fontsize=6.5)
    callout(ax, 2, 1.55, 3.35)
    arrow(ax, 1.15, 2.2, 1.6, 2.2)
    # loupe (small)
    loupe(ax, 3.1, 1.95, r=0.22)
    callout(ax, 3, 3.45, 1.4)
    # dials
    arrow(ax, 3.7, 2.1, 4.25, 2.1, col=GREEN)
    dial(ax, 4.7, 2.75, 0.3, 0.62, 'm  mass')
    dial(ax, 4.7, 1.65, 0.3, 0.35, 'c  damping')
    dial(ax, 4.7, 0.55, 0.3, 0.5, 'dummy', unplugged=True)
    ax.plot([5.0, 5.35, 5.45], [0.55, 0.55, 0.75], color=GREY, lw=1, ls=':')
    ax.text(5.5, 0.8, 'unplugged', fontsize=5.5, color=GREY, zorder=30, bbox=dict(fc='white', ec='none', pad=0.5))
    callout(ax, 4, 4.2, 3.3)
    callout(ax, 5, 4.2, 0.95)
    # equation lock
    box(ax, 6.0, 1.45, 2.6, 1.3, '', fc=GREY_L, ec='black', lw=1.2)
    ax.text(7.3, 2.25, r'$m\ddot\phi = u - c\,\dot\phi - m\frac{g}{l}\sin\phi$', ha='center', fontsize=8)
    ax.text(7.3, 1.75, 'fixed equation', ha='center', fontsize=6.5, color='#555555')
    padlock(ax, 8.5, 2.85, s=0.17)
    arrow(ax, 5.0, 2.75, 6.0, 2.3, col=AMBER)
    arrow(ax, 5.0, 1.65, 6.0, 1.9, col=AMBER)
    callout(ax, 6, 6.0, 3.0)
    arrow(ax, 8.6, 2.1, 9.7, 2.1)
    # gradient back to the probe only
    ax.annotate('', xy=(3.25, 1.72), xytext=(9.4, 1.3), zorder=2, arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.3, ls='--',
                connectionstyle='arc3,rad=-0.25'))
    ax.text(7.6, 0.75, 'gradient: probe only', color=RED, fontsize=6.5, ha='center')
    callout(ax, 8, 8.9, 0.75, col=RED)
    # plot
    ax2 = fig.add_axes([0.69, 0.2, 0.3, 0.62])
    u = lambda tt: 2.5 * np.sin(1.3 * tt) * (tt < 3)  # noqa: E731
    t, true = pend_sim(c=0.9, m=1.0, u=u, T=6)
    _, dflt = pend_sim(c=0.25, m=1.0, u=u, T=6)
    _, rec = pend_sim(c=0.85, m=1.0, u=u, T=6)
    idx = np.arange(0, len(t), 25)
    ax2.plot(t, dflt, color=GREY, ls='--', lw=1.2, label='default physics')
    ax2.plot(t, rec, color=ORANGE, lw=1.6, label='recovered physics')
    ax2.scatter(t[idx], true[idx] + 0.01 * np.random.default_rng(0).standard_normal(len(idx)), s=7, color='black',
                zorder=5, label='measured')
    for i in idx[::2]:
        ax2.plot([t[i], t[i]], [true[i], dflt[i]], color=RED, lw=0.8, alpha=0.6)
    ax2.set_xlabel('time (s)')
    ax2.set_ylabel('angle (rad)')
    ax2.legend(fontsize=5.5, frameon=False, loc='upper right')
    ax2.set_title('\u221259\u201364% error vs default\n(LeWM, 3 tasks)', fontsize=7)
    fig.text(0.68, 0.88, '7', fontsize=7, fontweight='bold',
             bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='black'))
    save(fig, 'f2_key_lock')


# =====================================================================
# FIG 3  capacity argument: (a) lock & key, (b) radio, (c) error landscape
# =====================================================================
def fig3a():
    fig, ax = canvas(6.0, 2.4, W=12)
    # lock body with pins
    box(ax, 5.0, 0.7, 3.6, 2.6, '', fc=GREY_L, ec='black', lw=1.4)
    padlock(ax, 8.35, 3.05, s=0.22)
    ax.text(6.6, 3.0, 'fixed equation (lock)', ha='center', fontsize=7)
    pins = [('m', 1.0), ('c', 0.6), (r'$\mu$', 1.3)]
    for k, (lab, h) in enumerate(pins):
        px = 5.6 + k * 1.1
        ax.add_patch(P.Rectangle((px, 1.6), 0.35, h, fc=AMB_L, ec=AMBER))
        ax.text(px + 0.17, 1.4, lab, ha='center', fontsize=7)
    # key with matching teeth
    ax.add_patch(P.Circle((1.0, 1.75), 0.55, fc='white', ec=GREEN, lw=2))
    ax.add_patch(P.Rectangle((1.55, 1.6), 3.2, 0.3, fc='white', ec=GREEN, lw=1.5))
    for k, (_, h) in enumerate(pins):
        px = 2.2 + k * 0.7
        ax.add_patch(P.Rectangle((px, 1.9), 0.35, 0.5 * h, fc=GREEN, alpha=0.5, ec=GREEN))
    ax.add_patch(P.Rectangle((4.3, 1.9), 0.25, 0.5, fc=GREY_L, ec=GREY, ls='--'))
    ax.text(4.42, 2.55, 'dummy\ntooth', fontsize=5.5, color=GREY, ha='center')
    ax.text(1.0, 1.75, 'small\nprobe', ha='center', va='center', fontsize=6.5, color=GREEN)
    # crowbar
    ax.plot([9.6, 11.6], [0.8, 2.6], color='#7a4a2a', lw=5, solid_capstyle='round')
    ax.plot([11.6, 11.9], [2.6, 2.4], color='#7a4a2a', lw=5, solid_capstyle='round')
    ax.text(10.6, 0.1, 'big probe = crowbar\n(no channel to force here)', fontsize=6, ha='center')
    ax.plot([10.0, 11.8], [1.2, 2.2], color=RED, lw=1.2)
    callout(ax, 1, 0.3, 2.5)
    callout(ax, 2, 5.0, 3.45)
    callout(ax, 3, 4.4, 3.2)
    callout(ax, 4, 9.4, 2.4)
    save(fig, 'f3a_lock_key')


def fig3b():
    fig, ax = canvas(6.0, 2.4, W=12)
    box(ax, 0.5, 0.4, 6.5, 3.2, '', fc='#f6f0e6', ec='#7a4a2a', lw=2)
    ax.add_patch(P.Circle((1.9, 2.0), 1.0, fc='#ddd', ec='#7a4a2a', lw=1.2))
    for rr in (0.3, 0.6, 0.85):
        ax.add_patch(P.Circle((1.9, 2.0), rr, fc='none', ec='#999', lw=0.6))
    ax.text(1.9, 0.65, 'speaker', ha='center', fontsize=6)
    for k, (lab, f, unp) in enumerate([('mass', 0.6, False), ('damping', 0.3, False), ('friction', 0.75, False),
                                       ('dummy', 0.5, True)]):
        dial(ax, 3.6 + k * 0.95, 2.5, 0.33, f, lab, unplugged=unp, fs=6)
    for k in range(3):
        ax.plot([3.6 + k * 0.95, 3.6 + k * 0.95, 2.9], [2.15 - 0.4, 1.3 - 0.1 * k, 1.3 - 0.1 * k],
                color=AMBER, lw=0.8)
    ax.plot([6.45, 6.45, 6.6], [1.75, 1.35, 1.25], color=GREY, lw=0.8, ls=':')
    ax.text(6.5, 1.05, 'not wired', fontsize=5.5, color=GREY, ha='center')
    # song vs measured
    ax2 = fig.add_axes([0.62, 0.22, 0.36, 0.6])
    t = np.linspace(0, 6, 300)
    ax2.plot(t, np.exp(-0.3 * t) * np.sin(3 * t), color='black', lw=1.2, label='the song = measured motion')
    ax2.plot(t, np.exp(-0.1 * t) * np.sin(3.3 * t), color=GREY, ls='--', lw=1, label='knobs at default')
    ax2.plot(t, np.exp(-0.29 * t) * np.sin(3.02 * t), color=ORANGE, lw=1, label='knobs tuned by probe')
    ax2.legend(fontsize=5.5, frameon=False, loc='upper right')
    ax2.set_yticks([])
    ax2.set_xlabel('time')
    callout(ax, 1, 0.6, 3.4)
    callout(ax, 2, 6.75, 3.2)
    save(fig, 'f3b_radio')


def fig3c():
    rng = np.random.default_rng(1)
    u = lambda tt: 2.0 * np.sin(1.1 * tt) + 1.2 * np.sin(2.7 * tt)  # noqa: E731
    m0, c0 = 1.0, 0.6
    _, ref = pend_sim(c=c0, m=m0, u=u, T=3, dt=0.02)
    ms = np.exp(np.linspace(np.log(0.4), np.log(2.5), 45))
    cs = np.exp(np.linspace(np.log(0.15), np.log(2.4), 45))
    E = np.zeros((len(cs), len(ms)))
    for i, c in enumerate(cs):
        for j, m in enumerate(ms):
            _, y = pend_sim(c=c, m=m, u=u, T=3, dt=0.02)
            E[i, j] = np.sqrt(np.mean((y - ref) ** 2))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axs[0]
    cf = ax.contourf(ms, cs, np.log10(E + 1e-4), levels=18, cmap='Greys_r')
    ax.contour(ms, cs, np.log10(E + 1e-4), levels=8, colors='white', linewidths=0.4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.scatter([m0], [c0], marker='*', s=120, color=AMBER, ec='black', zorder=5, label='true (m, c)')
    est = np.exp(np.log([m0, c0]) + 0.08 * rng.standard_normal((25, 2)))
    ax.scatter(est[:, 0], est[:, 1], s=8, color=GREEN, zorder=4, label='probe estimates (25 clips)')
    ax.scatter([1.0], [0.3], marker='x', s=40, color=RED, zorder=5, label='default physics')
    ax.set_xlabel('mass m  (log)')
    ax.set_ylabel('damping c  (log)')
    ax.legend(fontsize=5.5, loc='upper left', frameon=True)
    ax.set_title('one bowl, minimum at the true parameters', fontsize=7.5)
    plt.colorbar(cf, ax=ax, label='log10 reproduction error', shrink=0.85)
    ax = axs[1]
    ds = np.linspace(0.3, 3.0, 45)
    Ed = np.tile(E[np.argmin(abs(cs - c0))][None, :], (len(ds), 1))
    ax.contourf(ms, ds, np.log10(Ed + 1e-4), levels=18, cmap='Greys_r')
    ax.set_xscale('log')
    ax.axhline(1.0, color=AMBER, lw=1, ls=':')
    ax.text(0.45, 1.06, 'dummy true value = 1', fontsize=5.5, color=AMBER)
    ax.set_xlabel('mass m  (log)')
    ax.set_ylabel('dummy d')
    ax.set_title('dummy direction: flat valley', fontsize=7.5)
    for a, n, x, y in [(axs[0], 1, 2.2, 2.1), (axs[0], 2, 1.25, 0.75), (axs[0], 3, 0.62, 1.15),
                       (axs[1], 4, 1.8, 2.6)]:
        a.text(x, y, str(n), fontsize=6.5, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='black'), zorder=10)
    fig.tight_layout()
    save(fig, 'f3c_landscape')


# =====================================================================
# FIG 4  knows what, not why: (a) filmstrip, (b) sensitivity fan, (c) latent geometry, (alt) layer elevator
# =====================================================================
def fig4a():
    fig, ax = canvas(7.0, 1.9, W=14)
    t, y = pend_sim(c=0.4, T=4, dt=0.02, th0=1.0)
    ks = np.linspace(0, len(t) - 1, 10).astype(int)
    for row, (lab, yb, col) in enumerate([('true', 2.0, '#333333'), ('model', 0.4, BLUE)]):
        ax.text(0.2, yb + 0.6, lab, fontsize=8, fontweight='bold', color=col, va='center')
        for k, i in enumerate(ks):
            x = 1.5 + k * 1.15
            ctx = k < 3
            ax.add_patch(P.Rectangle((x, yb), 1.05, 1.25, fc='white' if not (row == 1 and ctx) else GREY_L,
                                     ec='black', lw=0.6))
            ang = y[i] + (0.03 * np.sin(k) if row == 1 else 0)
            if row == 1 and ctx:
                ang = y[i]
            pendulum(ax, x + 0.52, yb + 1.1, 0.75, ang, col=col, r=0.09, lw=1)
    ax.text(1.5 + 1.7, 3.45, 'context (given)', fontsize=6.5, ha='center', color=GREY)
    ax.text(1.5 + 7.5, 3.45, 'predicted by the world model, no intermediate frames', fontsize=6.5, ha='center',
            color=BLUE)
    ax.add_patch(P.Rectangle((13.1, 0.4), 0.3, 0.12, fc=BLUE))
    ax.text(13.25, 0.15, 'error', fontsize=5.5, ha='center')
    callout(ax, 1, 1.3, 3.45)
    callout(ax, 2, 5.0, 3.45)
    callout(ax, 3, 13.65, 0.5)
    save(fig, 'f4a_filmstrip')


def fig4b():
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    u = lambda tt: 1.5 * np.sin(1.7 * tt) * (tt < 1.5)  # noqa: E731
    t, lo = pend_sim(c=0.15, u=u, T=5, dt=0.02, th0=0.6)
    _, hi = pend_sim(c=1.6, u=u, T=5, dt=0.02, th0=0.6)
    _, avg = pend_sim(c=0.55, u=u, T=5, dt=0.02, th0=0.6)
    ax.plot(t, lo, color='black', lw=1.4, label='true, low damping')
    ax.plot(t, hi, color='black', lw=1.4, ls='-.', label='true, high damping')
    ax.plot(t, avg + 0.015, color=BLUE, lw=1.3, alpha=0.8, label='predicted (low-c clip)')
    ax.plot(t, avg - 0.015, color=BLUE, lw=1.3, ls='--', alpha=0.8, label='predicted (high-c clip)')
    ax.fill_between(t, lo, hi, color=AMBER, alpha=0.12, label='how much damping should matter')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('angle (rad)')
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    ax.set_title('prediction is insensitive to damping c', fontsize=8, pad=10)
    ax.text(4.2, 0.35, 'measured: corr. of prediction shift\nwith true shift = \u22120.01 (Pendulum)',
            fontsize=5.5, ha='center')
    for n, x, yv in [(1, 1.95, 0.5), (2, 2.4, 0.12), (3, 3.3, -0.3)]:
        ax.text(x, yv, str(n), fontsize=6.5, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    fig.tight_layout()
    save(fig, 'f4b_fan')


def fig4c():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for k in range(14):
        c = 0.1 + 0.9 * k / 13
        tt = np.linspace(0, 10, 300)
        r = 1.6 * np.exp(-0.18 * tt * (0.4 + c))
        x = r * np.cos(2.1 * tt) + 0.03 * rng.standard_normal()
        y = r * np.sin(2.1 * tt) + 0.55 * (c - 0.5)  # damping offsets along a thin direction
        ax.plot(x, y, color=plt.cm.YlOrBr(0.25 + 0.7 * c), lw=0.7)
    # predictor iso-output lines (parallel to damping axis)
    for xv in np.linspace(-1.6, 1.6, 9):
        ax.plot([xv, xv], [-1.9, 1.9], color=BLUE, lw=0.4, alpha=0.5)
    arrow(ax, 1.75, -0.4, 1.75, 0.45, col=AMBER, lw=1.6)
    ax.text(1.85, 0.0, 'damping\ndirection\n(low variance)', fontsize=5.5, color=AMBER, va='center')
    arrow(ax, -1.95, -1.75, -1.95, -1.05, col=GREEN, lw=1.8)
    ax.text(-1.85, -1.4, 'probe direction', fontsize=5.5, color=GREEN)
    ax.text(0, -2.15, 'faint blue lines: predictor output constant along them', fontsize=5.5, color=BLUE,
            ha='center')
    ax.set_xlabel('PC 1 (state)')
    ax.set_ylabel('PC 2 (state) + damping offset')
    ax.set_title('latent geometry (schematic)', fontsize=8)
    sm = plt.cm.ScalarMappable(cmap='YlOrBr')
    plt.colorbar(sm, ax=ax, label='damping c (low \u2192 high)', shrink=0.8, ticks=[])
    ax.set_xlim(-2.2, 2.6)
    ax.set_ylim(-2.3, 2.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for n, x, yv in [(1, -1.2, 1.5), (2, 1.75, 0.7), (3, 0.6, 1.7), (4, -1.95, -0.85)]:
        ax.text(x, yv, str(n), fontsize=6.5, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    fig.tight_layout()
    save(fig, 'f4c_latent')


def fig4d():
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    d = np.linspace(0, 1, 100)
    y = 60 * np.exp(-((d - 0.55) / 0.18) ** 2) + 8 * d
    ax.plot(d, y, color=AMBER, lw=1.8)
    ax.axvspan(0.45, 0.68, color=AMBER, alpha=0.15)
    ax.axvspan(0.88, 1.0, color=BLUE, alpha=0.15)
    ax.text(0.565, 66, 'where the physics is', fontsize=6, ha='center', color=AMBER)
    ax.text(0.94, 66, 'read by the\npredictor', fontsize=6, ha='center', color=BLUE)
    ax.annotate('', xy=(0.88, 30), xytext=(0.68, 30), arrowprops=dict(arrowstyle='<->', color=RED))
    ax.text(0.78, 33, 'the gap', fontsize=6, color=RED, ha='center')
    ax.set_xlabel('encoder depth (input \u2192 output)')
    ax.set_ylabel('% default error removed by probe')
    ax.set_ylim(0, 80)
    ax.set_title('layer-wise "elevator" plot (HYPOTHETICAL: not yet measured)', fontsize=7)
    for n, x, yv in [(1, 0.2, 20), (2, 0.565, 52), (3, 0.94, 50)]:
        ax.text(x, yv, str(n), fontsize=6.5, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    fig.tight_layout()
    save(fig, 'f4d_elevator')


# =====================================================================
# FIG 5  controls: 2x2 small multiples (+ alt bar chart, + identifiability)
# =====================================================================
def fig5():
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.2))
    u = lambda tt: 2.0 * np.sin(1.3 * tt) * (tt < 2.5)  # noqa: E731
    t, true = pend_sim(c=0.9, u=u, T=5, dt=0.02)
    _, dflt = pend_sim(c=0.25, u=u, T=5, dt=0.02)
    idx = np.arange(0, len(t), 12)
    real = removed(CTRL['LeWM'])[0]

    def base(ax, title, val, icon):
        ax.scatter(t[idx], true[idx], s=5, color='black', zorder=5)
        ax.plot(t, dflt, color=GREY, ls='--', lw=1)
        ax.set_title(f'{title}\n{val}', fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.97, 0.95, icon, transform=ax.transAxes, ha='right', va='top', fontsize=6, color=GREY,
                bbox=dict(fc='white', ec=GREY, boxstyle='round'))

    a = axs[0, 0]
    _, y = pend_sim(c=0.26, u=u, T=5, dt=0.02)
    base(a, '(1) untrained encoder', f'error removed: {removed(CTRL["untrained LeWM"])[0]:.0f}% (Pendulum)',
         'TV static')
    a.plot(t, y, color=ORANGE, lw=1.4)
    a = axs[0, 1]
    _, y = pend_sim(c=0.2, u=u, T=5, dt=0.02)
    base(a, '(2) scrambled time', f'error removed: {removed(CTRL["scrambled time"])[0]:.0f}% (Pendulum)',
         'shuffled film')
    a.plot(t, y, color=ORANGE, lw=1.4)
    a = axs[1, 0]
    a.set_title('(3) dummy parameter (gravity, true = 1)\nprobe median 0.98\u20131.00, started at 2', fontsize=7)
    rng = np.random.default_rng(0)
    a.hist(1 + 0.01 * rng.standard_normal(400), bins=30, color=GREY, alpha=0.8, label='dummy estimate')
    a.axvline(2.0, color=RED, ls=':', lw=1)
    a.text(1.97, a.get_ylim()[1] * 0.8, 'init', color=RED, fontsize=6, ha='right')
    a.axvline(1.0, color=AMBER, lw=1)
    a.set_xlim(0.8, 2.1)
    a.set_yticks([])
    a.set_xlabel('estimated dummy value')
    a.text(0.97, 0.95, 'unplugged dial', transform=a.transAxes, ha='right', va='top', fontsize=6, color=GREY,
           bbox=dict(fc='white', ec=GREY, boxstyle='round'))
    a = axs[1, 1]
    a.bar([0, 1], [0.95, 0.00], color=[GREEN, GREEN], width=0.5, label='probe')
    a.bar([0.5, 1.5], [0.99, 0.00], color=[GREY, GREY], width=0.3, label='best fit from true states (ratio)')
    a.set_xticks([0.25, 1.25])
    a.set_xticklabels(['mass/damping\nratio', 'overall\nscale'])
    for xx, vv in [(0, 0.95), (1, 0.00), (0.5, 0.99), (1.5, 0.00)]:
        a.text(xx, vv + 0.03, f'{vv:.2f}', ha='center', fontsize=6)
    a.legend(fontsize=5, frameon=False, loc='center right')
    a.set_ylim(0, 1.15)
    a.set_ylabel('R\u00b2 (Pendulum)')
    a.set_title('(4) passive motion: physics says only ratios\nare visible; probe recovers ratios, no scale',
                fontsize=7)
    a.text(0.97, 0.95, 'hands off', transform=a.transAxes, ha='right', va='top', fontsize=6, color=GREY,
           bbox=dict(fc='white', ec=GREY, boxstyle='round'))
    fig.text(0.5, 0.005, f'reference: the real LeWM probe removes {real:.0f}% on Pendulum (59\u201364% band across '
             'tasks). Curves in (1)\u2013(2) are toy illustrations; numbers above each panel are measured.',
             ha='center', fontsize=6, color='#444')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, 'f5_controls')


def fig5alt():
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    rows = ['LeWM (real)', 'untrained LeWM', 'scrambled time']
    vals = [removed(CTRL['LeWM']), removed(CTRL['untrained LeWM']), removed(CTRL['scrambled time'])]
    yb = np.arange(len(rows))[::-1]
    for k, (task, mk) in enumerate(zip(TASKS, ['o', '^', 's'])):
        ax.scatter([v[k] for v in vals], yb + (k - 1) * 0.08, marker=mk, s=28, label=task, zorder=5,
                   color=[GREEN, ICE, BLUE][k], ec='black', lw=0.4)
    ax.axvspan(59, 64, color=GREEN, alpha=0.12)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_yticks(yb)
    ax.set_yticklabels(rows)
    ax.set_xlabel('% of default-physics error removed')
    ax.legend(fontsize=6, frameon=False, loc='lower right')
    ax.set_title('controls as one chart (REAL numbers, mean of 3 seeds)', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'f5b_controls_bar')


def fig5ident():
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    mk = {'lewm': 'o', 'dinowm': 's', 'lewmft': '^', 'lewmpre': 'v'}
    col = {'pendulum': BLUE, 'cartpole': AMBER, 'reacher': GREEN}
    for m, t, p, c, lat, st in IDENT:
        ax.scatter(c, lat, marker=mk[m], color=col[t], s=26, ec='black', lw=0.4, zorder=5)
    for m, t, p, c, lat, st in IDENT:
        if m == 'lewm':
            ax.annotate(f'{t[:4]} {p}', (c, lat), fontsize=5, xytext=(4, 6 if lat < 0 and 'arm' in p else (-10 if lat < 0 else 2)), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05])
    ax.set_xticklabels(['0.002', '0.005', '0.01', '0.02', '0.05'])
    ax.minorticks_off()
    ax.set_xlabel('Cram\u00e9r-Rao bound on std(log \u03b8), 8 steps  (\u2190 easier to identify)')
    ax.set_ylabel('probe R\u00b2 of log \u03b8')
    ax.axhline(0, color='black', lw=0.6)
    ax.invert_xaxis()
    for k, v in mk.items():
        ax.scatter([], [], marker=v, color='white', ec='black', label=k)
    for k, v in col.items():
        ax.scatter([], [], marker='o', color=v, label=k)
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc='lower right')
    ax.set_title('probe reads parameters in identifiability order\nSpearman \u22120.75 (LeWM), \u22120.72 (all)',
                 fontsize=7.5)
    fig.tight_layout()
    save(fig, 'f5c_identifiability')


# =====================================================================
# FIG 6  who fills the bottom floor: dumbbell with tower glyphs (+ alt attention heatmap)
# =====================================================================
def fig6():
    rows = list(E12.keys())
    R = {k: removed(v) for k, v in E12.items()}
    fig = plt.figure(figsize=(6.6, 3.4))
    ax = fig.add_axes([0.3, 0.15, 0.66, 0.75])
    yb = np.arange(len(rows))
    for i, r in enumerate(rows):
        v = R[r]
        ax.plot([v.min(), v.max()], [i, i], color=GREY, lw=1, zorder=1)
        for k, mk in enumerate(['o', '^', 's']):
            ax.scatter(v[k], i, marker=mk, s=30, color=[BLUE, AMBER, GREEN][k], ec='black', lw=0.4, zorder=5)
    ax.set_yticks(yb)
    ax.set_yticklabels(rows, fontsize=7)
    ax.set_xlabel('% of default-physics error removed by the probe (REAL, 3 seeds)')
    ax.axvline(0, color='black', lw=0.6)
    for k, (t, mk) in enumerate(zip(TASKS, ['o', '^', 's'])):
        ax.scatter([], [], marker=mk, color=[BLUE, AMBER, GREEN][k], ec='black', label=t)
    ax.legend(fontsize=6, frameon=False, loc='lower right')
    iL, iG = rows.index('V-JEPA 2-L'), rows.index('V-JEPA 2-G')
    ax.annotate('', xy=(R['V-JEPA 2-G'].mean(), iG), xytext=(R['V-JEPA 2-L'].mean(), iL),
                arrowprops=dict(arrowstyle='-', color=RED, lw=1.2, ls='--'))
    ax.text(4, (iL + iG) / 2, 'L \u2192 G:\nscale does\nnot help', fontsize=6, color=RED, va='center')
    ax.text(62, len(rows) - 0.6, 'dynamics-trained', fontsize=6, color=GREEN, ha='center')
    # tower glyphs
    gx = fig.add_axes([0.02, 0.15, 0.08, 0.75])
    gx.set_xlim(0, 1)
    gx.set_ylim(-0.5, len(rows) - 0.5)
    gx.axis('off')
    for i, r in enumerate(rows):
        fill = max(0, R[r].mean()) / 60
        gx.add_patch(P.Rectangle((0.2, i - 0.35), 0.6, 0.2, fc='white', ec=AMBER, lw=0.8))
        gx.add_patch(P.Rectangle((0.2, i - 0.35), 0.6 * min(fill, 1), 0.2, fc=AMBER, alpha=0.6))
        for j in range(1, 3):
            gx.add_patch(P.Rectangle((0.25 + 0.04 * j, i - 0.35 + 0.22 * j), 0.5 - 0.08 * j, 0.18, fc=BLUE_L,
                                     ec=BLUE, lw=0.5))
    gx.text(0.5, len(rows) - 0.3, 'bottom\nfloor fill', fontsize=5.5, ha='center')
    save(fig, 'f6_dumbbell')


def fig6alt():
    rng = np.random.default_rng(2)
    fig, axs = plt.subplots(2, 3, figsize=(5.6, 2.8))
    t, y = pend_sim(c=0.4, T=2, dt=0.02, th0=1.0)
    for j, i in enumerate([10, 25, 40]):
        ang = y[i]
        bx, by = 0.5 + 0.35 * np.sin(ang), 0.85 - 0.35 * np.cos(ang)
        X, Y = np.meshgrid(np.linspace(0, 1, 16), np.linspace(0, 1, 16))
        obj = np.exp(-((X - bx) ** 2 + (Y - by) ** 2) / 0.006)
        motion = obj * abs(np.cos(ang)) + 0.6 * np.exp(-((X - bx) ** 2 + (Y - by) ** 2) / 0.02) * abs(np.sin(2 * ang))
        for r, (lab, hm) in enumerate([('raw pixels', obj), ('dynamics-trained', motion)]):
            a = axs[r, j]
            a.imshow(hm + 0.05 * rng.random(hm.shape), origin='lower', cmap='magma', extent=(0, 1, 0, 1))
            a.plot([0.5, bx], [0.85, by], color='white', lw=0.6)
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_ylabel(lab, fontsize=6.5)
            if r == 0:
                a.set_title(f'frame {i}', fontsize=6.5)
    fig.suptitle('which tokens the probe weights (SCHEMATIC; needs attention probe)', fontsize=7)
    fig.tight_layout()
    save(fig, 'f6b_attention')


# =====================================================================
# FIG 7  feedback loop: tower + rollout fan + bar inset (+ alt dumbwaiter)
# =====================================================================
def fig7():
    fig = plt.figure(figsize=(7.2, 2.9))
    ax = fig.add_axes([0.0, 0.0, 0.3, 1])
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4 * 2.9 / (7.2 * 0.3))
    ax.set_aspect('equal')
    ax.axis('off')
    top = tower(ax, 0.6, 0.6, w=2.2, fh=0.75, n=4, bottom_fill=1.0, dials=True)
    loupe(ax, 3.1, 0.95, r=0.2)
    arrow(ax, 3.2, 1.25, 2.55, 2.85, col=GREEN, lw=1.8, rad=0.3)
    ax.text(3.35, 2.2, 'plug\n\u03b8\u0302 in', fontsize=6, color=GREEN)
    ax.text(1.7, 0.3, 'physics floor', fontsize=6, color=AMBER, ha='center')
    ax.text(1.7, top + 0.15, 'predictor', fontsize=6, color=BLUE, ha='center')
    fig.text(0.02, 0.92, '1', fontsize=7, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    a2 = fig.add_axes([0.36, 0.17, 0.34, 0.68])
    u = lambda tt: 1.5 * np.sin(1.7 * tt) * (tt < 1.0)  # noqa: E731
    t, lo = pend_sim(c=0.15, u=u, T=3, dt=0.02, th0=0.6)
    _, hi = pend_sim(c=1.6, u=u, T=3, dt=0.02, th0=0.6)
    _, avg = pend_sim(c=0.55, u=u, T=3, dt=0.02, th0=0.6)
    a2.plot(t, lo, color='black', lw=1.3, label='truth (low c / high c)')
    a2.plot(t, hi, color='black', lw=1.3, ls='-.')
    a2.plot(t, avg, color=BLUE, lw=1.2, ls='--', label='no feedback: both the same')
    _, lo2 = pend_sim(c=0.22, u=u, T=3, dt=0.02, th0=0.6)
    _, hi2 = pend_sim(c=1.35, u=u, T=3, dt=0.02, th0=0.6)
    a2.plot(t, lo2, color=ORANGE, lw=1.2, label='with probe \u03b8\u0302: they split')
    a2.plot(t, hi2, color=ORANGE, lw=1.2, ls='-.')
    a2.set_xlabel('time (s)')
    a2.set_ylabel('angle')
    a2.set_title('rollout fan (TOY curves)', fontsize=7)
    a2.legend(fontsize=5.5, frameon=False, loc='lower right')
    fig.text(0.37, 0.92, '2', fontsize=7, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    a3 = fig.add_axes([0.77, 0.17, 0.22, 0.68])
    x = np.arange(3)
    for k, (lab, c) in enumerate([('control', GREY), ('probe', ORANGE), ('oracle', BLUE)]):
        a3.bar(x + (k - 1) * 0.26, TC[lab], 0.26, color=c, label=['no \u03b8', 'probe \u03b8\u0302', 'true \u03b8'][k])
    a3.axhline(1, color='black', ls=':', lw=0.8)
    a3.set_xticks(x)
    a3.set_xticklabels(['Pend.', 'Cart.', 'Reach.'], fontsize=6)
    a3.set_ylabel('5-step error vs original')
    a3.set_title('REAL (E13, 3 seeds)\n\u00f72\u20133 with probe \u03b8\u0302', fontsize=7)
    a3.legend(fontsize=5, frameon=False, loc='upper right')
    fig.text(0.78, 0.92, '3', fontsize=7, fontweight='bold', bbox=dict(boxstyle='circle,pad=0.15', fc='white'))
    save(fig, 'f7_feedback')


def fig7alt():
    fig, ax = canvas(3.6, 3.2, W=7.2)
    for i in range(4):
        y = 0.4 + i * 1.3
        box(ax, 0.6, y, 4.2, 1.15, '', fc=AMB_L if i == 0 else BLUE_L, ec=AMBER if i == 0 else BLUE, round_=False)
        ax.text(0.75, y + 0.95, ['basement: physics', 'floor 1', 'floor 2', 'top: predictor'][i], fontsize=6)
    for k in range(3):
        ax.add_patch(P.Rectangle((1.0 + k * 0.6, 0.55), 0.45, 0.35, fc='#c98b2c', ec='black', lw=0.6))
    ax.text(2.1, 0.45, 'parcels = m, c, \u03bc', fontsize=5.5, ha='center', va='top')
    ax.add_patch(P.Rectangle((5.0, 0.4), 0.9, 5.05, fc='white', ec=GREEN, lw=1.5, ls='--'))
    ax.add_patch(P.Rectangle((5.1, 3.0), 0.7, 0.5, fc='#c98b2c', ec='black'))
    arrow(ax, 5.45, 1.0, 5.45, 2.9, col=GREEN, lw=2)
    ax.text(6.05, 2.9, 'shaft\ninstalled\nby the\nprobe', fontsize=6, color=GREEN)
    save(fig, 'f7b_dumbwaiter')


# =====================================================================
# FIG 8  transfer without labels: paired dots + optical-flow thumbnail
# =====================================================================
def fig8():
    fig = plt.figure(figsize=(6.6, 2.4))
    ax = fig.add_axes([0.25, 0.2, 0.43, 0.7])
    rows = [('PhysVid friction\n(Pearson, V-JEPA 2-L)', 0.82, 0.83), ('PhysVid elasticity\n(Pearson)', 0.69, 0.73),
            ('Real friction video\n(pair AUC)', 0.93, 0.87)]
    for i, (lab, ours, lab_) in enumerate(rows[::-1]):
        ax.plot([ours, lab_], [i, i], color=GREY, lw=1)
        ax.scatter(lab_, i, s=55, color=BLUE, zorder=5, label='label-trained readout' if i == 0 else None)
        ax.scatter(ours, i, s=55, facecolor='white', ec=GREEN, lw=2, zorder=6,
                   label='label-free probe (ours)' if i == 0 else None)
        ax.text(ours, i + 0.25, f'{ours:.2f}', fontsize=6, color=GREEN, ha='center')
        ax.text(lab_, i - 0.38, f'{lab_:.2f}', fontsize=6, color=BLUE, ha='center')
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=6.5)
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel('score (higher is better)  \u2014 REAL')
    ax.legend(fontsize=5.5, frameon=False, loc='lower left')
    ax.text(0.935, 0.0, 'ours to\nthe right', fontsize=5.5, color=GREEN, va='center', ha='left')
    # thumbnail
    th = fig.add_axes([0.72, 0.2, 0.26, 0.7])
    th.set_xlim(0, 10)
    th.set_ylim(0, 7)
    th.set_aspect('equal')
    th.set_xticks([])
    th.set_yticks([])
    th.add_patch(P.Rectangle((0, 0), 10, 7, fc='#e8e2d6'))
    th.add_patch(P.Polygon([[0, 1.5], [10, 3.5], [10, 0], [0, 0]], fc='#b8a888'))
    th.add_patch(P.Rectangle((2.5, 1.9), 1.8, 1.0, angle=11, fc='#6b4f3a'))
    rng = np.random.default_rng(4)
    for _ in range(10):
        x0, y0 = 2.7 + 1.4 * rng.random(), 2.1 + 0.7 * rng.random()
        th.annotate('', xy=(x0 + 1.4, y0 + 0.28), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='#00c853', lw=0.7))
    th.add_patch(P.Rectangle((2.2, 1.6), 2.7, 1.8, fill=False, ec='yellow', lw=1, ls='--'))
    th.set_title('real clip + optical-flow tracks\n(SCHEMATIC thumbnail)', fontsize=6.5)
    th.text(5, 5.8, 'speed in object-sizes / frame', fontsize=5.5, ha='center')
    save(fig, 'f8_transfer')


# =====================================================================
# BLOG EXPLORABLES  (static mock-ups of the interactive pages)
# =====================================================================
def slider(ax, x, y, w, frac, label, col=AMBER, dead=False):
    ax.plot([x, x + w], [y, y], color=GREY if dead else col, lw=3, solid_capstyle='round', alpha=0.6)
    ax.add_patch(P.Circle((x + frac * w, y), 0.13, fc='white', ec=GREY if dead else col, lw=1.5, zorder=5))
    ax.text(x - 0.1, y, label, ha='right', va='center', fontsize=6, color=GREY if dead else 'black')


def browser(ax, W, H, title):
    box(ax, 0.1, 0.1, W - 0.2, H - 0.2, '', fc='white', ec='#999', lw=1, round_=False, z=0)
    ax.add_patch(P.Rectangle((0.1, H - 0.55), W - 0.2, 0.45, fc='#eee', ec='#999'))
    for k, c in enumerate(['#ff5f57', '#febc2e', '#28c840']):
        ax.add_patch(P.Circle((0.35 + k * 0.25, H - 0.33), 0.07, fc=c))
    ax.text(W / 2, H - 0.33, title, ha='center', va='center', fontsize=6.5, color='#444')


def blog1():
    fig, ax = canvas(6.4, 3.2, W=12.8)
    H = 6.4
    browser(ax, 12.8, H, 'Explorable 1: "Turn the dial"')
    a = fig.add_axes([0.05, 0.12, 0.45, 0.62])
    u = lambda tt: 2.0 * np.sin(1.3 * tt) * (tt < 2.5)  # noqa: E731
    t, true = pend_sim(c=0.9, u=u, T=5, dt=0.02)
    _, d = pend_sim(c=0.25, u=u, T=5, dt=0.02)
    _, cur = pend_sim(c=0.6, u=u, T=5, dt=0.02)
    a.scatter(t[::10], true[::10], s=5, color='black', label='measured')
    a.plot(t, d, color=GREY, ls='--', label='default')
    a.plot(t, cur, color=ORANGE, label='your sliders (live RK4)')
    a.legend(fontsize=5.5, frameon=False)
    a.set_xticks([])
    a.set_yticks([])
    for k, (lab, f, dead) in enumerate([('damping', 0.45, False), ('length', 0.5, False), ('mass', 0.55, False),
                                        ('dummy', 0.3, True)]):
        slider(ax, 8.2, 4.6 - k * 0.7, 3.5, f, lab, dead=dead)
    ax.text(10.0, 1.65, 'dummy moves nothing', fontsize=5.5, color=GREY, ha='center')
    box(ax, 7.4, 0.6, 2.2, 0.6, 'Let the probe guess', fc=GREEN, ec=GREEN, tc='white', fs=6.5)
    ax.text(10.1, 0.9, 'error: 0.31', fontsize=6.5)
    ax.add_patch(P.Rectangle((11.2, 0.75), 1.2, 0.3, fc=RED, alpha=0.3))
    ax.add_patch(P.Rectangle((11.2, 0.75), 0.5, 0.3, fc=RED))
    save(fig, 'b1_turn_dial')


def blog2():
    fig, ax = canvas(6.4, 3.0, W=12.8)
    browser(ax, 12.8, 6.0, 'Explorable 2: "Up the ladder" (clip \u2192 landscape \u2192 all clips)')
    a1 = fig.add_axes([0.04, 0.12, 0.28, 0.62])
    t, y = pend_sim(c=0.6, T=4, dt=0.02, th0=1.0)
    a1.plot(t, y, color=ORANGE)
    a1.scatter(t[::12], y[::12], s=4, color='black')
    a1.set_title('one clip', fontsize=6.5)
    a1.set_xticks([])
    a1.set_yticks([])
    a2 = fig.add_axes([0.37, 0.12, 0.28, 0.62])
    X, Y = np.meshgrid(np.linspace(-1, 1, 50), np.linspace(-1, 1, 50))
    a2.contourf(X, Y, (X - 0.1) ** 2 + 1.6 * (Y + 0.2) ** 2, levels=14, cmap='Greys_r')
    a2.scatter([0.1], [-0.2], marker='*', s=60, color=AMBER, ec='black')
    a2.scatter([0.35], [0.2], s=30, facecolor='white', ec=ORANGE, lw=1.5)
    a2.text(0.4, 0.3, 'drag me', fontsize=5.5, color=ORANGE)
    a2.set_title('error landscape (damping \u00d7 friction)', fontsize=6.5)
    a2.set_xticks([])
    a2.set_yticks([])
    a3 = fig.add_axes([0.7, 0.12, 0.27, 0.62])
    rng = np.random.default_rng(0)
    tv = rng.uniform(-0.7, 0.7, 80)
    a3.scatter(tv, tv + 0.12 * rng.standard_normal(80), s=5, color=GREEN)
    a3.plot([-0.8, 0.8], [-0.8, 0.8], color=GREY, lw=0.6)
    a3.scatter([0.3], [0.33], s=40, facecolor='none', ec='black')
    a3.text(0.35, 0.45, 'hover \u2192 load clip', fontsize=5.5)
    a3.set_xlabel('true log c', fontsize=6)
    a3.set_ylabel('probe log c', fontsize=6)
    a3.set_title('all clips', fontsize=6.5)
    a3.set_xticks([])
    a3.set_yticks([])
    save(fig, 'b2_ladder')


def blog3():
    fig, ax = canvas(6.4, 2.6, W=12.8)
    browser(ax, 12.8, 5.2, 'Explorable 3: "Probe capacity slider" (Hewitt & Liang made tactile)')
    slider(ax, 2.0, 3.9, 9.5, 0.25, 'capacity', col=GREEN)
    for k, lab in enumerate(['linear', 'MLP-64', 'MLP-256', 'MLP-1k', 'MLP-4k', 'transformer']):
        ax.text(2.0 + 9.5 * k / 5, 3.5, lab, fontsize=5, ha='center', color=GREY)
    a = fig.add_axes([0.12, 0.1, 0.8, 0.48])
    cap = np.arange(6)
    real = np.array([0.55, 0.68, 0.72, 0.74, 0.75, 0.75])
    ctrl = np.array([0.0, 0.03, 0.1, 0.3, 0.5, 0.62])
    a.plot(cap, real, '-o', color=GREEN, ms=3, label='real-parameter fit')
    a.plot(cap, ctrl, '-o', color=GREY, ms=3, label='control fit (dummy / scrambled time)')
    a.fill_between(cap, ctrl, real, color=GREEN, alpha=0.1)
    a.text(1.0, 0.4, 'selectivity', fontsize=6, color=GREEN)
    a.set_xticks([])
    a.set_ylabel('R\u00b2 (ILLUSTRATIVE)', fontsize=6)
    a.legend(fontsize=5.5, frameon=False, loc='lower right')
    save(fig, 'b3_capacity')


def blog4():
    fig, ax = canvas(6.4, 3.0, W=12.8)
    browser(ax, 12.8, 6.0, 'Explorable 4: "Hierarchy filler"')
    box(ax, 0.6, 4.6, 3.6, 0.5, 'encoder: V-JEPA 2-G  \u25be', fc='white', ec='#999', fs=6.5)
    for k, (lab, fill) in enumerate([('raw pixels', 0.30), ('V-JEPA 2-G', 0.36), ('LeWM', 0.69)]):
        x = 0.8 + k * 3.0
        tower(ax, x, 0.8, w=2.0, fh=0.75, n=4, bottom_fill=fill, dials=fill > 0.5)
        ax.text(x + 1.0, 0.65, f'{lab}\nfill {fill * 100 / 1.15:.0f}%', fontsize=5.5,
                ha='center', va='top')
    box(ax, 9.3, 4.6, 3.1, 0.5, '\u25a1 connect probe \u2192 predictor', fc='white', ec=GREEN, fs=6)
    a = fig.add_axes([0.76, 0.12, 0.2, 0.5])
    u = lambda tt: 1.5 * np.sin(1.7 * tt) * (tt < 1.0)  # noqa: E731
    t, lo = pend_sim(c=0.15, u=u, T=3, dt=0.02, th0=0.6)
    _, hi = pend_sim(c=1.6, u=u, T=3, dt=0.02, th0=0.6)
    _, avg = pend_sim(c=0.55, u=u, T=3, dt=0.02, th0=0.6)
    a.plot(t, lo, 'k', lw=0.8)
    a.plot(t, hi, 'k-.', lw=0.8)
    a.plot(t, avg, color=BLUE, ls='--', lw=0.9)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title('fan collapses onto\ntruth when toggled', fontsize=5.5)
    save(fig, 'b4_tower')


def blog5():
    fig, ax = canvas(6.4, 2.6, W=12.8)
    browser(ax, 12.8, 5.2, 'Explorable 5: "Same next frame, different physics"')
    for k, (lab, mu) in enumerate([('ice', 0.15), ('rubber', 0.9)]):
        x0 = 0.5 + k * 6.2
        ax.text(x0 + 0.2, 4.2, lab, fontsize=7, fontweight='bold')
        for r, (rl, m, col) in enumerate([('true', mu, '#555'), ('world model', 0.52, BLUE)]):
            yb = 2.8 - r * 1.4
            ax.plot([x0, x0 + 5.6], [yb, yb], 'k', lw=0.8)
            tt = np.linspace(0, 1, 5)
            xs = x0 + 0.2 + 4.5 * (tt - 0.5 * m * tt ** 2)
            for j, xx in enumerate(xs):
                ax.add_patch(P.Rectangle((xx, yb), 0.4, 0.35, fc=col, alpha=0.2 + 0.2 * j))
            ax.text(x0 + 5.5, yb + 0.5, rl, fontsize=5.5, color=col, ha='right')
    box(ax, 4.6, 0.35, 3.6, 0.5, '\u25b6 play     \u25a1 scramble time', fc='white', ec='#999', fs=6.5)
    save(fig, 'b5_ice_rubber')


def blog6():
    fig, ax = canvas(6.4, 3.0, W=12.8)
    browser(ax, 12.8, 6.0, 'Explorable 6: "Latent explorer" (Ha & Schmidhuber style)')
    a = fig.add_axes([0.05, 0.08, 0.5, 0.66])
    rng = np.random.default_rng(5)
    c = rng.random(400)
    xy = rng.standard_normal((400, 2)) * [1.5, 0.5] + np.c_[np.zeros(400), 1.2 * (c - 0.5)]
    a.scatter(xy[:, 0], xy[:, 1], c=c, cmap='YlOrBr', s=6)
    a.add_patch(P.Rectangle((0.2, 0.1), 1.0, 0.6, fill=False, ec=GREEN, ls='--', lw=1.2))
    a.text(0.25, 0.75, 'brush', fontsize=6, color=GREEN)
    a.set_xticks([])
    a.set_yticks([])
    a.set_title('2-D projection of latents, colour = damping', fontsize=6.5)
    for k in range(3):
        x = 7.6 + k * 1.6
        ax.add_patch(P.Rectangle((x, 2.6), 1.4, 1.4, fc='white', ec='black', lw=0.6))
        pendulum(ax, x + 0.7, 3.8, 0.9, 0.5 * np.sin(k + 1), r=0.1, lw=1)
    ax.text(10.0, 2.3, 'clips inside the brushed region play here', fontsize=6, ha='center')
    save(fig, 'b6_latent_explorer')


if __name__ == '__main__':
    for f in [fig1a, fig1b, fig2, fig3a, fig3b, fig3c, fig4a, fig4b, fig4c, fig4d, fig5, fig5alt, fig5ident,
              fig6, fig6alt, fig7, fig7alt, fig8, blog1, blog2, blog3, blog4, blog5, blog6]:
        f()
        print('ok', f.__name__)
