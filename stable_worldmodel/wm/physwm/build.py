"""Config-driven assembly of a :class:`PhysWM` and its data.

Every component is chosen by name from config, so encoder, predictor,
probe, solver and dataset are swappable without touching the training
loop. Wiring that depends on another module's shape (encoder width ->
predictor width, solver theta_dim -> probe output) is resolved here
rather than through fragile config interpolation.
"""

from stable_worldmodel.wm.lewm.module import Embedder

from .data import (
    EpisodeWindowDataset,
    env_episodes,
    fetch_episodes,
    pendulum_episodes,
    cartpole_mass_episodes,
    reacher_episodes,
    pokeworld_episodes,
    pusht_randomized_episodes,
)
from .module import (
    DinoV2Encoder,
    DinoWMPredictor,
    StateDecoder,
    StateEncoder,
    ThetaProbe,
    TinyCNNEncoder,
)
from .physwm import PhysWM
from .solvers import build_solver

#: benchmark name -> (solver name, state_dim, action_dim)
BENCHMARKS = {
    # poked disc; ground-truth theta available -> identifiability certificate
    'pokeworld': {
        'solver': 'pokeworld',
        # [x, y, vx, vy, touch] -- touch is the contact-force peak that
        # makes mass/stiffness/drag individually identifiable
        'state_dim': 5,
        # fed to the encoder as an extra token: the pixels are identical
        # across theta, so without it the probe cannot resolve k, m and c
        'tactile_index': 4,
        'action_dim': 2,
        'has_theta_true': True,
    },
    # torque pendulum; state = [cos, sin, omega]; theta = (mass, damping).
    # The torque is a known force -> mass identifiable from motion alone.
    'pendulum': {
        'solver': 'pendulum',
        'state_dim': 3,
        'action_dim': 1,
        'has_theta_true': True,
    },
    # force-driven cart-pole (dm_control geometry); theta = (cart mass,
    # pole mass, cart damping); state = [x, cos, sin, x_dot, angle_dot]
    'cartpole_m': {
        'solver': 'cartpole_m',
        'state_dim': 5,
        'action_dim': 1,
        'has_theta_true': True,
    },
    # two-link torque arm (dm_control reacher geometry); theta = (arm mass,
    # hand mass, joint damping); state = [cos1, sin1, cos2, sin2, w1, w2]
    'reacher': {
        'solver': 'reacher',
        'state_dim': 6,
        'action_dim': 2,
        'has_theta_true': True,
    },
    # dm_control cartpole; state = [x, angle, x_dot, angle_dot]
    'cartpole': {
        'solver': 'cartpole',
        'state_dim': 4,
        'action_dim': 1,
        'env_id': 'swm/CartpoleDMControl-v0',
        'has_theta_true': False,
    },
    # Fetch Push: planar contact-push with per-episode mass/friction,
    # the 2-parameter case (no clean stiffness analog in the Fetch XML --
    # contact softness there is a solver param, not a material property)
    'fetch_push': {
        'solver': 'fetch_push',
        'state_dim': 6,
        'action_dim': 4,
        'env_id': 'swm/FetchPush-v3',
        'has_theta_true': True,
    },
    # PushT with per-episode physics: k_p/k_v are recorded as ground
    # truth because PushTSolver reproduces the agent's PD law exactly
    'pusht_rand': {
        'solver': 'pusht',
        'state_dim': 7,
        'action_dim': 2,
        'env_id': 'swm/PushT-v1',
        'has_theta_true': True,
    },
    # PushT; state = [agent_xy, block_xy, block_angle, block_vel_xy]
    'pusht': {
        'solver': 'pusht',
        'state_dim': 7,
        'action_dim': 2,
        'env_id': 'swm/PushT-v1',
        'has_theta_true': False,
    },
}


def build_encoder(cfg, state_dim):
    """``cfg.name`` in ``{tiny_cnn, dinov2, state}``."""
    name = cfg['name']
    if name == 'tiny_cnn':
        return TinyCNNEncoder(
            image_size=cfg.get('image_size', 64),
            in_channels=cfg.get('in_channels', 3),
            embed_dim=cfg.get('embed_dim', 128),
            patch_size=cfg.get('patch_size', 8),
            width=cfg.get('width', 64),
        )
    if name == 'dinov2':
        return DinoV2Encoder(
            model_name=cfg.get('model_name', 'facebook/dinov2-small'),
            frozen=cfg.get('frozen', True),
            image_size=cfg.get('image_size', 224),
        )
    if name == 'state':
        return StateEncoder(
            state_dim=state_dim, embed_dim=cfg.get('embed_dim', 128)
        )
    raise KeyError(f'unknown encoder {name!r}')


def build_physwm(cfg, state_dim: int, action_dim: int) -> PhysWM:
    """Assemble the full model from a (dict-like) config."""
    enc_cfg = cfg['encoder']
    encoder = build_encoder(enc_cfg, state_dim)
    embed_dim = encoder.embed_dim
    num_tokens = encoder.num_tokens
    # an extra token per frame carries the tactile reading (see PhysWM);
    # the benchmark declares which state channel it is
    benchmark_tactile_index = BENCHMARKS[cfg['benchmark']].get('tactile_index')
    tactile_index = benchmark_tactile_index
    tactile_enabled = cfg.get('tactile', {}).get('enabled', True)
    if tactile_enabled and tactile_index is not None:
        num_tokens += 1
    else:
        tactile_index = None
    loss_state_indices = cfg.get('loss_state_indices')
    if (
        loss_state_indices is None
        and benchmark_tactile_index is not None
        and not tactile_enabled
    ):
        loss_state_indices = tuple(
            i for i in range(state_dim) if i != benchmark_tactile_index
        )
    obs_key = 'state' if enc_cfg['name'] == 'state' else 'pixels'

    solver = build_solver(
        cfg['solver']['name'],
        dt=cfg['solver']['dt'],
        substeps=cfg['solver']['substeps'],
    )

    act_cfg = cfg['action_encoder']
    action_encoder = Embedder(
        input_dim=action_dim,
        smoothed_dim=act_cfg.get('smoothed_dim', action_dim),
        emb_dim=act_cfg.get('emb_dim', 32),
        mlp_scale=act_cfg.get('mlp_scale', 4),
    )

    pred_cfg = cfg['predictor']
    predictor = DinoWMPredictor(
        embed_dim=embed_dim,
        action_dim=act_cfg.get('emb_dim', 32),
        num_tokens=num_tokens,
        max_frames=pred_cfg.get('max_frames', 16),
        hidden_dim=pred_cfg.get('hidden_dim', 256),
        depth=pred_cfg.get('depth', 4),
        heads=pred_cfg.get('heads', 8),
        dim_head=pred_cfg.get('dim_head', 32),
        mlp_dim=pred_cfg.get('mlp_dim', 512),
        dropout=pred_cfg.get('dropout', 0.0),
    )

    dec_cfg = cfg['decoder']
    state_decoder = StateDecoder(
        embed_dim=embed_dim,
        num_tokens=num_tokens,
        state_dim=state_dim,
        hidden_dim=dec_cfg.get('hidden_dim', 256),
        depth=dec_cfg.get('depth', 2),
        pool=dec_cfg.get('pool', 'mean'),
    )

    probe_cfg = cfg['probe']
    probe = ThetaProbe(
        embed_dim=embed_dim,
        num_tokens=num_tokens,
        theta_dim=solver.theta_dim,
        hidden_dim=probe_cfg.get('hidden_dim', 0),
        mode=probe_cfg.get('mode', 'episode'),
        pool=probe_cfg.get('pool', 'mean'),
        dropout=probe_cfg.get('dropout', 0.0),
        detach_input=probe_cfg.get('detach_input', False),
        init_scale=probe_cfg.get('init_scale', 0.01),
        tactile_tokens=1 if tactile_index is not None else 0,
        quantize=probe_cfg.get('quantize', False),
        num_codes=probe_cfg.get('num_codes', 64),
        commitment_beta=probe_cfg.get('commitment_beta', 0.25),
        time_pool=probe_cfg.get('time_pool', 'mean'),
    )
    probe.init_from_solver(solver)

    return PhysWM(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        state_decoder=state_decoder,
        probe=probe,
        solver=solver,
        state_dim=state_dim,
        action_dim=action_dim,
        obs_key=obs_key,
        probe_frames=cfg.get('probe_frames', 'context'),
        # Missing only in historical checkpoints, whose actual route was
        # pre-action `encoded`. New experiment configs always set this field.
        probe_source=cfg.get('probe_source', 'encoded'),
        probe_context=cfg.get('probe_context'),
        physics_loss_scope=cfg.get('physics_loss_scope', 'all'),
        solver_state_source=cfg.get('solver_state_source', 'gt'),
        tactile_index=tactile_index,
        tactile_embed_dim=embed_dim,
        loss_state_indices=loss_state_indices,
        objective=cfg.get('objective', 'state'),
        sigreg_kwargs=cfg.get('jepa', {}).get('sigreg_kwargs'),
        sigreg_mode=cfg.get('jepa', {}).get('sigreg_mode', 'pooled'),
    )


def build_episodes(cfg, seed: int):
    """Build train/val episode lists for the configured benchmark."""
    name = cfg['benchmark']
    spec = BENCHMARKS[name]
    d = cfg['data']
    render = cfg['encoder']['name'] != 'state'

    if name == 'pokeworld':
        train, _ = pokeworld_episodes(
            num_episodes=d['num_episodes'],
            length=d['episode_length'],
            seed=seed,
            render=render,
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)),
            **d.get('sim', {}),
        )
        val, _ = pokeworld_episodes(
            num_episodes=max(1, d['num_episodes'] // 4),
            length=d['episode_length'],
            seed=seed + 10_000,
            render=render,
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)),
            **d.get('sim', {}),
        )
        return train, val

    if name in ('pendulum', 'cartpole_m', 'reacher'):
        gen = {'pendulum': pendulum_episodes,
               'cartpole_m': cartpole_mass_episodes,
               'reacher': reacher_episodes}[name]
        kw = dict(length=d['episode_length'], render=render,
                  image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)),
                  **d.get('sim', {}))
        train, _ = gen(d['num_episodes'], seed=seed, **kw)
        val, _ = gen(max(1, d['num_episodes'] // 4), seed=seed + 10_000, **kw)
        return train, val

    if name == 'pusht_rand':
        train = pusht_randomized_episodes(
            num_episodes=d['num_episodes'], length=d['episode_length'],
            seed=seed, frameskip=d.get('frameskip', 1),
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)), render=render,
        )[0]
        val = pusht_randomized_episodes(
            num_episodes=max(1, d['num_episodes'] // 4),
            length=d['episode_length'], seed=seed + 10_000,
            frameskip=d.get('frameskip', 1),
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)), render=render,
        )[0]
        return train, val

    if name == 'fetch_push':
        train = fetch_episodes(
            num_episodes=d['num_episodes'], length=d['episode_length'],
            seed=seed, frameskip=d.get('frameskip', 1),
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)), render=render,
        )[0]
        val = fetch_episodes(
            num_episodes=max(1, d['num_episodes'] // 4),
            length=d['episode_length'], seed=seed + 10_000,
            frameskip=d.get('frameskip', 1),
            image_size=cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)), render=render,
        )[0]
        return train, val

    kwargs = {
        'env_id': spec['env_id'],
        'length': d['episode_length'],
        'frameskip': d.get('frameskip', 1),
        'image_size': cfg['encoder'].get('render_size', cfg['encoder'].get('image_size', 64)),
        'render': render,
    }
    train = env_episodes(num_episodes=d['num_episodes'], seed=seed, **kwargs)
    val = env_episodes(
        num_episodes=max(1, d['num_episodes'] // 4),
        seed=seed + 10_000,
        **kwargs,
    )
    return train, val


def build_datasets(cfg, seed: int):
    """Episodes -> windowed torch datasets."""
    train_eps, val_eps = build_episodes(cfg, seed)
    window = cfg['data']['window']
    stride = cfg['data'].get('stride', 1)
    dataset_kwargs = {
        'window': window,
        'stride': stride,
        'context': cfg.get('probe_context'),
        'require_context_touch': (
            cfg['data'].get('require_context_touch', False)
            and cfg.get('tactile', {}).get('enabled', True)
        ),
    }
    return (
        EpisodeWindowDataset(train_eps, **dataset_kwargs),
        EpisodeWindowDataset(val_eps, **dataset_kwargs),
    )


__all__ = [
    'BENCHMARKS',
    'build_datasets',
    'build_encoder',
    'build_episodes',
    'build_physwm',
]
