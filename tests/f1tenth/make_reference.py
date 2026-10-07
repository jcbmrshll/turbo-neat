"""Record what F1TENTH Gym JAX computes, for test_f1tenth.py to check our port
against: car trajectories under its single-track model, Frenet conversions of
random poses on Spielberg, and car body overlaps.

A one-off: it needs F1TENTH Gym JAX, which turbo-neat no longer depends on, so run it
in an environment that has it, e.g. a scratch uv project with

    dependencies = ["f1tenth-gym-jax", "jax[cuda13]>=0.10.2"]
    [tool.uv]
    override-dependencies = ["jax>=0.10.2", "flax>=0.10.6", "chex>=0.1.89"]
    [tool.uv.sources]
    f1tenth-gym-jax = { git = "https://github.com/f1tenth/f1tenth_gym_jax", rev = "1b4eb3f5161756bb925987753b965b549097742f" }
    jax-pf = { git = "https://github.com/hzheng40/jax_pf", rev = "1b1417d7d2afbf24a9c6594195c2e872a6b4460a" }

and then

    python tests/f1tenth/make_reference.py tests/f1tenth/reference.npz
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from f1tenth_gym_jax.envs.collision_models import collision, get_vertices
from f1tenth_gym_jax.envs.dynamic_models import vehicle_dynamics_st_switching
from f1tenth_gym_jax.envs.integrator import integrate_euler, integrate_rk4
from f1tenth_gym_jax.envs.track import Track
from f1tenth_gym_jax.envs.utils import Param

# trajectories are kept every KEEP_EVERY steps, to keep the file small
NUM_CARS, NUM_STEPS, KEEP_EVERY = 32, 300, 10
NUM_POSES, NUM_PAIRS = 1024, 1024


def controls(rng):
    """Per car and step, a target steering angle and speed: smooth mixes of sines
    across the whole range, some cars holding a speed below the switch to the
    kinematic model, some braking from speed."""
    t = np.arange(NUM_STEPS) * 0.01
    freq = rng.uniform(0.2, 3.0, (NUM_CARS, 2, 1))
    phase = rng.uniform(0, 2 * np.pi, (NUM_CARS, 2, 1))
    waves = np.sin(2 * np.pi * freq * t + phase)
    steer = 0.5 * waves[:, 0] * rng.uniform(0.2, 1.0, (NUM_CARS, 1))
    speed = rng.uniform(0, 20, (NUM_CARS, 1)) * (0.6 + 0.4 * waves[:, 1])
    speed[:4] = rng.uniform(0.0, 1.4, (4, 1))  # slow: the kinematic model
    speed[4:8, NUM_STEPS // 2 :] = 0.0  # stopping
    return np.stack((steer, speed), -1).astype(np.float32)


def initial_states(rng):
    x = np.zeros((NUM_CARS, 7))
    x[:, 0:2] = rng.uniform(-50, 50, (NUM_CARS, 2))
    x[:, 2] = rng.uniform(-0.4, 0.4, NUM_CARS)
    x[:, 3] = rng.uniform(0, 15, NUM_CARS)
    x[:4, 3] = rng.uniform(0, 1, 4)
    x[:, 4] = rng.uniform(-np.pi, np.pi, NUM_CARS)
    x[:, 5] = rng.uniform(-1, 1, NUM_CARS)
    x[:, 6] = rng.uniform(-0.1, 0.1, NUM_CARS)
    return x.astype(np.float32)


def trajectories(integrator, x0, us):
    params = Param(
        longitudinal_action_type="velocity", steering_action_type="steeringangle"
    )
    step = jax.jit(
        jax.vmap(lambda xu: integrator(vehicle_dynamics_st_switching, xu, params)[:7])
    )
    x, out = jnp.asarray(x0), []
    for t in range(us.shape[1]):
        x = step(jnp.concatenate((x, us[:, t]), axis=1))
        if (t + 1) % KEEP_EVERY == 0:
            out.append(np.asarray(x))
    return np.stack(out, axis=1)


def main(path):
    rng = np.random.default_rng(0)
    x0, us = initial_states(rng), controls(rng)
    data = dict(
        x0=x0,
        controls=us,
        rk4=trajectories(integrate_rk4, x0, us),
        euler=trajectories(integrate_euler, x0, us),
    )

    track = Track.from_track_name("Spielberg")
    s = rng.uniform(0, track.length, NUM_POSES).astype(np.float32)
    ey = rng.uniform(-1.1, 1.1, NUM_POSES).astype(np.float32)
    epsi = rng.uniform(-np.pi, np.pi, NUM_POSES).astype(np.float32)
    frenet = np.column_stack((s, ey, epsi))
    poses = np.asarray(track.vmap_frenet_to_cartesian_jax(jnp.asarray(frenet)))
    data.update(
        frenet=frenet,
        poses=poses,
        poses_frenet=np.asarray(track.vmap_cartesian_to_frenet_jax(jnp.asarray(poses))),
    )

    # car pairs near each other, often touching
    a = np.column_stack(
        (rng.uniform(-5, 5, (NUM_PAIRS, 2)), rng.uniform(-np.pi, np.pi, NUM_PAIRS))
    )
    b = a + np.column_stack(
        (rng.uniform(-0.7, 0.7, (NUM_PAIRS, 2)), rng.uniform(-np.pi, np.pi, NUM_PAIRS))
    )
    pairs = np.stack((a, b), 1).astype(np.float32)
    corners = jax.vmap(jax.vmap(lambda p: get_vertices(p, 0.58, 0.31)))(pairs)
    data.update(
        pairs=pairs,
        corners=np.asarray(corners),
        overlap=np.asarray(
            jax.vmap(collision)(jnp.concatenate((corners[:, 0], corners[:, 1]), -1))
        ),
    )
    np.savez_compressed(path, allow_pickle=False, **data)
    print(f"wrote {path}: {', '.join(f'{k} {v.shape}' for k, v in data.items())}")


if __name__ == "__main__":
    main(sys.argv[1])
