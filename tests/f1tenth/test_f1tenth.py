"""Our F1TENTH port against what F1TENTH Gym JAX computes (recorded in reference.npz
by make_reference.py), and the windowed centerline search against the full one.

    uv run pytest tests/f1tenth
"""

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from custom_envs.f1tenth import F1TenthRace, Track
from custom_envs.f1tenth.collision import collision, get_vertices
from custom_envs.f1tenth.dynamics import (
    VehicleParams,
    integrate_euler,
    integrate_rk4,
    vehicle_dynamics_st_switching,
)

REFERENCE = np.load(pathlib.Path(__file__).with_name("reference.npz"))


def angle_diff(a, b):
    return np.abs(np.angle(np.exp(1j * (a - b))))


@pytest.fixture(scope="module")
def track():
    return Track("Spielberg")


@pytest.mark.parametrize("name", ["rk4", "euler"])
def test_dynamics_match_library(name):
    """300 steps of steering and speed targets, from the kinematic model's speeds to
    near top speed and braking to a stop: within 0.1mm and 1e-4 of the library."""
    integrator = dict(rk4=integrate_rk4, euler=integrate_euler)[name]
    params = VehicleParams()
    step = jax.jit(
        jax.vmap(lambda x, u: integrator(vehicle_dynamics_st_switching, x, u, params))
    )
    controls, expected = REFERENCE["controls"], REFERENCE[name]
    keep_every = controls.shape[1] // expected.shape[1]
    x, kept = jnp.asarray(REFERENCE["x0"]), []
    for t in range(controls.shape[1]):
        x = step(x, controls[:, t])
        if (t + 1) % keep_every == 0:
            kept.append(np.asarray(x))
    actual = np.stack(kept, axis=1)
    np.testing.assert_allclose(
        actual[..., [0, 1, 2, 3, 5, 6]],
        expected[..., [0, 1, 2, 3, 5, 6]],
        rtol=0,
        atol=1e-4,
    )
    assert angle_diff(actual[..., 4], expected[..., 4]).max() < 1e-4


def test_frenet_to_cartesian_matches_library(track):
    poses = jax.vmap(track.frenet_to_cartesian)(jnp.asarray(REFERENCE["frenet"]))
    poses, expected = np.asarray(poses), REFERENCE["poses"]
    np.testing.assert_allclose(poses[:, :2], expected[:, :2], rtol=0, atol=1e-4)
    assert angle_diff(poses[:, 2], expected[:, 2]).max() < 1e-4


@pytest.mark.parametrize("windowed", [False, True])
def test_cartesian_to_frenet_matches_library(track, windowed):
    """Random poses on the track, within its width of the centerline. Windowed, the
    search starts from the segment of the s each pose was placed at."""
    poses = jnp.asarray(REFERENCE["poses"])
    if windowed:
        near = track.segment(jnp.asarray(REFERENCE["frenet"][:, 0]) % track.length)
        frenet, _ = jax.vmap(track.cartesian_to_frenet)(poses, near)
    else:
        frenet, _ = jax.vmap(track.cartesian_to_frenet)(poses)
    frenet, expected = np.asarray(frenet), REFERENCE["poses_frenet"]
    # s wraps at the start line
    ds = angle_diff(
        *(2 * np.pi * np.stack((frenet[:, 0], expected[:, 0])) / track.length)
    )
    assert ds.max() * track.length / (2 * np.pi) < 1e-4
    np.testing.assert_allclose(frenet[:, 1], expected[:, 1], rtol=0, atol=1e-4)
    assert angle_diff(frenet[:, 2], expected[:, 2]).max() < 1e-4


def test_windowed_search_follows_a_lap(track):
    """Poses weaving along two laps from wall to wall, 0.2m apart (a step at top
    speed), each searched from the last one's segment: the same as searching the
    whole lap.

    (Further out, the two can differ: on the inside of Spielberg's hairpin, 1.35m or
    more from the centerline, the nearest point of the whole lap is 3.5m further
    on, while the windowed search keeps to the stretch the car is on.)"""
    s = jnp.arange(0, 2 * track.length, 0.2)
    ey = 1.1 * jnp.sin(s / 3.0)
    epsi = 0.5 * jnp.sin(s / 2.0)
    poses = jax.vmap(track.frenet_to_cartesian)(jnp.column_stack((s, ey, epsi)))
    full, _ = jax.vmap(track.cartesian_to_frenet)(poses)

    def follow(near, pose):
        frenet, near = track.cartesian_to_frenet(pose, near)
        return near, frenet

    _, windowed = jax.lax.scan(follow, track.segment(jnp.float32(0.0)), poses)
    np.testing.assert_array_equal(np.asarray(windowed), np.asarray(full))


def test_collisions_match_library():
    corners = jax.vmap(jax.vmap(lambda p: get_vertices(p, 0.58, 0.31)))(
        jnp.asarray(REFERENCE["pairs"])
    )
    np.testing.assert_allclose(corners, REFERENCE["corners"], rtol=0, atol=1e-5)
    overlap = jax.vmap(collision)(
        jnp.concatenate((REFERENCE["corners"][:, 0], REFERENCE["corners"][:, 1]), -1)
    )
    np.testing.assert_array_equal(np.asarray(overlap), REFERENCE["overlap"])


def test_race_runs():
    """A few races of cars flooring it straight ahead: they cover ground until they
    crash, and then stay where they are, as wrecks."""
    race = F1TenthRace(4)
    state = race.reset(jax.random.split(jax.random.PRNGKey(0), 8))
    assert state.obs.shape == (8, 4, race.obs_size)
    actions = jnp.broadcast_to(jnp.array([0.0, 1.0]), (8, 4, 2))
    for _ in range(300):
        state, _, _ = race.step_mp(state, actions)
        assert np.isfinite(np.asarray(state.obs)).all()
    assert (np.asarray(state.rewards).max(axis=1) > 1.0).all()
    crashed = np.asarray(state.crashed)
    assert crashed.any()
    after, _, _ = race.step_mp(state, actions)
    np.testing.assert_array_equal(
        np.asarray(after.cars)[crashed], np.asarray(state.cars)[crashed]
    )
