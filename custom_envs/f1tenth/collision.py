# Ported from F1TENTH Gym JAX (https://github.com/f1tenth/f1tenth_gym_jax), file
# f1tenth_gym_jax/envs/collision_models.py, at commit
# 1b4eb3f5161756bb925987753b965b549097742f.
#
# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng
# Copyright (c) 2023 Hongrui Zheng, Renukanandan Tumu, Luigi Berducci, Ahmad Amine
# MIT licensed: see LICENSE in this directory.
"""Car bodies as rectangles, and whether two of them overlap."""

import jax
import jax.numpy as jnp


def get_vertices(pose: jax.Array, length: float, width: float) -> jax.Array:
    """The corners (4, 2) of a car at pose [x, y, yaw]: rear left, rear right, front
    right, front left."""
    x, y, yaw = pose[0], pose[1], pose[2]
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    ahead = jnp.array([-length / 2, -length / 2, length / 2, length / 2])
    left = jnp.array([width / 2, -width / 2, -width / 2, width / 2])
    return jnp.stack((x + cos * ahead - sin * left, y + sin * ahead + cos * left), -1)


def collision(vertices: jax.Array) -> jax.Array:
    """Whether two rectangles overlap, by the separating axis theorem. vertices is
    (4, 4): the first rectangle's corners in columns 0:2, the second's in 2:4."""
    vertices1, vertices2 = vertices[:, :2], vertices[:, 2:]
    edges = jnp.concatenate(
        (
            jnp.roll(vertices1, -1, axis=0) - vertices1,
            jnp.roll(vertices2, -1, axis=0) - vertices2,
        )
    )
    normals = jnp.column_stack((-edges[:, 1], edges[:, 0]))

    # each rectangle's corners projected onto every edge's normal
    def project(corners):
        return corners[:, None, 0] * normals[:, 0] + corners[:, None, 1] * normals[:, 1]

    proj1, proj2 = project(vertices1), project(vertices2)
    overlap = (proj1.max(0) >= proj2.min(0)) & (proj2.max(0) >= proj1.min(0))
    return overlap.all()
