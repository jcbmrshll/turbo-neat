# Ported from F1TENTH Gym JAX (https://github.com/f1tenth/f1tenth_gym_jax), files
# f1tenth_gym_jax/envs/dynamic_models.py, envs/integrator.py and the Param defaults
# in envs/utils.py, at commit 1b4eb3f5161756bb925987753b965b549097742f.
#
# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng
# Copyright (c) 2023 Hongrui Zheng, Renukanandan Tumu, Luigi Berducci, Ahmad Amine
# MIT licensed: see LICENSE in this directory.
#
# The single-track model follows the CommonRoad vehicle models
# (https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models/), section 7, switching to
# the kinematic model at low speed.
"""The F1TENTH car's single-track dynamics, as F1TENTH Gym JAX simulates it with its
"st" model and its velocity and steering-angle control modes.

A car's state is [x, y, steering angle, speed, yaw, yaw rate, slip angle], and its
controls are [steering angle, speed]: targets the car steers and accelerates towards
as fast as its limits allow, reaching them in one timestep if it can."""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

# gravity, m/s^2
G = 9.81
# below this speed the kinematic model takes over from the dynamic one
KINEMATIC_SPEED = 1.5


@dataclass(frozen=True)
class VehicleParams:
    """The F1TENTH car (F1TENTH Gym JAX's Param defaults)."""

    mu: float = 1.0489  # surface friction coefficient
    C_Sf: float = 4.718  # cornering stiffness coefficient, front
    C_Sr: float = 5.4562  # cornering stiffness coefficient, rear
    lf: float = 0.15875  # centre of gravity to front axle, m
    lr: float = 0.17145  # centre of gravity to rear axle, m
    h: float = 0.074  # height of the centre of gravity, m
    m: float = 3.74  # mass, kg
    I: float = 0.04712  # noqa: E741 (moment of inertia about the z axis, kg m^2)
    s_min: float = -0.4189  # steering angle limits, rad
    s_max: float = 0.4189
    sv_min: float = -3.2  # steering velocity limits, rad/s
    sv_max: float = 3.2
    v_switch: float = 7.319  # speed above which acceleration falls off (wheelspin)
    a_max: float = 9.51  # maximum acceleration, m/s^2
    v_min: float = -5.0  # speed limits, m/s
    v_max: float = 20.0
    width: float = 0.31  # m
    length: float = 0.58  # m
    timestep: float = 0.01  # seconds per integration step
    timestep_ratio: int = 1  # integration steps per control step


def upper_accel_limit(vel, a_max, v_switch):
    """The most the car can accelerate at speed vel."""
    return jnp.where(vel > v_switch, a_max * (v_switch / vel), a_max)


def accl_constraints(vel, a_long_d, v_switch, a_max, v_min, v_max):
    """The desired acceleration a_long_d, within the car's limits at speed vel."""
    uac = upper_accel_limit(vel, a_max, v_switch)
    return jnp.select(
        [
            jnp.logical_or(
                jnp.logical_and(vel <= v_min, a_long_d <= 0),
                jnp.logical_and(vel >= v_max, a_long_d >= 0),
            ),
            (a_long_d <= -a_max),
            (a_long_d >= uac),
        ],
        [0.0, -a_max, uac],
        a_long_d,
    )


def steering_constraint(
    steering_angle, steering_velocity, s_min, s_max, sv_min, sv_max
):
    """The desired steering velocity, within the steering's limits."""
    return jnp.select(
        [
            jnp.logical_or(
                jnp.logical_and(steering_angle <= s_min, steering_velocity <= 0),
                jnp.logical_and(steering_angle >= s_max, steering_velocity >= 0),
            ),
            (steering_velocity <= sv_min),
            (steering_velocity >= sv_max),
        ],
        [0.0, sv_min, sv_max],
        steering_velocity,
    )


def vehicle_dynamics_st_switching(
    x: jax.Array, u: jax.Array, p: VehicleParams
) -> jax.Array:
    """The time derivative of state x (7,) under controls u (2,): a target steering
    angle and a target speed."""
    DELTA = x[2]
    V = jnp.clip(x[3], min=0.001)
    PSI = x[4]
    PSI_DOT = x[5]
    BETA = x[6]

    # the steering and speed the controls ask for, as rates over one timestep
    STEER_VEL = (u[0] - DELTA) / p.timestep
    ACCL = (u[1] - V) / p.timestep

    STEER_VEL = steering_constraint(
        DELTA, STEER_VEL, p.s_min, p.s_max, p.sv_min, p.sv_max
    )
    ACCL = accl_constraints(V, ACCL, p.v_switch, p.a_max, p.v_min, p.v_max)

    # kinematic model, for low speeds
    lwb = p.lf + p.lr
    BETA_HAT = jnp.arctan(jnp.tan(DELTA) * p.lr / lwb)
    BETA_DOT = (
        (1 / (1 + (jnp.tan(DELTA) * (p.lr / lwb)) ** 2))
        * (p.lr / (lwb * jnp.cos(DELTA) ** 2))
        * STEER_VEL
    )
    f_ks = jnp.array(
        [
            V * jnp.cos(PSI + BETA_HAT),  # X_DOT
            V * jnp.sin(PSI + BETA_HAT),  # Y_DOT
            STEER_VEL,  # DELTA_DOT
            ACCL,  # V_DOT
            V * jnp.cos(BETA_HAT) * jnp.tan(DELTA) / lwb,  # PSI_DOT
            (1 / lwb)
            * (
                ACCL * jnp.cos(BETA) * jnp.tan(DELTA)
                - V * jnp.sin(BETA) * jnp.tan(DELTA) * BETA_DOT
                + ((V * jnp.cos(BETA) * STEER_VEL) / (jnp.cos(DELTA) ** 2))
            ),  # PSI_DOT_DOT
            BETA_DOT,  # BETA_DOT
        ]
    )

    # dynamic single-track model
    front_load = G * p.lr - ACCL * p.h
    rear_load = G * p.lf + ACCL * p.h
    f = jnp.array(
        [
            V * jnp.cos(PSI + BETA),  # X_DOT
            V * jnp.sin(PSI + BETA),  # Y_DOT
            STEER_VEL,  # DELTA_DOT
            ACCL,  # V_DOT
            PSI_DOT,  # PSI_DOT
            ((p.mu * p.m) / (p.I * (p.lf + p.lr)))
            * (
                p.lf * p.C_Sf * front_load * DELTA
                + (p.lr * p.C_Sr * rear_load - p.lf * p.C_Sf * front_load) * BETA
                - (p.lf * p.lf * p.C_Sf * front_load + p.lr * p.lr * p.C_Sr * rear_load)
                * (PSI_DOT / V)
            ),  # PSI_DOT_DOT
            (p.mu / (V * (p.lr + p.lf)))
            * (
                p.C_Sf * front_load * DELTA
                - (p.C_Sr * rear_load + p.C_Sf * front_load) * BETA
                + (p.C_Sr * rear_load * p.lr - p.C_Sf * front_load * p.lf)
                * (PSI_DOT / V)
            )
            - PSI_DOT,  # BETA_DOT
        ]
    )

    return jnp.where(jnp.abs(V) < KINEMATIC_SPEED, f_ks, f)


Dynamics = Callable[[jax.Array, jax.Array, VehicleParams], jax.Array]


def _wrap_yaw(x: jax.Array) -> jax.Array:
    return x.at[4].set(jnp.arctan2(jnp.sin(x[4]), jnp.cos(x[4])))


def integrate_rk4(
    f: Dynamics, x: jax.Array, u: jax.Array, p: VehicleParams
) -> jax.Array:
    """State x one control step on, holding controls u, by fourth-order Runge-Kutta."""
    for _ in range(p.timestep_ratio):
        k1 = f(x, u, p)
        k2 = f(x + p.timestep * (k1 / 2), u, p)
        k3 = f(x + p.timestep * (k2 / 2), u, p)
        k4 = f(x + p.timestep * k3, u, p)
        x = _wrap_yaw(x + p.timestep * (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4))
    return x


def integrate_euler(
    f: Dynamics, x: jax.Array, u: jax.Array, p: VehicleParams
) -> jax.Array:
    """State x one control step on, holding controls u, by Euler's method."""
    for _ in range(p.timestep_ratio):
        x = _wrap_yaw(x + p.timestep * f(x, u, p))
    return x
