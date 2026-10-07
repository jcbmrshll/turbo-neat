"""N F1TENTH cars racing on one track, for self-play.

The cars move as F1TENTH Gym JAX's single-track model has them (see dynamics.py),
and each sees a lidar sweep, its own speed, steering and heading, and the cars
around it. A car that touches a wall or another car, or leaves the track, is out of
the race, and stays on the track as a wreck for the others to avoid. Each car's
reward is the distance it covers along the track."""

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .collision import collision, get_vertices
from .dynamics import VehicleParams, integrate_rk4, vehicle_dynamics_st_switching
from .track import Track

# a car senses walls (by lidar) and other cars as far as it travels in this many
# seconds at top speed, and at least this many metres
SENSING_TIME, MIN_SENSING_RANGE = 1.0, 10.0
# the lidar sweeps 270 degrees ahead, sphere tracing each ray for a fixed number of
# steps per metre of range, which is enough to reach a wall in all but the most
# glancing directions
LIDAR_FOV, LIDAR_STEPS_PER_METRE = 1.5 * np.pi, 2.4
# walls are checked at poses this many metres apart along each step at top speed,
# so a fast car can't jump one (Spielberg's walls are about 0.1-0.2m thick)
WALL_CHECK_SPACING = 0.1
# races are recorded for the monitor at this many frames a second, whatever the
# control rate
RECORD_HZ = 20
# the starting grid: metres between places, and either side of the centerline
GRID_SPACING, GRID_OFFSET = 1.5, 0.4
# a car this far off the centerline has left the track (Spielberg is 2.2m wide)
MAX_LATERAL_ERROR = 1.5


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RaceState:
    # each car's [x, y, steering angle, speed, yaw, yaw rate, slip angle]
    cars: jax.Array
    # each car's [s, ey, epsi] along the centerline (see Track)
    frenet: jax.Array
    # the centerline segment each car is nearest
    segment: jax.Array
    # whether each car is out of the race
    crashed: jax.Array
    obs: jax.Array
    # each car's reward so far: metres along the track
    rewards: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RaceFrame:
    """What the monitor draws of a race at a moment: each car's x, y, steering
    angle, speed and heading, whether it has crashed, and its reward so far."""

    cars: jax.Array
    crashed: jax.Array
    rewards: jax.Array


class F1TenthRace:
    """num_players cars racing on one track, the actions of each being a steering
    angle and a target speed in [-1, 1]."""

    def __init__(
        self,
        num_cars: int,
        map_name: str = "Spielberg",
        num_beams: int = 16,
        timestep_ratio: int = 1,
        max_speed: float = 20.0,
        grid_spacing: float = GRID_SPACING,
    ):
        self.num_players = num_cars
        self.max_speed = max_speed
        self.params = params = VehicleParams(timestep_ratio=timestep_ratio)
        self.track = track = Track(map_name)
        self.obs_size = num_beams + 6 + 4 * (num_cars - 1)
        self.act_size = 2
        # seconds per control step, and control steps per recorded frame
        self.dt = params.timestep * params.timestep_ratio
        self.record_every = max(1, round(1 / (RECORD_HZ * self.dt)))
        distance_transform = jnp.asarray(track.distance_transform, jnp.float32)
        self.sensing_range = sensing = max(MIN_SENSING_RANGE, SENSING_TIME * max_speed)
        lidar_steps = int(np.ceil(LIDAR_STEPS_PER_METRE * sensing))
        step_length = max_speed * self.dt
        wall_checks = max(4, int(np.ceil(step_length / WALL_CHECK_SPACING)))

        def wall_distance(xy):
            col = ((xy[..., 0] - track.orig_x) / track.resolution).astype(jnp.int32)
            row = ((xy[..., 1] - track.orig_y) / track.resolution).astype(jnp.int32)
            on_map = (
                (row >= 0) & (row < track.height) & (col >= 0) & (col < track.width)
            )
            return jnp.where(on_map, distance_transform[row, col], 0.0)

        beam_angles = jnp.linspace(-LIDAR_FOV / 2, LIDAR_FOV / 2, num_beams)

        def lidar(poses):
            angles = poses[:, 2:3] + beam_angles
            directions = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)

            def march(_, ranges):
                hits = poses[:, None, :2] + ranges[..., None] * directions
                return ranges + wall_distance(hits)

            ranges = jax.lax.fori_loop(0, lidar_steps, march, jnp.zeros(angles.shape))
            return jnp.minimum(ranges, sensing) / sensing

        def vertices(poses):
            return jax.vmap(
                lambda p: get_vertices(p, length=params.length, width=params.width)
            )(poses)

        def move(cars, controls):
            return jax.vmap(
                lambda x, u: integrate_rk4(vehicle_dynamics_st_switching, x, u, params)
            )(cars, controls)

        def hit_walls(last_cars, cars, crashed):
            """A car that hits a wall during this step goes back to the last place
            along it that was clear and stops there. The cars, and which touched a
            wall."""
            last, pose = last_cars[:, [0, 1, 4]], cars[:, [0, 1, 4]]
            fractions = jnp.linspace(0, 1, wall_checks + 1)

            def along(f):
                turn = jnp.angle(jnp.exp(1j * (pose[:, 2] - last[:, 2])))
                return jnp.column_stack(
                    (
                        last[:, :2] + f * (pose[:, :2] - last[:, :2]),
                        last[:, 2] + f * turn,
                    )
                )

            # a corner within a pixel of a wall touches it: some walls are only a pixel
            # or two thick, which a car's corners could otherwise step across
            sweep = jax.vmap(lambda f: vertices(along(f)))(fractions[1:])
            touching = (wall_distance(sweep) <= track.resolution).any(axis=-1)
            hit_wall = touching.any(axis=0)
            clear = fractions[jnp.argmax(touching, axis=0)]
            back = jax.vmap(lambda f, i: along(f)[i])(clear, jnp.arange(num_cars))
            # stopped dead: no speed, yaw rate or slip
            stopped = cars.at[:, [0, 1, 4]].set(back).at[:, [3, 5, 6]].set(0.0)
            crashing = hit_wall & ~crashed
            return jnp.where(crashing[:, None], stopped, cars), hit_wall

        def hit_cars(cars):
            """Which cars touch another, by the separating axis theorem."""
            corners = vertices(cars[:, [0, 1, 4]])
            i, j = np.triu_indices(num_cars, 1)
            pairs = jax.vmap(collision)(jnp.concatenate((corners[i], corners[j]), -1))
            return jnp.zeros(num_cars, bool).at[i].max(pairs).at[j].max(pairs)

        def progress(last_s, s):
            """Metres each car advanced along the track this step."""
            gain = jnp.mod(s, track.length) - jnp.mod(last_s, track.length)
            # across the start line, one way or the other
            half = track.length / 2
            return jnp.where(
                gain > half,
                gain - track.length,
                jnp.where(gain < -half, gain + track.length, gain),
            )

        def observe(cars, frenet):
            x, y, steer, speed, yaw, yaw_rate, slip = cars.T
            own = jnp.column_stack(
                (
                    speed / max_speed,
                    steer / params.s_max,
                    yaw_rate / 5.0,
                    slip,
                    frenet[:, 1] / MAX_LATERAL_ERROR,
                    frenet[:, 2],
                )
            )
            scan = lidar(cars[:, [0, 1, 4]])
            # the other cars in each car's frame, nearest first: whether it is within
            # lidar range, where it is, and how much faster it is going
            dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
            cos, sin = jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None]
            ahead, left = dx * cos + dy * sin, -dx * sin + dy * cos
            dist = jnp.where(jnp.eye(num_cars, dtype=bool), jnp.inf, jnp.hypot(dx, dy))
            order = jnp.argsort(dist, axis=1)[:, : num_cars - 1]

            def near(a):
                return jnp.take_along_axis(a, order, axis=1)

            visible = near(dist) < sensing
            others = jnp.stack(
                (
                    visible,
                    visible * near(ahead) / sensing,
                    visible * near(left) / sensing,
                    visible * near(speed[None, :] - speed[:, None]) / max_speed,
                ),
                axis=-1,
            ).reshape(num_cars, -1)
            return jnp.concatenate((scan, own, others), axis=1)

        def reset_fn(key: jax.Array) -> RaceState:
            # the first place on the grid is drawn as F1TENTH Gym JAX's reset drew
            # it, so races start where they did on it
            _, key = jax.random.split(key)
            key, _ = jax.random.split(key)
            start = jax.random.uniform(key) * track.length
            # a staggered grid back from there
            places = jnp.arange(num_cars)
            frenet = jnp.column_stack(
                (
                    start - grid_spacing * places,
                    jnp.where(places % 2 == 0, 1.0, -1.0) * GRID_OFFSET,
                    jnp.zeros(num_cars),
                )
            )
            poses = jax.vmap(track.frenet_to_cartesian)(frenet)
            cars = jnp.zeros((num_cars, 7)).at[:, [0, 1, 4]].set(poses)
            return RaceState(
                cars=cars,
                frenet=frenet,
                segment=track.segment(jnp.mod(frenet[:, 0], track.length)),
                crashed=jnp.zeros(num_cars, bool),
                obs=observe(cars, frenet),
                rewards=jnp.zeros(num_cars),
            )

        def step_fn(state: RaceState, actions: jax.Array):
            actions = jnp.clip(actions, -1.0, 1.0)
            controls = jnp.column_stack(
                (actions[:, 0] * params.s_max, (actions[:, 1] + 1) / 2 * max_speed)
            )
            # a car out of the race stays where it stopped
            cars = jnp.where(
                state.crashed[:, None], state.cars, move(state.cars, controls)
            )
            # the car that crashes this step keeps the progress it made up to the
            # crash
            cars, hit_wall = hit_walls(state.cars, cars, state.crashed)
            frenet, segment = jax.vmap(track.cartesian_to_frenet)(
                cars[:, [0, 1, 4]], state.segment
            )
            off_track = jnp.abs(frenet[:, 1]) > MAX_LATERAL_ERROR
            crashed = state.crashed | hit_wall | off_track | hit_cars(cars)
            rewards = progress(state.frenet[:, 0], frenet[:, 0])
            state = RaceState(
                cars=cars,
                frenet=frenet,
                segment=segment,
                crashed=crashed,
                obs=observe(cars, frenet),
                rewards=state.rewards + rewards,
            )
            return state, rewards, crashed.all()

        # one race, unbatched
        self.reset_one, self.step_one = reset_fn, step_fn
        self._reset_fn = jax.jit(jax.vmap(reset_fn))
        self._step_fn = jax.jit(jax.vmap(step_fn))

    def reset(self, key: jax.Array) -> RaceState:
        return self._reset_fn(key)

    @staticmethod
    def record_frame(state: RaceState) -> RaceFrame:
        """What a recording keeps of a race's state, for the monitor."""
        return RaceFrame(
            cars=state.cars[..., :5], crashed=state.crashed, rewards=state.rewards
        )

    def step_mp(
        self, state: RaceState, actions: jax.Array
    ) -> Tuple[RaceState, jax.Array, jax.Array]:
        return self._step_fn(state, actions)
