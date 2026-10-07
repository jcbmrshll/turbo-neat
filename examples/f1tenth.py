"""Race F1TENTH cars by self-play.

Genomes are shuffled into races of --cars cars on one of F1TENTH's tracks, and each
scores the distance it covers before the clock runs out. A car that touches a wall
or another car is out of the race, and stays on the track as a wreck for the others
to avoid. Each car sees a lidar sweep, its own speed, steering and heading, and the
cars around it.

The best genome of each generation races the reigning champion, the two taking
alternate places on the grid. To see how good the best are, every --field-every
generations the --cars fittest race each other (--field-races races, starting from
every place on the grid in turn), and the monitor logs the field's mean and best
distance, in metres, with one of their races. With --test bots, each new champion races pure
pursuit bots that follow the track's centerline instead, scoring the distance it
covers.

    uv run examples/f1tenth.py --generations 100
    uv run examples/f1tenth.py --cars 6 --monitor

Start the monitor first with `uv run turbo-neat-monitor`. The race itself is in
custom_envs/f1tenth, a port of F1TENTH Gym JAX's physics and tracks.
"""

import argparse
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

import neat.activations as act
from custom_envs.f1tenth import F1TenthRace, RaceState
from custom_envs.f1tenth.env import GRID_SPACING
from monitor import DEFAULT_URL, Episode, Monitor
from neat.config import GenomeConfig, MutationConfig, NEATConfig, SelectionConfig
from neat.fitness import (
    make_mp_field_fn,
    make_mp_fitness_fn,
    make_mp_h2h_fitness_fn,
    make_test_fn,
)
from neat.neat import NEAT
from neat.species import make_remove_last_if_stagnant_and_full_stagnation_fn


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BotRaceState:
    race: RaceState
    seat: jax.Array
    obs: jax.Array


class RaceAgainstBots:
    """One car of an F1TenthRace driven by the policy and the rest by bots that
    pure-pursue the centerline, braking for corners. The policy's car starts from a
    random place on the grid."""

    def __init__(
        self,
        race: F1TenthRace,
        top_speed: float = 5.0,
        lateral_accel: float = 3.0,
        preview: float = 6.0,
    ):
        self.race = race
        params = race.params
        xs, ys = race.track.centerline.T
        # the speed each waypoint allows, from the sharpest turn up to preview metres on
        dx, dy = np.gradient(xs), np.gradient(ys)
        curvature = (
            np.abs(dx * np.gradient(dy) - dy * np.gradient(dx)) / np.hypot(dx, dy) ** 3
        )
        spacing = np.hypot(dx, dy).mean()
        window = np.arange(int(preview / spacing))
        ahead_curvature = curvature[
            (np.arange(len(xs))[:, None] + window) % len(xs)
        ].max(1)
        speeds = np.clip(np.sqrt(lateral_accel / ahead_curvature), 2.0, top_speed)
        waypoints = jnp.asarray(np.column_stack((xs, ys, speeds)))
        wheelbase = params.lf + params.lr

        def pure_pursuit(car):
            x, y, _, speed, yaw = car[:5]
            lookahead = jnp.maximum(1.0, 0.4 * speed)
            dx, dy = waypoints[:, 0] - x, waypoints[:, 1] - y
            ahead = dx * jnp.cos(yaw) + dy * jnp.sin(yaw)
            left = -dx * jnp.sin(yaw) + dy * jnp.cos(yaw)
            # the waypoint in front of the car nearest to the lookahead distance
            gap = jnp.where(ahead > 0, jnp.abs(jnp.hypot(dx, dy) - lookahead), jnp.inf)
            i = jnp.argmin(gap)
            steer = jnp.arctan(wheelbase * 2.0 * left[i] / lookahead**2)
            return steer, waypoints[i, 2]

        def drive(cars):
            """Actions for every car of a race, each keeping its distance from any
            car just ahead of it."""
            steer, speed = jax.vmap(pure_pursuit)(cars)
            x, y, yaw, car_speed = cars[:, 0], cars[:, 1], cars[:, 4], cars[:, 3]
            dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
            ahead = dx * jnp.cos(yaw)[:, None] + dy * jnp.sin(yaw)[:, None]
            left = -dx * jnp.sin(yaw)[:, None] + dy * jnp.cos(yaw)[:, None]
            in_lane = (ahead > 0) & (jnp.abs(left) < params.width * 2)
            # match the speed of the car ahead from 2m back, and stop at 1m
            follow = car_speed[None, :] * jnp.clip(ahead - 1.0, 0.0, 1.0)
            speed = jnp.minimum(speed, jnp.where(in_lane, follow, jnp.inf).min(axis=1))
            return jnp.column_stack(
                (steer / params.s_max, 2 * speed / race.max_speed - 1)
            )

        def reset_fn(key: jax.Array) -> BotRaceState:
            key_race, key_seat = jax.random.split(key)
            race_state = race.reset_one(key_race)
            seat = jax.random.randint(key_seat, (), 0, race.num_players)
            return BotRaceState(race=race_state, seat=seat, obs=race_state.obs[seat])

        def step_fn(state: BotRaceState, action: jax.Array):
            bots = drive(state.race.cars)
            actions = bots.at[state.seat].set(action)
            race_state, rewards, _ = race.step_one(state.race, actions)
            crashed = race_state.crashed[state.seat]
            state = BotRaceState(
                race=race_state, seat=state.seat, obs=race_state.obs[state.seat]
            )
            return state, rewards[state.seat], crashed

        self._reset_fn = jax.jit(jax.vmap(reset_fn))
        self._step_fn = jax.jit(jax.vmap(step_fn))
        self.drive = drive

    def reset(self, key: jax.Array) -> BotRaceState:
        return self._reset_fn(key)

    def step(
        self, state: BotRaceState, action: jax.Array
    ) -> Tuple[BotRaceState, jax.Array, jax.Array]:
        return self._step_fn(state, action)


def bot_distance(race: F1TenthRace, bots: RaceAgainstBots, num_steps: int) -> float:
    """Mean distance a car covers in num_steps when every car is a bot."""

    @jax.jit
    def run(key):
        state = race.reset(jax.random.split(key, 64))

        def step(_, carry):
            state, total = carry
            actions = jax.vmap(bots.drive)(state.cars)
            state, rewards, _ = race.step_mp(state, actions)
            return state, total + rewards

        _, total = jax.lax.fori_loop(
            0, num_steps, step, (state, jnp.zeros((64, race.num_players)))
        )
        return total.mean()

    return float(run(jax.random.PRNGKey(0)))


def make_config(
    input_size: int, output_size: int, num_cars: int, population_size: int = 1000
) -> NEATConfig:
    mutation_config = MutationConfig(
        add_connection_prob=0.05,
        add_node_prob=0.03,
        disable_connection_prob=0.01,
        disable_node_prob=0.006,
        mutate_weight_std=0.5,
        mutate_weight_prob=0.8,
        mutate_activation_prob=0.0,
        mutate_bias_prob=0.0,
        mutate_bias_std=0.0,
    )

    input_labels = [f"lidar_{i}" for i in range(input_size - 6 - 4 * (num_cars - 1))]
    input_labels += [
        "speed",
        "steer",
        "yaw_rate",
        "slip",
        "lateral_error",
        "heading_error",
    ]
    for i in range(num_cars - 1):
        input_labels += [f"car_{i}_{x}" for x in ("visible", "ahead", "left", "speed")]

    genome_config = GenomeConfig(
        input_size=input_size,
        output_size=output_size,
        initial_capacity=100,
        init_weight_mean=0.0,
        init_weight_std=1.0,
        activation_fns=[act.iden, act.sigmoid, act.tanh, act.relu],
        # identity on every input
        input_activation_ids=[0 for _ in range(input_size)],
        # tanh on every output
        output_activation_ids=[2 for _ in range(output_size)],
        input_labels=input_labels,
        output_labels=["steer", "speed"],
        capacity_growth_strategy="linear",
        init_mode="partial",
    )

    selection_config = SelectionConfig(
        population_size=population_size,
        cutoff_pct=0.1,
        speciation_threshold=2.0,
        compatibility_coefficients=(1.0, 0.5),
        elitism=0.1,
        stagnation_fn=make_remove_last_if_stagnant_and_full_stagnation_fn(
            max_stagnated_steps=20, full_target=5
        ),
        maximum_species=5,
        selection_tournament_size=5,
        fitness_ema_period=5,
        offspring_temperature=0.65,
        min_species_size=25,
        species_warmup_threshold=5,
    )

    return NEATConfig(
        mutation_config=mutation_config,
        genome_config=genome_config,
        selection_config=selection_config,
    )


def track_edges(race: F1TenthRace) -> np.ndarray:
    """The track's two walls, (2, points, 2): its centerline offset to either side
    by the widths the map records alongside it."""
    # the closed centerline ends where it starts
    center = race.track.centerline[:-1]
    right, left = race.track.widths.T
    tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.stack((center + left[:, None] * normal, center - right[:, None] * normal))


def make_episode_fn(race: F1TenthRace):
    """Races as raw car poses, speeds and steering, for the monitor to draw, with
    the track's walls. Packs the generation's fittest racing each other, or the
    champion's race against the bots, and the members' recorded races at once (with
    a leading race axis)."""
    edges = track_edges(race).astype(np.float32)
    car_size = np.array([race.params.length, race.params.width])
    # the top speed, the steering lock, and the speed lost between recorded frames
    # braking as hard as the car can, to scale the speed, steering and braking by
    full_braking = race.params.a_max * race.dt * race.record_every
    limits = np.array([race.max_speed, race.params.s_max, full_braking])

    def episode_fn(state):
        against_bots = isinstance(state, BotRaceState)
        if against_bots:
            cars, crashed = state.race.cars, state.race.crashed
            rewards = state.race.rewards
        else:
            cars, crashed, rewards = state.cars, state.crashed, state.rewards
        cars = np.asarray(cars)
        poses = cars[..., [0, 1, 4]]
        # every recorded race carries its own copy of the track, as the monitor
        # draws each one on its own
        races = poses.shape[:-3]
        data = dict(
            edges=np.broadcast_to(edges, races + edges.shape),
            car_size=np.broadcast_to(car_size, races + car_size.shape),
            limits=np.broadcast_to(limits, races + limits.shape),
            poses=poses,
            speed=cars[..., 3],
            steer=cars[..., 2],
            crashed=np.asarray(crashed),
            # each car's reward so far, at every frame
            rewards=np.asarray(rewards),
        )
        if against_bots:
            data["champion"] = np.asarray(state.seat[0])
        # the generation's fittest racing each other, as against a race of members
        # (several, with a leading race axis) or of the champion and the bots
        field = not against_bots and races == ()
        return Episode("f1tenth_field" if field else "f1tenth", **data)

    return episode_fn


def main():
    parser = argparse.ArgumentParser(description="Race F1TENTH cars by self-play.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--cars", type=int, default=4, help="cars in each race")
    parser.add_argument("--map", default="Spielberg", help="an F1TENTH track")
    parser.add_argument(
        "--race-seconds", type=float, default=20.0, help="length of a race"
    )
    parser.add_argument(
        "--test-seconds",
        type=float,
        default=None,
        help="length of the champion's race against the bots (the one the monitor "
        "shows), if not --race-seconds",
    )
    parser.add_argument(
        "--rounds", type=int, default=2, help="races each genome runs per generation"
    )
    parser.add_argument(
        "--parallel-rounds",
        type=int,
        default=1,
        help="rounds raced side by side, --population x this many cars at once: "
        "worth raising until that's around 6000-12000 cars (where an RTX 5080 "
        "is fully busy)",
    )
    parser.add_argument(
        "--test",
        choices=["field", "bots"],
        default="field",
        help="each generation's --cars fittest race each other, or each new champion "
        "races the bots",
    )
    parser.add_argument(
        "--field-races",
        type=int,
        default=16,
        help="races the fittest run against each other (or the best against the "
        "bots, with --test bots), each time",
    )
    parser.add_argument(
        "--field-every",
        type=int,
        default=10,
        help="generations between the fittest racing each other",
    )
    parser.add_argument("--population", type=int, default=1000, help="population size")
    parser.add_argument(
        "--max-speed",
        type=float,
        default=20.0,
        help="the cars' top speed in m/s; they sense a second of travel ahead",
    )
    parser.add_argument(
        "--grid-spacing",
        type=float,
        default=GRID_SPACING,
        help="metres between places on the starting grid",
    )
    parser.add_argument(
        "--monitor",
        nargs="?",
        const=DEFAULT_URL,
        default=None,
        metavar="URL",
        help=f"log to a turbo-neat monitor (default {DEFAULT_URL})",
    )
    args = parser.parse_args()

    race = F1TenthRace(
        args.cars,
        map_name=args.map,
        max_speed=args.max_speed,
        grid_spacing=args.grid_spacing,
    )
    race_steps = round(args.race_seconds / race.dt)
    test_steps = round((args.test_seconds or args.race_seconds) / race.dt)
    tests = {}
    if args.test == "bots":
        bots = RaceAgainstBots(race)
        print(
            f"bots cover {bot_distance(race, bots, test_steps):.1f}m"
            f" in a {test_steps * race.dt:g}s race"
        )
        tests["baseline_test_fn"] = make_test_fn(
            bots,
            num_steps=test_steps,
            num_episodes=args.field_races,
            frames_every=race.record_every,
        )
    else:
        tests["field_test_fn"] = make_mp_field_fn(
            race,
            args.field_races,
            test_steps,
            record_every=race.record_every,
            record_fn=race.record_frame,
        )
        tests["field_size"] = args.cars
        tests["field_every"] = args.field_every

    neat = NEAT(
        config=make_config(race.obs_size, race.act_size, args.cars, args.population),
        # the first round's races are recorded for the monitor's lineage view
        fitness_fn=make_mp_fitness_fn(
            race,
            steps_per_round=race_steps,
            num_rounds=args.rounds,
            record=args.monitor is not None,
            record_every=race.record_every,
            record_fn=race.record_frame,
            parallel_rounds=args.parallel_rounds,
        ),
        # a lone car races the clock, so its best fitness so far is a fair test
        h2h_test_fn=(
            make_mp_h2h_fitness_fn(race, num_steps=race_steps)
            if args.cars > 1
            else None
        ),
        monitor=Monitor(args.monitor, project="f1tenth") if args.monitor else None,
        **tests,
    )
    neat.run(
        seed=args.seed,
        num_generations=args.generations,
        episode_fn=make_episode_fn(race),
    )


if __name__ == "__main__":
    main()
