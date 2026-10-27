"""Evolve a flocking policy for EvoJAX's boids environment.

Every fish steers by the same network, seeing its nearest fish, and the fitness is
minus the flock's energy over 100 steps: fish penalized for crowding, for heading
off from their neighbors, and for having none ahead to follow. Each fish's own
term adds a fixed -50 that no flock avoids, and the fish start scattered, so the
best a flock can do is roughly -70; random steering scores about -100. With the
population of 1000, the best tested fitness reached -73.5 to -80.5 within 100
generations in four runs, three of them better than -75.

    uv run examples/boids.py --generations 100
    uv run examples/boids.py --monitor

Start a seaglass server first with `uv run seaglass serve --dir runs`.
"""

import argparse

from evojax.task.flocking import FlockingTask

import neat.activations as act
from neat.monitor import DEFAULT_URL, Episode, Monitor
from neat.config import GenomeConfig, MutationConfig, NEATConfig, SelectionConfig
from neat.fitness import make_fitness_fn, make_test_fn
from neat.neat import NEAT
from neat.species import make_improvement_stagnation_fn
from neat.testing import make_top_k_test

NUM_STEPS = 100
# every fish runs the same network; the monitor keeps what this many of them saw
OBSERVED_FISH = 3
# episodes each genome plays for its fitness
NUM_EPISODES = 8


def get_input_label(idx: int) -> str:
    neighbor_num = idx // 3
    if idx % 3 == 0:
        return f"Neighbor {neighbor_num}: X"
    elif idx % 3 == 1:
        return f"Neighbor {neighbor_num}: Y"
    else:
        return f"Neighbor {neighbor_num}: Theta"


def get_output_label(idx: int) -> str:
    if idx == 0:
        return "d_theta"
    else:
        return "d_speed"


def make_config(input_size: int, output_size: int) -> NEATConfig:
    mutation_config = MutationConfig(
        add_connection_prob=0.05,
        add_node_prob=0.03,
        disable_connection_prob=0.05,
        disable_node_prob=0.03,
        mutate_weight_std=0.1,
        mutate_weight_prob=0.8,
        mutate_activation_prob=0.0,
        mutate_bias_prob=0.0,
        mutate_bias_std=0.0,
    )

    genome_config = GenomeConfig(
        input_size=input_size,
        output_size=output_size,
        initial_capacity=100,
        init_weight_mean=0.0,
        init_weight_std=1.0,
        activation_fns=[act.iden, act.sigmoid, act.tanh, act.relu],
        input_activation=act.iden,
        output_activation=act.tanh,
        input_labels=[get_input_label(i) for i in range(input_size)],
        output_labels=[get_output_label(i) for i in range(output_size)],
        capacity_growth_strategy="linear",
        init_mode="full",
    )

    selection_config = SelectionConfig(
        population_size=1000,
        cutoff_pct=0.1,
        speciation_threshold=1.0,
        compatibility_coefficients=(1.0, 0.9),
        elitism=0.1,
        stagnation_fn=make_improvement_stagnation_fn(max_stagnated_steps=20),
        max_transfer_age=1,
        maximum_species=5,
        selection_tournament_size=8,
    )

    return NEATConfig(
        mutation_config=mutation_config,
        genome_config=genome_config,
        selection_config=selection_config,
    )


def episode_fn(state):
    """An episode as raw boid states (x, y, theta), for the monitor to draw, and
    what the first few fish saw, for it to show the network's activations as any of
    them swims; also packs the members' recorded episodes at once, with a leading
    episode axis."""
    return Episode("boids", boids=state.state, obs=state.obs[..., :OBSERVED_FISH, :])


def main():
    parser = argparse.ArgumentParser(
        description="Evolve a flocking policy for EvoJAX's boids environment."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument(
        "--monitor",
        nargs="?",
        const=DEFAULT_URL,
        default=None,
        metavar="URL",
        help=f"log to a seaglass server (default {DEFAULT_URL})",
    )
    args = parser.parse_args()

    train_env = FlockingTask(NUM_STEPS, action_type=1)
    test_env = FlockingTask(NUM_STEPS, action_type=1)

    neat = NEAT(
        config=make_config(train_env.obs_shape[0], train_env.act_shape[0]),
        # record every member's episode for the monitor's lineage view
        fitness_fn=make_fitness_fn(
            env=train_env,
            num_steps=NUM_STEPS,
            num_episodes=NUM_EPISODES,
            record=args.monitor is not None,
            # one random start ranks the fittest poorly, and genomes are only
            # comparable on the same ones
            replicate_rng=True,
        ),
        # every 10th generation's 10 fittest, over 100 episodes each
        test_fn=make_top_k_test(
            make_test_fn(env=test_env, num_steps=NUM_STEPS, num_episodes=100)
        ),
        monitor=Monitor(args.monitor, project="boids") if args.monitor else None,
    )
    neat.run(seed=args.seed, num_generations=args.generations, episode_fn=episode_fn)


if __name__ == "__main__":
    main()
