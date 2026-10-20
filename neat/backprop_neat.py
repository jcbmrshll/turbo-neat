from dataclasses import replace
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from monitor import Monitor
from neat.activations import ActivationSelector
from neat.config import NEATConfig
from neat.fitness import Recording
from neat.genome import Genome, prepare_for_inference
from neat.neat import NEAT, evolve_one_generation
from neat.population import Population
from neat.species import species_pca
from neat.testing import PopulationTestFn

# called like a FitnessFn on a fresh batch of data; returns fitness (-loss) and
# (weight grads, bias grads) of the loss for each genome, then, if it was made to
# record, a Recording of what each genome was scored on
BackpropFn = Callable[..., Tuple[Any, ...]]

# fitness given to a genome whose loss is no longer finite
DIVERGED_FITNESS = -1e6


def gradient_step(
    genome: Genome,
    weight_grads: jax.Array,
    bias_grads: jax.Array,
    learning_rate: float,
    max_grad_norm: Optional[float],
) -> Genome:
    """Take one gradient descent step on every genome in a batch."""
    weight_grads = jnp.nan_to_num(weight_grads)
    bias_grads = jnp.nan_to_num(bias_grads)
    if max_grad_norm is not None:
        # clip the gradient norm of each genome separately
        norm = jnp.sqrt(
            jnp.sum(weight_grads**2, axis=-1) + jnp.sum(bias_grads**2, axis=-1)
        )
        scale = jnp.minimum(1.0, max_grad_norm / (norm + 1e-8))[..., None]
        weight_grads = weight_grads * scale
        bias_grads = bias_grads * scale
    return replace(
        genome,
        graph=replace(
            genome.graph, weights=genome.graph.weights - learning_rate * weight_grads
        ),
        node_biases=genome.node_biases - learning_rate * bias_grads,
    )


def evaluate_and_train(
    rng: jax.Array,
    population: Population,
    backprop_fn: BackpropFn,
    learning_rate: float,
    num_steps: int,
    max_grad_norm: Optional[float],
    activation_selector: ActivationSelector,
    eval_batches: int,
    context: Any = None,
) -> Tuple[
    Population,
    Optional[Recording],
    jax.Array,
    Dict[str, jax.Array],
    Dict[str, jax.Array],
]:
    """Train the weights and biases of every genome by gradient descent, then score
    the trained genomes on eval_batches fresh batches: fitness is their mean.

    The trained weights are kept (and inherited), so the population's weights improve
    across generations as well as within them. Also returns what each genome was
    scored on in the first batch, if backprop_fn records it, and each batch's
    fitness, (batches, genomes), as the episodes each genome played (see
    neat.neat.evaluate)."""
    population = replace(
        population, batched_genome=prepare_for_inference(population.batched_genome)
    )
    genome = population.batched_genome
    train_rng, eval_rng = jax.random.split(rng)

    def train_step(genome: Genome, rng: jax.Array) -> Tuple[Genome, None]:
        _, (weight_grads, bias_grads), *_ = backprop_fn(
            rng=rng, genome=genome, activation_selector=activation_selector
        )
        return gradient_step(
            genome, weight_grads, bias_grads, learning_rate, max_grad_norm
        ), None

    genome, _ = jax.lax.scan(train_step, genome, jax.random.split(train_rng, num_steps))
    # one batch keeps the rng it always had
    eval_rngs = (
        jax.random.split(eval_rng, eval_batches) if eval_batches > 1 else [eval_rng]
    )
    scored = [
        backprop_fn(rng=rng, genome=genome, activation_selector=activation_selector)
        for rng in eval_rngs
    ]
    returns = jnp.stack([fitnesses for fitnesses, *_ in scored])
    returns = jnp.where(jnp.isfinite(returns), returns, DIVERGED_FITNESS)
    recording = scored[0][2] if len(scored[0]) > 2 else None
    genome = replace(genome, fitness=returns.mean(axis=0))
    # backprop's fitness functions give no stats of their episodes, and take no context
    return replace(population, batched_genome=genome), recording, returns, {}, {}


class BackpropNEAT(NEAT):
    """NEAT algorithm with backpropagation for network parameters"""

    def __init__(
        self,
        config: NEATConfig,
        backprop_fn: BackpropFn,
        test_fn: Optional[PopulationTestFn] = None,
        test_every: int = 10,
        monitor: Optional[Monitor] = None,
        eval_batches: int = 1,
    ):
        """eval_batches: fresh batches each genome is scored on after training, for
        a less noisy fitness."""
        if eval_batches < 1:
            raise ValueError("eval_batches must be at least 1")
        self.config = config
        self.activation_selector = config.genome_config.activation_selector
        self.monitor = monitor
        # backprop's fitness functions take no context (see NEAT.__init__)
        self.context_fn = None

        if config.mutation_config.mutate_weight_prob > 0:
            print(
                "Mutate weight probability is greater than 0. This is not supported by backprop NEAT. Setting mutate_weight_prob to 0."
            )
            self.config.mutation_config.mutate_weight_prob = 0.0
        if config.mutation_config.mutate_bias_prob > 0:
            print(
                "Mutate bias probability is greater than 0. This is not supported by backprop NEAT. Setting mutate_bias_prob to 0."
            )
            self.config.mutation_config.mutate_bias_prob = 0.0
        if config.mutation_config.learning_rate <= 0:
            raise ValueError("Learning rate must be greater than 0 for backprop NEAT")
        if config.mutation_config.backprop_steps <= 0:
            raise ValueError("backprop_steps must be greater than 0 for backprop NEAT")

        self.evaluate_population = jax.jit(
            partial(
                evaluate_and_train,
                backprop_fn=backprop_fn,
                learning_rate=config.mutation_config.learning_rate,
                num_steps=config.mutation_config.backprop_steps,
                max_grad_norm=config.mutation_config.max_grad_norm,
                activation_selector=self.activation_selector,
                eval_batches=eval_batches,
            )
        )
        self.evolve = jax.jit(partial(evolve_one_generation, config=config))
        self.map_species = jax.jit(
            partial(species_pca, num_species=config.selection_config.maximum_species)
        )
        self._init_test(test_fn, test_every)
