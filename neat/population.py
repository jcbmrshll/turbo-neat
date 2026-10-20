from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from neat.config import GenomeConfig, MutationConfig, SelectionConfig
from neat.genome import (
    Genome,
    add_random_connection,
    add_random_node,
    compatibility_distance,
    disable_random_connection,
    disable_random_node,
    mutate_connections,
    mutate_nodes,
)
from neat.genome import crossover as crossover_genomes
from neat.species import (
    SpeciesData,
    assign_species,
    init_species_data,
    next_gen,
    remove_extinct_species,
    remove_stagnant_species,
    reset_counts,
)
from neat.utils import apply_where, mask_data, round_to_integers


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Population:
    batched_genome: Genome
    prev_batched_genome: Genome
    next_innovation_id: jax.Array
    next_genome_id: jax.Array
    generation: jax.Array
    species_data: SpeciesData
    # store in population for mutation scaling
    add_node_prob: float
    add_connection_prob: float
    disable_node_prob: float
    disable_connection_prob: float
    mutate_weight_prob: float
    mutate_weight_std: float
    mutate_activation_prob: float
    mutate_bias_prob: float
    mutate_bias_std: float


def speciate(population: Population, selection_config: SelectionConfig) -> Population:
    population = replace(population, species_data=reset_counts(population.species_data))
    c_conn, c_weight = selection_config.compatibility_coefficients
    prev = population.prev_batched_genome
    new = population.batched_genome
    compatibility_fn = partial(compatibility_distance, c_conn=c_conn, c_weight=c_weight)
    compatibility_fn_over_prev = jax.vmap(
        compatibility_fn, in_axes=(0, None), out_axes=0
    )
    compatibility_fn_over_new = jax.vmap(
        compatibility_fn_over_prev, in_axes=(None, 0), out_axes=1
    )

    distances_to_prev = compatibility_fn_over_new(new, prev)

    # with species_representatives, each species' representative: its fittest member
    # in the last generation, and for a species started in this pass, the member that
    # started it (by its index in new, -1 for none yet)
    slots = population.species_data.species_id
    in_slot = prev.species_id[None, :] == slots[:, None]
    rep_prev = jnp.argmax(jnp.where(in_slot, prev.fitness[None, :], -jnp.inf), axis=1)
    has_prev = in_slot.any(axis=1)
    founders = jnp.full(slots.shape, -1, dtype=jnp.int32)

    def assign_member(idx, carry):
        population, founders = carry
        new = population.batched_genome

        species_data = population.species_data
        new_i = jax.tree.map(lambda x: x[idx], new)
        compatibility_fn = partial(
            compatibility_distance, new_i, c_conn=c_conn, c_weight=c_weight
        )
        dist_to_prev = distances_to_prev[idx]
        dist_to_new = jax.vmap(compatibility_fn)(new)
        seen_in_new_mask = jnp.arange(new.batch_size) < idx

        # sum distances to each species in prev
        match_species_prev = (
            species_data.species_id[None, :] == prev.species_id[:, None]
        )
        species_distances = jnp.where(
            match_species_prev & species_data.mask, dist_to_prev[:, None], 0
        ).sum(axis=0)
        species_counts = jnp.where(match_species_prev & species_data.mask, 1, 0).sum(
            axis=0
        )
        # sum distances to each species in new
        match_species_new = species_data.species_id[None, :] == new.species_id[:, None]
        species_distances += jnp.where(
            match_species_new & seen_in_new_mask[:, None] & species_data.mask,
            dist_to_new[:, None],
            0,
        ).sum(axis=0)
        species_counts += jnp.where(
            match_species_new & seen_in_new_mask[:, None] & species_data.mask, 1, 0
        ).sum(axis=0)

        mean_distances = jnp.where(
            species_counts > 0, species_distances / species_counts, jnp.inf
        )
        if selection_config.species_representatives:
            # the distance to each species' representative instead
            mean_distances = jnp.where(
                founders >= 0,
                dist_to_new[jnp.maximum(founders, 0)],
                jnp.where(has_prev, dist_to_prev[rep_prev], jnp.inf),
            )
        # the distance to the nearest species, to log how close genomes come to
        # starting a new one
        nearest = jnp.min(jnp.where(species_data.mask, mean_distances, jnp.inf))
        measured = jnp.isfinite(nearest)
        species_data = replace(
            species_data,
            distance_max=jnp.where(
                measured,
                jnp.maximum(species_data.distance_max, nearest),
                species_data.distance_max,
            ),
            distance_sum=species_data.distance_sum + jnp.where(measured, nearest, 0.0),
            distance_count=species_data.distance_count + measured,
        )

        slots_before = species_data.next_idx
        species_data, assigned_species = assign_species(
            species_data,
            mean_distances,
            new_i.species_id,
            new_i.fitness,
            species_data.threshold,
            max_transfer_age=selection_config.max_transfer_age,
            # with a target, new species only start while there are fewer
            species_limit=selection_config.target_species,
        )

        # a member that started a species represents it for the rest of the pass
        founders = jnp.where(
            species_data.next_idx > slots_before,
            founders.at[slots_before].set(idx),
            founders,
        )
        new = replace(new, species_id=new.species_id.at[idx].set(assigned_species))
        population = replace(population, batched_genome=new, species_data=species_data)
        return population, founders

    population, _ = jax.lax.fori_loop(
        0, prev.batch_size, assign_member, (population, founders)
    )

    species_data = remove_extinct_species(population.species_data)
    species_data = next_gen(species_data, selection_config.fitness_ema_period)
    species_data = remove_stagnant_species(species_data, selection_config.stagnation_fn)
    if selection_config.target_species is not None:
        # nudge the threshold towards the number of species wanted
        count = species_data.mask.sum()
        step = selection_config.speciation_threshold_step
        threshold = jnp.where(
            count < selection_config.target_species,
            species_data.threshold / step,
            species_data.threshold,
        )
        # the threshold only decides when a new species starts (a member always
        # joins its nearest species), so above the furthest any member was from its
        # nearest species it would only wind up: keep it within a step of that
        threshold = jnp.where(
            species_data.distance_count > 0,
            jnp.minimum(threshold, species_data.distance_max * step),
            threshold,
        )
        threshold = jnp.maximum(threshold, selection_config.min_speciation_threshold)
        species_data = replace(species_data, threshold=threshold)
    return replace(population, species_data=species_data)


def mutate(
    population: Population,
    rng: jax.Array,
    elite_mask: jax.Array,
    mutation_config: MutationConfig,
    genome_config: GenomeConfig,
) -> Population:
    """Mutate the population"""
    batched_genome = population.batched_genome
    batch_size = batched_genome.batch_size
    next_innovation_id = population.next_innovation_id
    not_elites_mask = ~elite_mask

    # disable connections
    disable_conn_prob = population.disable_connection_prob
    rng, rng_disable_conn, rng_mask = jax.random.split(rng, 3)
    disable_conn_mask = jax.random.bernoulli(rng_mask, disable_conn_prob, (batch_size,))
    disable_conn_mask &= not_elites_mask
    batched_genome = apply_where(
        batched_genome,
        disable_random_connection,
        disable_conn_mask,
        jax.random.split(rng_disable_conn, batch_size),
    )

    # disable nodes
    disable_node_prob = population.disable_node_prob
    rng, rng_disable_node, rng_mask = jax.random.split(rng, 3)
    disable_node_mask = jax.random.bernoulli(rng_mask, disable_node_prob, (batch_size,))
    disable_node_mask &= not_elites_mask
    batched_genome = apply_where(
        batched_genome,
        disable_random_node,
        disable_node_mask,
        jax.random.split(rng_disable_node, batch_size),
    )

    # add nodes
    add_node_prob = population.add_node_prob
    rng, rng_add_node, rng_mask = jax.random.split(rng, 3)
    add_node_mask = jax.random.bernoulli(rng_mask, add_node_prob, (batch_size,))
    add_node_mask &= not_elites_mask
    # allocate innovation ids
    new_ids_needed = add_node_mask.sum()
    innovation_ids = (
        add_node_mask.repeat(2).cumsum() + next_innovation_id - 1
    ).reshape(batch_size, 2)
    next_innovation_id += new_ids_needed * 2

    ids_1 = innovation_ids[:, 0]
    ids_2 = innovation_ids[:, 1]

    batched_genome = apply_where(
        batched_genome,
        add_random_node,
        add_node_mask,
        jax.random.split(rng_add_node, batch_size),
        ids_1,
        ids_2,
        num_activation_fns=genome_config.num_activation_functions,
    )

    # add connections
    add_conn_prob = population.add_connection_prob
    rng, rng_add_conn, rng_mask = jax.random.split(rng, 3)
    add_conn_mask = jax.random.bernoulli(rng_mask, add_conn_prob, (batch_size,))
    add_conn_mask &= not_elites_mask
    # allocate innovation ids
    new_ids_needed = add_conn_mask.sum()
    innovation_ids = add_conn_mask.cumsum() + next_innovation_id - 1
    next_innovation_id += new_ids_needed

    batched_genome = apply_where(
        batched_genome,
        add_random_connection,
        add_conn_mask,
        jax.random.split(rng_add_conn, batch_size),
        innovation_ids,
        weight_mean=genome_config.init_weight_mean,
        weight_std=genome_config.init_weight_std,
    )

    # mutate nodes
    mutate_act_prob = population.mutate_activation_prob
    mutate_bias_prob = population.mutate_bias_prob
    rng, rng_mutate_node = jax.random.split(rng, 2)
    batched_genome = apply_where(
        batched_genome,
        mutate_nodes,
        not_elites_mask,
        jax.random.split(rng_mutate_node, batch_size),
        mutate_act_prob=mutate_act_prob,
        mutate_bias_prob=mutate_bias_prob,
        num_activation_fns=genome_config.num_activation_functions,
        bias_noise_std=population.mutate_bias_std,
        allow_output_activation_mutation=mutation_config.allow_output_act_mutation,
        allow_input_activation_mutation=mutation_config.allow_input_act_mutation,
        allow_output_bias_mutation=mutation_config.allow_output_bias_mutation,
        allow_input_bias_mutation=mutation_config.allow_input_bias_mutation,
    )

    # mutate connections
    mutate_conn_prob = population.mutate_weight_prob
    rng, rng_mutate_conn = jax.random.split(rng, 2)
    batched_genome = apply_where(
        batched_genome,
        mutate_connections,
        not_elites_mask,
        jax.random.split(rng_mutate_conn, batch_size),
        mutation_prob=mutate_conn_prob,
        noise_std=population.mutate_weight_std,
    )
    return replace(
        population, batched_genome=batched_genome, next_innovation_id=next_innovation_id
    )


def crossover(
    population: Population,
    rng: jax.Array,
    elite_mask: jax.Array,
    parent_idxs_1: jax.Array,
    parent_idxs_2: jax.Array,
) -> Population:
    parents_1 = jax.tree.map(lambda x: x[parent_idxs_1], population.batched_genome)
    parents_2 = jax.tree.map(lambda x: x[parent_idxs_2], population.batched_genome)
    crossover_mask = (parents_1.fitness > parents_2.fitness) | elite_mask
    apply_mask = partial(mask_data, mask=crossover_mask)
    superior_parents = jax.tree.map(apply_mask, parents_1, parents_2)
    inferior_parents = jax.tree.map(apply_mask, parents_2, parents_1)
    # perform crossover
    crossover_keys = jax.random.split(rng, population.batched_genome.batch_size)
    # apply crossover to non-elite members
    offspring = apply_where(
        superior_parents,
        crossover_genomes,
        (~elite_mask),
        crossover_keys,
        inferior_parents,
    )
    # offspring are new individuals; elites carry on as themselves
    born_mask = ~elite_mask
    new_ids = population.next_genome_id + jnp.cumsum(born_mask) - 1
    parent_ids = jnp.stack(
        [superior_parents.genome_id, inferior_parents.genome_id], axis=-1
    )
    offspring = replace(
        offspring,
        genome_id=mask_data(new_ids, offspring.genome_id, born_mask),
        parent_ids=mask_data(parent_ids, offspring.parent_ids, born_mask),
    )
    return replace(
        population,
        prev_batched_genome=population.batched_genome,
        batched_genome=offspring,
        next_genome_id=population.next_genome_id + born_mask.sum(),
    )


def allocate_offspring(
    population: Population, selection_config: SelectionConfig
) -> Tuple[jax.Array, jax.Array]:
    species_mask = population.species_data.mask
    ema_min = population.species_data.ema_fitness.min(
        where=species_mask, initial=jnp.inf
    )
    ema_max = population.species_data.ema_fitness.max(
        where=species_mask, initial=-jnp.inf
    )
    norm_fitness = (population.species_data.ema_fitness - ema_min) / (
        ema_max - ema_min + jnp.finfo(jnp.float32).eps
    )
    # each species' share of the next generation; a lower temperature favors the
    # fittest species more
    offspring_proportion = jax.nn.softmax(
        norm_fitness / selection_config.offspring_temperature, where=species_mask
    )
    offspring_counts_float = offspring_proportion * selection_config.population_size
    offspring_counts_rounded = round_to_integers(
        offspring_counts_float, selection_config.population_size
    )
    elite_counts = jnp.minimum(
        jnp.floor(
            selection_config.elitism * population.species_data.species_size
        ).astype(jnp.int32),
        offspring_counts_rounded,
    )
    offspring_counts = offspring_counts_rounded - elite_counts
    species_2x = jnp.tile(
        jnp.arange(selection_config.maximum_species, dtype=jnp.int32), 2
    )
    elite_and_offspring = jnp.concatenate([elite_counts, offspring_counts])
    new_pop_species_idxs = jnp.repeat(
        species_2x,
        elite_and_offspring,
        total_repeat_length=selection_config.population_size,
    )
    elite_mask = jnp.arange(population.batched_genome.batch_size) < elite_counts.sum()

    return new_pop_species_idxs, elite_mask


def select_parents(
    population: Population,
    rng: jax.Array,
    offspring_species_idxs: jax.Array,
    elite_mask: jax.Array,
    selection_config: SelectionConfig,
) -> Tuple[jax.Array, jax.Array]:
    offspring_species = population.species_data.species_id[offspring_species_idxs]
    sorted_species = jnp.argsort(
        jnp.where(
            population.batched_genome.species_id[None, ...]
            == offspring_species[..., None],
            population.batched_genome.fitness,
            -jnp.inf,
        ),
        axis=1,
        descending=True,
    )

    mask = (
        jnp.arange(population.batched_genome.batch_size)
        < ((1 - selection_config.cutoff_pct) * population.species_data.species_size)[
            ..., None
        ]
    )

    # each offspring draws its parents uniformly from its species' eligible members
    eligible = mask[offspring_species_idxs]
    probs = eligible / eligible.sum(axis=-1, keepdims=True)
    rng1, rng2 = jax.random.split(rng)
    rng1 = jax.random.split(rng1, population.batched_genome.batch_size)
    rng2 = jax.random.split(rng2, population.batched_genome.batch_size)

    choice_fn = partial(
        jax.random.choice, shape=(selection_config.selection_tournament_size,)
    )
    parents_1_pool = jax.vmap(choice_fn)(rng1, sorted_species, p=probs)
    parents_2_pool = jax.vmap(choice_fn)(rng2, sorted_species, p=probs)

    parents_1 = parents_1_pool[
        jnp.arange(population.batched_genome.batch_size),
        jnp.argmax(population.batched_genome.fitness[parents_1_pool], axis=-1),
    ]
    parents_2 = parents_2_pool[
        jnp.arange(population.batched_genome.batch_size),
        jnp.argmax(population.batched_genome.fitness[parents_2_pool], axis=-1),
    ]

    # assign elite parents (these will have no offspring and will just be copied to the next generation)
    elite_idxs = jnp.zeros_like(parents_1, dtype=jnp.int32)
    species_d_mask = (
        (offspring_species_idxs == jnp.roll(offspring_species_idxs, shift=1))
        .at[0]
        .set(False)
    )
    elite_idxs = jax.lax.fori_loop(
        0,
        population.batched_genome.batch_size,
        lambda i, e: e.at[i].set(
            jnp.where(species_d_mask[i] & elite_mask[i], e[i - 1] + 1, 0)
        ),
        elite_idxs,
    )

    parents_1 = jnp.where(
        elite_mask,
        sorted_species[jnp.arange(population.batched_genome.batch_size), elite_idxs],
        parents_1,
    )
    return parents_1, parents_2


def create_next_generation(
    population: Population,
    rng: jax.Array,
    selection_config: SelectionConfig,
    mutation_config: MutationConfig,
    genome_config: GenomeConfig,
) -> Population:
    # speciate current generation
    population = speciate(population, selection_config)
    # allocate new population members to species
    offspring_species_idxs, elite_mask = allocate_offspring(
        population, selection_config
    )
    # select parents
    parents_rng, rng = jax.random.split(rng)
    parent_idxs_1, parent_idxs_2 = select_parents(
        population, parents_rng, offspring_species_idxs, elite_mask, selection_config
    )
    # crossover
    crossover_rng, rng = jax.random.split(rng)
    population = crossover(
        population, crossover_rng, elite_mask, parent_idxs_1, parent_idxs_2
    )
    # mutate
    mutate_rng, rng = jax.random.split(rng)
    population = mutate(
        population, mutate_rng, elite_mask, mutation_config, genome_config
    )
    return population


def _init_population(
    batched_genome: Genome,
    mutation_config: MutationConfig,
    selection_config: SelectionConfig,
    next_innovation_id: ArrayLike,
    next_genome_id: ArrayLike,
    generation: int = 0,
    next_species_id: int = 0,
) -> Population:
    return Population(
        batched_genome=batched_genome,
        prev_batched_genome=batched_genome,
        next_innovation_id=jnp.int32(next_innovation_id),
        next_genome_id=jnp.int32(next_genome_id),
        generation=jnp.int32(generation),
        species_data=init_species_data(
            selection_config.maximum_species,
            next_species_id,
            selection_config.speciation_threshold,
        ),
        add_node_prob=mutation_config.add_node_prob,
        add_connection_prob=mutation_config.add_connection_prob,
        disable_node_prob=mutation_config.disable_node_prob,
        disable_connection_prob=mutation_config.disable_connection_prob,
        mutate_weight_prob=mutation_config.mutate_weight_prob,
        mutate_weight_std=mutation_config.mutate_weight_std,
        mutate_activation_prob=mutation_config.mutate_activation_prob,
        mutate_bias_prob=mutation_config.mutate_bias_prob,
        mutate_bias_std=mutation_config.mutate_bias_std,
    )
