# neat-jax
**neat-jax** is a hardware-accelerated implementation of the 2002 paper [NEAT](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) (NeuroEvolution of Augmenting Toplogies) in JAX.

(cool visualization of evolving neural networks)

Inspired by compute constraints faced at that time, NEAT is an evolutionary training algorithm that evolves a population of tiny neural networking by perturbing weights, changing activations, and adding+removing neurons.

## Quickstart

## Monitoring runs
Training runs push metrics, episode renders, the champion's network and every member of every generation (with its network and the episode it played for its fitness) to a small local dashboard. Members get names (`big-red-dog`: two adjectives for the individual, an animal for its species), a leaderboard, and a lineage view that traces any of them back through its parents:

```sh
uv run turbo-neat-monitor            # http://localhost:8008, runs stored in ./runs
uv run examples/boids.py --monitor   # in another shell
```

## Contributing

## Credits
- The F1TENTH racing environment in `custom_envs/f1tenth/` (used by `examples/f1tenth.py`) ports its car physics and track geometry from [F1TENTH Gym JAX](https://github.com/f1tenth/f1tenth_gym_jax) (MIT licensed; see `custom_envs/f1tenth/LICENSE`). Its single-track vehicle model follows the [CommonRoad vehicle models](https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models/).
- The racetracks are F1TENTH's ([f1tenth_racetracks](https://github.com/f1tenth/f1tenth_racetracks), GPL-3.0, built on TUM's [racetrack-database](https://github.com/TUMFTM/racetrack-database)). They aren't bundled: the first run downloads the track from F1TENTH's map server into `~/.cache/f1tenth_gym_jax/maps`.

## Further Reading
- *Neural Network Evolution Playground with Backprop NEAT*, David Ha: https://blog.otoro.net/2016/05/07/backprop-neat/
- *Evolving Neural Networks through
Augmenting Topologies* (NEAT Paper): http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf
