"""Logging a NEAT run to a seaglass server, drawn with turbo-neat's views (the bundle
in neat/views, which every run ships with).

    monitor = Monitor(project="slimevolley")   # $SEAGLASS_URL, else localhost:8008
    monitor.start(config=config.to_dict())
    monitor.log(step, {"max_fitness": 3.2, "episode": Episode("boids", boids=states)})
    monitor.log(step, {"members": Members(ids, parents, species, fitness)})
    monitor.log(step, {"networks": Networks(ids, from_nodes, to_nodes, weights, ...)})
    monitor.log(step, {"returns": Returns(ids, returns)})
    monitor.log(step, {"member_episodes": Episodes(Episode("boids", boids=...), players)})
    monitor.finish()

Start a server with `seaglass serve --dir runs`. Everything else seaglass.Monitor
logs (numbers, Arrays, Data, File, Row) is logged as it is. A generation's population
becomes, under the keys it's logged with (NEAT.run uses these):

    members          a row of the "members" stream: ids, parents (the fitter
                     first, -1 for none), species and fitness, and with the
                     generation's networks, each member's network size
                     (connections, nodes)
    networks         an .npz of every member's network, a "turbo-neat/networks"
                     entry (packed as described in Networks)
    returns          an .npz of every member's reward in each episode it played,
                     a "turbo-neat/returns" entry
    member_episodes  the episodes members played for their fitness: .npz files of
                     at most CHUNK_BYTES each, "turbo-neat/member-episodes" entries
                     whose attrs say which episodes ({"start", "count"}), and a row
                     of the "member_episodes" stream with the env and who played
                     each episode
    episode          a test's episode, a "turbo-neat/episode" entry whose attrs
                     name its env and its players

The views find a generation's files by their entries' key and step, and work out
everything else (who's who, the leaderboard, lines of descent) in the browser.

Logging never raises: if the server is down the run keeps training and says so once.
"""

import os
from typing import Any, Dict, List

import numpy as np
from seaglass import Arrays, Data, Row
from seaglass import Monitor as _Monitor

VIEWS = os.path.join(os.path.dirname(__file__), "views")

# the server --monitor logs to when it isn't given one
DEFAULT_URL = os.environ.get("SEAGLASS_URL") or "http://localhost:8008"

# media types, each drawn by the renderer layout.json names for it
EPISODE = "turbo-neat/episode"
NETWORKS = "turbo-neat/networks"
RETURNS = "turbo-neat/returns"
MEMBER_EPISODES = "turbo-neat/member-episodes"
SPECIES_MAP = "turbo-neat/species-map"

# a generation's member episodes go in files of about this many bytes (uncompressed),
# so a view reads one episode without reading the generation's: an 11-car race is
# a few MB, a cart pole's episode a few kB
CHUNK_BYTES = 2 << 20


class Episode:
    """The raw data of one episode, e.g. Episode("boids", boids=states). The views
    draw it with their renderer for `env` (neat/views/renderers.js), so the training
    run never draws anything.

    With obs, what the agents saw at each frame, (frames, agents, obs_size) or
    (frames, obs_size) for one, the views rerun their networks to show what they
    did at each frame. Agent i is the one in seat i, played by the genome in that
    seat, or by the one genome, if one plays them all; obs_seats, (agents,), seats
    them otherwise, e.g. a policy among bots."""

    def __init__(self, env: str, **data: Any):
        self.env = env
        self.data: Dict[str, Any] = {k: np.asarray(v) for k, v in data.items()}


class Episodes:
    """The episodes a generation's members played for their fitness: an Episode
    whose arrays have a leading episode axis, and the genome ids playing each
    episode, shape (episodes, players). Floats are kept as float16, which is plenty
    to draw them and halves a generation's worth."""

    def __init__(self, episode: Episode, players: Any):
        if "players" in episode.data:
            raise ValueError("an episode logged with Episodes can't have 'players'")
        self.episode = episode
        self.players = players


class Members:
    """Every member of one generation, for the leaderboard and lineage views: their
    genome ids, their parents' ids (shape (n, 2), the fitter parent first, -1 for
    none), species ids and fitness.

    Arrays may still be on the device; they're copied off it when logged, so a
    background logging thread does the copy."""

    def __init__(self, ids: Any, parents: Any, species: Any, fitness: Any):
        self.ids = ids
        self.parents = parents
        self.species = species
        self.fitness = fitness


class Networks:
    """Every member's network in one generation, for the network and lineage views:
    genome ids, and the batched arrays of their condensed graphs, of which the first
    num_connections connections and num_nodes nodes are each genome's. They're
    packed into one .npz, per genome its connections and its nodes, concatenated:

        ids              (n,)  genome ids
        num_connections  (n,)  how many of the connections below are each genome's
        from_nodes, to_nodes, weights        the connections, genome after genome
        num_nodes        (n,)  how many of the nodes below are each genome's
        activation_ids, biases               the nodes, genome after genome

    Like Members, the arrays are copied off the device when logged."""

    def __init__(
        self,
        ids: Any,
        from_nodes: Any,
        to_nodes: Any,
        weights: Any,
        num_connections: Any,
        activation_ids: Any,
        biases: Any,
        num_nodes: Any,
    ):
        self.ids = ids
        self.from_nodes = from_nodes
        self.to_nodes = to_nodes
        self.weights = weights
        self.num_connections = num_connections
        self.activation_ids = activation_ids
        self.biases = biases
        self.num_nodes = num_nodes

    def packed(self) -> Dict[str, np.ndarray]:
        num_connections = np.asarray(self.num_connections)
        num_nodes = np.asarray(self.num_nodes)
        capacity = np.asarray(self.from_nodes).shape[1]
        # row-major masking keeps each genome's entries together, in order
        conns = np.arange(capacity) < num_connections[:, None]
        nodes = np.arange(capacity) < num_nodes[:, None]
        return {
            "ids": np.asarray(self.ids, dtype=np.int32),
            "num_connections": num_connections.astype(np.int32),
            "from_nodes": np.asarray(self.from_nodes)[conns].astype(np.int32),
            "to_nodes": np.asarray(self.to_nodes)[conns].astype(np.int32),
            "weights": np.asarray(self.weights)[conns].astype(np.float32),
            "num_nodes": num_nodes.astype(np.int32),
            "activation_ids": np.asarray(self.activation_ids)[nodes].astype(np.int16),
            "biases": np.asarray(self.biases)[nodes].astype(np.float32),
        }


class Returns:
    """Every member's reward in each episode it played for its fitness in one
    generation: genome ids, and the rewards, shape (episodes, members), for the
    member view's episode stats.

    Like Members, the arrays are copied off the device when logged."""

    def __init__(self, ids: Any, returns: Any):
        self.ids = ids
        self.returns = returns


def _fitness(values: Any) -> List[Any]:
    # 6 significant digits keeps float32 noise out of the stream; JSON has no NaN or
    # inf, so a diverged fitness is null
    return [
        float(f"{f:.6g}") if np.isfinite(f) else None
        for f in np.asarray(values, dtype=np.float32).tolist()
    ]


def _chunks(sizes: np.ndarray, budget: int) -> List[slice]:
    """Consecutive runs of items of `sizes` bytes, each at most `budget` bytes but
    for an item bigger than that on its own."""
    out, start, total = [], 0, 0
    for i, size in enumerate(sizes.tolist()):
        if i > start and total + size > budget:
            out.append(slice(start, i))
            start, total = i, 0
        total += size
    out.append(slice(start, len(sizes)))
    return out


class Monitor(_Monitor):
    """A NEAT run's connection to a seaglass server (seaglass.Monitor), with the run
    drawn by turbo-neat's views, and the population types above logged as the
    module's docstring says.

    Args:
        url: the server; else $SEAGLASS_URL, else http://localhost:8008
        project: the project the run belongs to, e.g. "cartpole"
        name: the run's name; the server makes one up if None
        tags: labels for the run, as well as those in $SEAGLASS_TAGS
        views: the bundle the run is drawn with (turbo-neat's own)
    """

    def __init__(
        self,
        url: str | None = None,
        project: str = "default",
        name: str | None = None,
        tags: List[str] | None = None,
        views: str | None = VIEWS,
        **kwargs: Any,
    ):
        super().__init__(
            url, project=project, name=name, views=views, tags=tags, **kwargs
        )
        # the species each genome was born into, by id (-1 for ids not seen yet), to
        # say who played a test's episode: a member's name comes from it
        self._birth_species = np.full(0, -1, dtype=np.int32)

    def log(self, step: int, data: Dict[str, Any]) -> None:
        """Queue values for one step: anything seaglass.Monitor.log takes, and the
        population types of this module. Arrays still on the device are copied off
        it here, so call this on a logging thread (NEAT.run does)."""
        if self.run_id is None:
            return
        data = dict(data)
        # the episodes' chunks are logged after the rest, a log each
        later: List[Dict[str, Any]] = []
        networks = data.get("networks")
        packed = networks.packed() if isinstance(networks, Networks) else None
        if packed is not None:
            data["networks"] = Arrays(NETWORKS, **packed)
        # members first: a test's players are named after the species they were
        # born into, which may be this generation
        for key, value in list(data.items()):
            if isinstance(value, Members):
                data[key] = self._members(value, packed)
        for key, value in list(data.items()):
            if isinstance(value, Returns):
                data[key] = Arrays(
                    RETURNS,
                    ids=np.asarray(value.ids, dtype=np.int32),
                    # one row per member, so a member's are one slice
                    returns=np.asarray(value.returns, dtype=np.float32).T,
                )
            elif isinstance(value, Episodes):
                row, chunks = self._episodes(value)
                data[key] = row
                later += [{key: chunk} for chunk in chunks]
            elif isinstance(value, Episode):
                data[key] = self._episode(value)
            elif isinstance(value, dict) and value.get("type") == "species_pca":
                data[key] = Data(value, type=SPECIES_MAP)
        super().log(step, data)
        for extra in later:
            super().log(step, extra)

    def _members(self, members: Members, packed: Dict[str, np.ndarray] | None) -> Row:
        ids = np.asarray(members.ids).astype(np.int64)
        parents = np.asarray(members.parents).astype(np.int64).reshape(-1, 2)
        species = np.asarray(members.species).astype(np.int32)
        if len({len(ids), len(parents), len(species)}) > 1:
            raise ValueError("ids, parents and species differ in length")
        if ids.size:
            size = int(max(ids.max(), parents.max())) + 1
            if size > len(self._birth_species):
                grown = np.full(max(size, 2 * len(self._birth_species)), -1, np.int32)
                grown[: len(self._birth_species)] = self._birth_species
                self._birth_species = grown
            new = self._birth_species[ids] < 0
            self._birth_species[ids[new]] = species[new]
        fields: Dict[str, Any] = {
            "ids": ids.tolist(),
            "parents": parents.tolist(),
            "species": species.tolist(),
            "fitness": _fitness(members.fitness),
        }
        # each member's network size, so a line of descent can tell where its
        # structure changed without reading every generation's networks
        if packed is not None and len(packed["ids"]):
            order = np.argsort(packed["ids"])
            at = np.searchsorted(packed["ids"], ids, sorter=order)
            rows = order[at.clip(0, len(order) - 1)]
            found = packed["ids"][rows] == ids
            for name, sizes in (("connections", "num_connections"), ("nodes", "num_nodes")):
                fields[name] = np.where(found, packed[sizes][rows], -1).tolist()
        return Row(**fields)

    def _episodes(self, episodes: Episodes) -> tuple[Row, List[Arrays]]:
        data: Dict[str, Any] = {
            k: v.astype(np.float16) if np.issubdtype(v.dtype, np.floating) else v
            for k, v in episodes.episode.data.items()
        }
        players = np.asarray(episodes.players, dtype=np.int32)
        count = len(players)
        per_episode = sum(v.nbytes for v in data.values()) / max(count, 1)
        chunks = []
        for part in _chunks(np.full(count, per_episode), CHUNK_BYTES):
            chunks.append(
                Arrays(
                    MEMBER_EPISODES,
                    attrs={"start": part.start, "count": part.stop - part.start},
                    **{k: v[part] for k, v in data.items()},
                )
            )
        row = Row(env=episodes.episode.env, players=players.tolist())
        return row, chunks

    def _episode(self, episode: Episode) -> Arrays:
        data: Dict[str, Any] = dict(episode.data)
        attrs: Dict[str, Any] = {"env": episode.env}
        # who played each seat, if the run said, for the views to name, with each
        # one's reward over the episode if the run recorded it; a lone policy among
        # bots says which seat is its
        ids = data.pop("players", None)
        if ids is not None:
            ids = np.asarray(ids).astype(np.int64).reshape(-1)
            final = data["rewards"][-1] if "rewards" in data else None
            seats = [int(data["policy"])] if "policy" in data else range(len(ids))
            players = []
            for seat, gid in zip(seats, ids.tolist()):
                known = 0 <= gid < len(self._birth_species)
                species = int(self._birth_species[gid]) if known else -1
                player: Dict[str, Any] = {
                    "id": gid,
                    "birth_species": species if species >= 0 else None,
                }
                if final is not None:
                    player["reward"] = float(np.asarray(final).reshape(-1)[seat])
                players.append(player)
            attrs["players"] = players
        return Arrays(EPISODE, attrs=attrs, **data)
