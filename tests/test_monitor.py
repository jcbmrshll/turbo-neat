"""neat.monitor against a seaglass server in this process: what a generation's
population becomes on the server, which is what the views (neat/views) read."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from seaglass.bundle import problems, read_bundle
from seaglass.server import make_server

import neat.monitor as nm
from neat.monitor import Episode, Episodes, Members, Monitor, Networks, Returns


@pytest.fixture
def server(tmp_path):
    srv = make_server("127.0.0.1", 0, tmp_path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()
    srv.server_close()


def run_dir(root: Path) -> Path:
    (run,) = [p for p in root.iterdir() if p.name != "bundles"]
    return run


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_views_are_a_valid_bundle():
    assert problems(read_bundle(nm.VIEWS)) == []


def test_a_generation(server, monkeypatch):
    url, root = server
    # room for two of the members' episodes (2 x 3 float16s) a file
    monkeypatch.setattr(nm, "CHUNK_BYTES", 2 * (2 * 3 * 2))
    monitor = Monitor(url, project="test")
    monitor.start(config={"genome_config": {"input_size": 2, "output_size": 1}}, total=1)
    capacity = 6
    ids = np.array([10, 11, 12])
    from_nodes = np.zeros((3, capacity), np.int32)
    from_nodes[:, :2] = [[0, 1], [0, 3], [1, 2]]
    monitor.log(
        0,
        {
            "mean_fitness": np.float32(1.5),
            "members": Members(
                ids=ids,
                parents=np.array([[-1, -1], [10, 10], [10, 11]]),
                species=np.array([0, 1, 1]),
                fitness=np.array([1.0, np.nan, 2.0000001], np.float32),
            ),
            "networks": Networks(
                ids=ids[::-1],
                from_nodes=from_nodes[::-1],
                to_nodes=np.full((3, capacity), 2),
                weights=np.full((3, capacity), 0.5),
                num_connections=np.array([2, 2, 1]),
                activation_ids=np.zeros((3, capacity)),
                biases=np.zeros((3, capacity)),
                num_nodes=np.array([3, 4, 3]),
            ),
            "returns": Returns(ids=ids, returns=np.arange(6.0).reshape(2, 3)),
            "member_episodes": Episodes(
                Episode("cartpole", state=np.ones((3, 2, 3), np.float32)),
                players=np.array([[10], [11], [12]]),
            ),
            "episode": Episode(
                "cartpole",
                state=np.ones((2, 3)),
                rewards=np.array([[0.0, 0.0], [1.0, 2.0]]),
                players=np.array([12, 10]),
            ),
            "species_map": {"type": "species_pca", "species": []},
        },
    )
    monitor.finish()
    run = run_dir(root)

    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "finished" and meta["bundle"] == monitor.bundle_hash
    assert (root / "bundles" / meta["bundle"] / "layout.json").exists()
    assert jsonl(run / "metrics.jsonl")[0]["mean_fitness"] == 1.5

    # members: a stream row, with each member's network size from the networks
    (members,) = jsonl(run / "streams" / "members.jsonl")
    assert members["ids"] == [10, 11, 12]
    assert members["parents"] == [[-1, -1], [10, 10], [10, 11]]
    assert members["species"] == [0, 1, 1]
    assert members["fitness"] == [1.0, None, 2.0]
    assert members["connections"] == [1, 2, 2]
    assert members["nodes"] == [3, 4, 3]

    media = jsonl(run / "media.jsonl")
    by_key = {}
    for e in media:
        by_key.setdefault(e["key"], []).append(e)

    def arrays(entry):
        with np.load(run / "files" / entry["file"]) as z:
            return {k: z[k] for k in z.files}

    (networks,) = by_key["networks"]
    assert networks["type"] == nm.NETWORKS
    packed = arrays(networks)
    assert packed["ids"].tolist() == [12, 11, 10]
    assert packed["from_nodes"].tolist() == [1, 2, 0, 3, 0]
    assert packed["weights"].dtype == np.float32

    (returns,) = by_key["returns"]
    assert arrays(returns)["returns"].tolist() == [[0, 3], [1, 4], [2, 5]]

    # members' episodes: their players in a stream row, the arrays in chunks
    (index,) = jsonl(run / "streams" / "member_episodes.jsonl")
    assert index["env"] == "cartpole" and index["players"] == [[10], [11], [12]]
    chunks = sorted(by_key["member_episodes"], key=lambda e: e["attrs"]["start"])
    assert [(c["attrs"]["start"], c["attrs"]["count"]) for c in chunks] == [(0, 2), (2, 1)]
    state = np.concatenate([arrays(c)["state"] for c in chunks])
    assert state.shape == (3, 2, 3) and state.dtype == np.float16

    # a test's episode names its players by the species they were born into
    (episode,) = by_key["episode"]
    assert episode["type"] == nm.EPISODE
    assert episode["attrs"] == {
        "env": "cartpole",
        "players": [
            {"id": 12, "birth_species": 1, "reward": 1.0},
            {"id": 10, "birth_species": 0, "reward": 2.0},
        ],
    }
    assert "players" not in arrays(episode)

    (species_map,) = by_key["species_map"]
    assert species_map["type"] == nm.SPECIES_MAP


def test_logging_without_a_server_never_raises():
    monitor = Monitor("http://127.0.0.1:9", project="test")
    monitor.start()
    monitor.log(0, {"members": Members([1], [[-1, -1]], [0], [1.0])})
    monitor.finish()
