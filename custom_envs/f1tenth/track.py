# Ported from F1TENTH Gym JAX (https://github.com/f1tenth/f1tenth_gym_jax), files
# f1tenth_gym_jax/envs/track/track.py, envs/track/cubic_spline.py and
# envs/track/utils.py, and the distance transform in envs/f110_env.py, at commit
# 1b4eb3f5161756bb925987753b965b549097742f.
#
# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng
# Copyright (c) 2023 Hongrui Zheng, Renukanandan Tumu, Luigi Berducci, Ahmad Amine
# MIT licensed: see LICENSE in this directory.
"""F1TENTH racetracks: the map of walls, and positions along the centerline.

Maps are F1TENTH's racetracks (https://github.com/f1tenth/f1tenth_racetracks,
GPL-3.0, from TUM's racetrack-database), which aren't bundled here: they are fetched
on first use from F1TENTH's map server into the cache F1TENTH Gym JAX uses,
~/.cache/f1tenth_gym_jax/maps (or $F1TENTH_GYM_JAX_MAP_DIR)."""

import io
import os
import pathlib
import tarfile
import urllib.error
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

MAP_URL = "http://api.f1tenth.org/{}.tar.xz"
# the centerline segments either side of a car's last one that are searched for its
# nearest point: a car moves at most 0.2m a step, and Spielberg's are 0.4m long
SEARCH_SEGMENTS = 8


def map_dir() -> pathlib.Path:
    configured = os.environ.get("F1TENTH_GYM_JAX_MAP_DIR")
    if configured:
        return pathlib.Path(configured).expanduser()
    cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
    return cache / "f1tenth_gym_jax" / "maps"


def find_track_dir(name: str) -> pathlib.Path:
    """The directory of the named track's map files, downloading them if need be."""
    maps = map_dir()

    def find():
        if maps.exists():
            for d in maps.iterdir():
                if d.is_dir() and d.stem.replace(" ", "") == name:
                    return d

    if (found := find()) is not None:
        return found
    maps.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the {name} track to {maps}")
    try:
        with urllib.request.urlopen(MAP_URL.format(name), timeout=30) as response:
            archive = response.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise FileNotFoundError(f"F1TENTH has no track called {name}") from e
        raise
    # the server's .tar.xz is gzipped, so let tarfile tell
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
        tar.extractall(maps, filter="data")
    if (found := find()) is not None:
        return found
    raise FileNotFoundError(f"the {name} download has no {name} track in it")


class Track:
    """A racetrack: its occupancy map, the distance from every pixel to the nearest
    wall, and its centerline, along which a pose is given in Frenet coordinates
    [s, ey, epsi]: the distance along the centerline from its first point, the
    distance to its left, and the heading relative to it.

    The centerline is the closed polyline through the map's centerline points, with
    the arc length s at each, and a periodic cubic spline through them (of x, y and
    the cosine and sine of the heading at each point) for positions and headings
    in between. As F1TENTH Gym JAX does, a pose's s and ey are those of its nearest
    point on the polyline, and its heading and the side it's on are taken from the
    spline at that s."""

    def __init__(self, name: str):
        track_dir = find_track_dir(name)
        stem = track_dir.stem
        with (track_dir / f"{stem}.yaml").open() as f:
            meta = yaml.safe_load(f)
        self.resolution = float(meta["resolution"])
        self.orig_x, self.orig_y = float(meta["origin"][0]), float(meta["origin"][1])

        # rows from the map's bottom edge up, as y increases: 1 free, 0 wall
        image = Image.open(track_dir / meta["image"]).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        self.free = np.array(image).astype(np.float32) > 128
        self.height, self.width = self.free.shape
        # metres from every pixel to the nearest wall pixel
        self.distance_transform = (
            np.asarray(distance_transform_edt(self.free)) * self.resolution
        )

        # columns x, y, width to the right, width to the left
        x, y, right, left = np.loadtxt(
            track_dir / f"{stem}_centerline.csv", delimiter=","
        ).T
        self.widths = np.column_stack((right, left))
        # the heading at each point, in float32 as F1TENTH Gym JAX has it (which puts
        # cars where it did, to the bit)
        x32, y32 = jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32)
        heading = np.asarray(jnp.arctan2(jnp.gradient(y32), jnp.gradient(x32)), float)
        points = np.column_stack((x, y, np.cos(heading), np.sin(heading)))
        # closed, back to the first point
        points = np.vstack((points, points[:1]))
        self.centerline = points[:, :2]
        self.s = np.concatenate(
            ([0.0], np.cumsum(np.hypot(*np.diff(self.centerline, axis=0).T)))
        )
        self.length = float(self.s[-1])
        spline = CubicSpline(self.s, points, bc_type="periodic")
        # (4, segments, [x, y, cos, sin]): coefficients of each segment's cubic in
        # the distance along it, highest power first
        self._coefficients = jnp.asarray(spline.c, jnp.float32)
        self._s = jnp.asarray(self.s, jnp.float32)
        self._centerline = jnp.asarray(self.centerline, jnp.float32)
        self.num_segments = len(self.centerline) - 1

    def segment(self, s: jax.Array) -> jax.Array:
        """The centerline segment at s, in [0, length)."""
        i = jnp.searchsorted(self._s, s, side="right") - 1
        return jnp.clip(i, 0, self.num_segments - 1)

    def _spline(self, s: jax.Array):
        """x, y and heading of the spline at s, in [0, length)."""
        i = self.segment(s)
        ds = s - self._s[i]
        c = self._coefficients[:, i]
        x, y, cos, sin = ((c[0] * ds + c[1]) * ds + c[2]) * ds + c[3]
        return x, y, jnp.arctan2(sin, cos)

    def frenet_to_cartesian(self, frenet: jax.Array) -> jax.Array:
        """The pose [x, y, yaw] at Frenet coordinates [s, ey, epsi]."""
        s, ey, epsi = frenet[0], frenet[1], frenet[2]
        x, y, heading = self._spline(s % self.length)
        yaw = heading + epsi
        return jnp.stack(
            (
                x - ey * jnp.sin(heading),
                y + ey * jnp.cos(heading),
                jnp.arctan2(jnp.sin(yaw), jnp.cos(yaw)),
            )
        )

    def cartesian_to_frenet(
        self, pose: jax.Array, near: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """The Frenet coordinates [s, ey, epsi] of pose [x, y, yaw], and the segment
        of the centerline nearest it.

        With near, a segment the pose was last nearest, only the SEARCH_SEGMENTS
        either side of it are searched; without it, the whole centerline."""
        if near is None:
            segments = jnp.arange(self.num_segments)
        else:
            offsets = jnp.arange(-SEARCH_SEGMENTS, SEARCH_SEGMENTS + 1)
            segments = (near + offsets) % self.num_segments
        start, end = self._centerline[segments], self._centerline[segments + 1]
        along = end - start
        point = pose[:2]
        t = jnp.clip(
            jnp.sum((point - start) * along, axis=1)
            / (along[:, 0] ** 2 + along[:, 1] ** 2),
            0.0,
            1.0,
        )
        distance = jnp.linalg.norm(point - (start + t[:, None] * along), axis=1)
        k = jnp.argmin(distance)
        nearest = segments[k]
        s = self._s[nearest] + t[k] * (self._s[nearest + 1] - self._s[nearest])
        s = s % self.length

        x, y, heading = self._spline(s)
        # to the left of the centerline, or to the right
        side = jnp.sign(
            (point[0] - x) * -jnp.sin(heading) + (point[1] - y) * jnp.cos(heading)
        )
        epsi = pose[2] - heading
        frenet = jnp.stack(
            (s, distance[k] * side, jnp.arctan2(jnp.sin(epsi), jnp.cos(epsi)))
        )
        return frenet, nearest
