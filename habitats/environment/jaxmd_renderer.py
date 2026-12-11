# coding=utf-8
# Copyright 2026 Google DeepMind.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-NumPy 2D renderer for periodic atomistic JAX-MD snapshots."""

import dataclasses
import math
from typing import Self

import numpy as np
from numpy import typing as npt

_RgbColor = tuple[int, int, int]

_BACKGROUND_RGB: _RgbColor = (18, 22, 30)
_BOX_EDGE_RGB: _RgbColor = (100, 116, 139)
_BOND_RGB: _RgbColor = (148, 163, 184)
_COORDINATION_RGB: tuple[_RgbColor, ...] = (
    (251, 146, 60),  # 0 neighbors (isolated)
    (251, 146, 60),  # 1 neighbor (chain end)
    (56, 189, 248),  # 2 neighbors (1D sp chain)
    (52, 211, 153),  # 3 neighbors (sp2 honeycomb)
    (192, 132, 252),  # 4+ neighbors (dense/defect)
)

_BOX_PADDING_SCALE = 0.8
_ATOM_RADIUS_ANGSTROM = 0.32
_MIN_ATOM_RADIUS_PX = 2
_MIN_SPAN_ANGSTROM = 1e-6


@dataclasses.dataclass(frozen=True)
class _Viewport:
  """Affine mapping from 2D world coordinates (Angstroms) to canvas pixels.

  Attributes:
    center_world: Periodic cell center in Angstroms, shape (2,).
    center_px: Canvas center (x, y) in pixels, shape (2,).
    scale: Uniform scale factor in pixels per Angstrom.
  """

  center_world: np.ndarray
  center_px: np.ndarray
  scale: float

  @classmethod
  def fit_corners(cls, corners: np.ndarray, height: int, width: int) -> Self:
    """Builds a viewport fitting `corners` inside `(height, width)`."""
    min_xy = corners.min(axis=0)
    max_xy = corners.max(axis=0)
    span_xy = np.maximum(max_xy - min_xy, _MIN_SPAN_ANGSTROM)
    scale = min(
        _BOX_PADDING_SCALE * width / float(span_xy[0]),
        _BOX_PADDING_SCALE * height / float(span_xy[1]),
    )
    center_px = np.array([0.5 * (width - 1), 0.5 * (height - 1)], np.float32)
    return cls(0.5 * (min_xy + max_xy), center_px, scale)

  def to_pixel(self, world_xy: np.ndarray) -> np.ndarray:
    """Projects world `(..., 2)` coordinates to canvas pixel coordinates."""
    scale_xy = np.array([self.scale, -self.scale], dtype=np.float32)
    return self.center_px + (world_xy - self.center_world) * scale_xy


def _draw_segment(
    canvas: np.ndarray,
    start_px: np.ndarray,
    end_px: np.ndarray,
    color: _RgbColor,
) -> None:
  """Rasterizes a 1-pixel line segment clipped to the canvas bounds."""
  height, width, _ = canvas.shape
  delta = end_px - start_px
  t_min, t_max = 0.0, 1.0
  for origin, slope, limit in (
      (float(start_px[0]), float(delta[0]), float(width - 1)),
      (float(start_px[1]), float(delta[1]), float(height - 1)),
  ):
    if slope == 0.0:
      if origin < 0.0 or origin > limit:
        return
    else:
      t0, t1 = -origin / slope, (limit - origin) / slope
      t_min = max(t_min, min(t0, t1))
      t_max = min(t_max, max(t0, t1))
  if t_min > t_max:
    return
  start = start_px + t_min * delta
  span = (t_max - t_min) * delta
  steps = max(1, math.ceil(float(np.linalg.norm(span))))
  weights = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
  coords = np.rint(start + weights * span).astype(np.int32)
  valid = np.all((coords >= 0) & (coords < (width, height)), axis=1)
  canvas[coords[valid, 1], coords[valid, 0]] = color


def _draw_circle(
    canvas: np.ndarray,
    center_px: np.ndarray,
    radius_px: int,
    color: _RgbColor,
) -> None:
  """Rasterizes a filled disk at pixel `center_px` onto `canvas`."""
  height, width, _ = canvas.shape
  x_px, y_px = center_px
  center_x = round(float(x_px))
  center_y = round(float(y_px))
  x_min = max(0, center_x - radius_px)
  x_max = min(width, center_x + radius_px + 1)
  y_min = max(0, center_y - radius_px)
  y_max = min(height, center_y + radius_px + 1)
  if x_min >= x_max or y_min >= y_max:
    return
  grid_y, grid_x = np.ogrid[y_min:y_max, x_min:x_max]
  mask = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2 <= radius_px**2
  canvas[y_min:y_max, x_min:x_max][mask] = color


def _draw_bonds(
    canvas: np.ndarray,
    world_2d: np.ndarray,
    atoms_px: np.ndarray,
    bonded: np.ndarray,
    is_direct: np.ndarray,
    world_delta: np.ndarray,
    viewport: _Viewport,
) -> None:
  """Draws covalent bonds, splitting periodic-wrap bonds into half-stubs."""
  rows, cols = np.nonzero(np.triu(bonded, k=1))
  for i, j in zip(rows, cols, strict=True):
    if is_direct[i, j]:
      _draw_segment(canvas, atoms_px[i], atoms_px[j], _BOND_RGB)
    else:
      half = 0.5 * world_delta[i, j, :2]
      end_i = viewport.to_pixel(world_2d[i] + half)
      end_j = viewport.to_pixel(world_2d[j] - half)
      _draw_segment(canvas, atoms_px[i], end_i, _BOND_RGB)
      _draw_segment(canvas, atoms_px[j], end_j, _BOND_RGB)


def _validate_inputs(
    positions: npt.ArrayLike,
    box: npt.ArrayLike,
    bond_cutoff: float,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Validates render inputs and returns wrapped `(positions, lattice)`."""
  if height <= 0 or width <= 0:
    raise ValueError(f"Image size must be positive, got {height}x{width}.")
  if not np.isfinite(bond_cutoff) or bond_cutoff <= 0.0:
    raise ValueError(f"Invalid bond_cutoff: {bond_cutoff}.")
  lattice = np.asarray(box, dtype=np.float32)
  dim = lattice.shape[0] if lattice.ndim == 2 else 0
  if lattice.ndim != 2 or lattice.shape != (dim, dim) or dim < 2:
    raise ValueError(f"box must be square with dim >= 2, got {lattice.shape}.")
  if not np.all(np.isfinite(lattice)):
    raise ValueError("box must contain only finite values.")
  coords = np.asarray(positions, dtype=np.float32)
  if coords.ndim != 2 or coords.shape[1] != dim:
    raise ValueError(
        f"Expected positions shape (N, {dim}), got {coords.shape}."
    )
  if not np.all(np.isfinite(coords)):
    raise ValueError("positions must contain only finite values.")
  return coords % 1.0, lattice


def render_atomic_snapshot(
    positions: npt.ArrayLike,
    box: npt.ArrayLike,
    bond_cutoff: float,
    height: int = 240,
    width: int = 320,
) -> np.ndarray:
  """Renders a periodic atomic configuration as a 2D RGB snapshot.

  Draws the periodic cell parallelogram (top-down onto the first two axes if
  dimension > 2), covalent bonds within `bond_cutoff`, and atoms colored by
  coordination number.

  Args:
    positions: Fractional coordinates of shape `(num_atoms, dimension)`.
    box: Periodic cell matrix of shape `(dimension, dimension)` in Angstroms,
      with lattice vectors as columns.
    bond_cutoff: Positive bond distance cutoff in Angstroms.
    height: Output image height in pixels.
    width: Output image width in pixels.

  Returns:
    RGB uint8 image array of shape `(height, width, 3)`.

  Raises:
    ValueError: If image sizes, cutoff, finiteness, or array shapes are invalid.
  """
  wrapped, lattice = _validate_inputs(
      positions, box, bond_cutoff, height, width
  )
  canvas = np.empty((height, width, 3), dtype=np.uint8)
  canvas[:, :] = _BACKGROUND_RGB

  # Lattice vectors are columns of `lattice`, so world coords are
  # `wrapped @ lattice.T` (projected onto the first two axes for d > 2).
  basis_x, basis_y = lattice[:2, 0], lattice[:2, 1]
  corners = np.stack(
      [np.zeros(2, np.float32), basis_x, basis_x + basis_y, basis_y]
  )
  viewport = _Viewport.fit_corners(corners, height=height, width=width)
  corners_px = viewport.to_pixel(corners)
  for edge in range(4):
    _draw_segment(
        canvas, corners_px[edge], corners_px[(edge + 1) % 4], _BOX_EDGE_RGB
    )

  num_atoms = wrapped.shape[0]
  if num_atoms == 0:
    return canvas

  pair_delta = wrapped[None, :, :] - wrapped[:, None, :]
  wrap_shifts = np.round(pair_delta)
  world_delta = (pair_delta - wrap_shifts) @ lattice.T
  distances = np.linalg.norm(world_delta, axis=-1)
  bonded = (distances < bond_cutoff) & ~np.eye(num_atoms, dtype=bool)
  is_direct = np.all(wrap_shifts == 0.0, axis=-1)
  world_2d = (wrapped @ lattice.T)[:, :2]
  atoms_px = viewport.to_pixel(world_2d)
  _draw_bonds(
      canvas, world_2d, atoms_px, bonded, is_direct, world_delta, viewport
  )

  radius = max(
      _MIN_ATOM_RADIUS_PX, round(_ATOM_RADIUS_ANGSTROM * viewport.scale)
  )
  max_tier = len(_COORDINATION_RGB) - 1
  for atom_px, degree in zip(atoms_px, np.sum(bonded, axis=-1), strict=True):
    color = _COORDINATION_RGB[min(int(degree), max_tier)]
    _draw_circle(canvas, atom_px, radius, color)
  return canvas
