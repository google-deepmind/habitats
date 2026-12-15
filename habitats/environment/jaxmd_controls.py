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

"""Initial sampling and bounded thermostat/cell controls for JAX-MD."""

import dataclasses

from habitats.environment import jaxmd_physics
import jax
import jax.numpy as jnp

_INIT_JITTER_FRACTION = 0.2


@dataclasses.dataclass(frozen=True)
class ControlBounds:
  """Physical bounds and per-step rate limits for thermostat and cell control.

  Attributes:
    min_temp_k: Minimum allowed thermostat target temperature in Kelvin.
    max_temp_k: Maximum allowed thermostat target temperature in Kelvin.
    max_temp_step_k: Maximum temperature change per RL step in Kelvin.
    min_box_length: Minimum diagonal periodic cell length in Angstroms.
    max_box_length: Maximum diagonal periodic cell length in Angstroms.
    max_shear_tilt: Maximum absolute dimensionless shear tilt `tan(alpha)`.
    max_strain_rate: Maximum multiplicative length strain and additive tilt
      change per RL step.
  """

  min_temp_k: float = 100.0
  max_temp_k: float = 5000.0
  max_temp_step_k: float = 250.0
  min_box_length: float = jaxmd_physics.MIN_BOX_LEN
  max_box_length: float = jaxmd_physics.MAX_BOX_LEN
  max_shear_tilt: float = 0.4
  max_strain_rate: float = 0.02

  def __post_init__(self) -> None:
    if self.min_temp_k <= 0.0 or self.min_temp_k >= self.max_temp_k:
      raise ValueError(
          "Expected 0 < min_temp_k < max_temp_k, got"
          f" ({self.min_temp_k}, {self.max_temp_k})."
      )
    if self.min_box_length <= 0.0 or self.min_box_length >= self.max_box_length:
      raise ValueError(
          "Expected 0 < min_box_length < max_box_length, got"
          f" ({self.min_box_length}, {self.max_box_length})."
      )
    for name, value in (
        ("max_temp_step_k", self.max_temp_step_k),
        ("max_strain_rate", self.max_strain_rate),
    ):
      if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}.")
    if self.max_shear_tilt < 0.0:
      raise ValueError(
          f"max_shear_tilt must be non-negative, got {self.max_shear_tilt}."
      )


DEFAULT_CONTROL_BOUNDS = ControlBounds()


def sample_initial_positions_unit_cube(
    rng: jax.Array, num_atoms: int, dimension: int
) -> jax.Array:
  """Samples disordered fractional coordinates in `[0, 1)^d` without overlaps.

  Places atoms on a jittered regular lattice inside the unit hypercube so that
  no pair starts inside the Tersoff repulsive core radius.

  Args:
    rng: JAX PRNG key.
    num_atoms: Number of atoms to sample (must be >= 1).
    dimension: Spatial dimensionality (must be >= 2).

  Returns:
    Float32 fractional coordinates of shape `(num_atoms, dimension)` in
    `[0, 1)^d`.

  Raises:
    ValueError: If `num_atoms < 1` or `dimension < 2`.
  """
  if num_atoms < 1:
    raise ValueError(f"num_atoms must be >= 1, got {num_atoms}.")
  if dimension < 2:
    raise ValueError(f"dimension must be >= 2, got {dimension}.")
  grid_side = round(num_atoms ** (1.0 / dimension))
  if grid_side**dimension < num_atoms:
    grid_side += 1
  axes = [
      (jnp.arange(grid_side, dtype=jnp.float32) + 0.5) / grid_side
      for _ in range(dimension)
  ]
  mesh = jnp.meshgrid(*axes, indexing="ij")
  all_sites = jnp.stack([axis_grid.reshape(-1) for axis_grid in mesh], axis=-1)
  perm_key, jitter_key = jax.random.split(rng)
  chosen = jax.random.permutation(perm_key, all_sites)[:num_atoms]
  max_jitter = _INIT_JITTER_FRACTION / grid_side
  jitter = jax.random.uniform(
      jitter_key, (num_atoms, dimension), jnp.float32, -max_jitter, max_jitter
  )
  return jnp.mod(chosen + jitter, 1.0)


def update_temperature_and_box(
    temp_kelvin: jax.Array,
    box: jax.Array,
    action: jax.Array,
    dimension: int,
    bounds: ControlBounds = DEFAULT_CONTROL_BOUNDS,
) -> tuple[jax.Array, jax.Array]:
  """Applies bounded thermostat and upper-triangular box updates from `action`.

  Clips `action` values to `[-1.0, 1.0]` rather than raising because this runs
  inside `jax.jit`/`jax.vmap` on device and continuous policies can emit
  slightly out-of-bounds samples before squashing. Static shapes are validated
  at trace time.

  Args:
    temp_kelvin: Scalar float32 current thermostat target temperature in K.
    box: Upper-triangular float32 cell matrix in Angstroms, shape `(d, d)`.
    action: Continuous control vector of shape `(1 + d + d * (d - 1) // 2,)`,
      nominally in `[-1.0, 1.0]`: `action[0]` is temperature delta, `action[1 :
      1 + d]` are diagonal box length strain rates, and `action[1 + d :]` are
      upper-triangular shear-tilt deltas.
    dimension: Spatial dimensionality `d` of `box` (must be >= 2).
    bounds: Physical limits and per-step rate bounds.

  Returns:
    Tuple `(new_temp, new_box)` clamped to `bounds`.

  Raises:
    ValueError: If `dimension < 2`, or `box`/`action` shapes do not match.
  """
  if dimension < 2:
    raise ValueError(f"dimension must be >= 2, got {dimension}.")
  if box.shape != (dimension, dimension):
    raise ValueError(
        f"box must have shape ({dimension}, {dimension}), got {box.shape}."
    )
  expected_action_size = 1 + dimension + dimension * (dimension - 1) // 2
  action_values = jnp.asarray(action, dtype=jnp.float32)
  if action_values.shape != (expected_action_size,):
    raise ValueError(
        f"action must have shape ({expected_action_size},), got"
        f" {action_values.shape}."
    )
  clipped = jnp.clip(action_values, -1.0, 1.0)
  new_temp = jnp.clip(
      temp_kelvin + bounds.max_temp_step_k * clipped[0],
      bounds.min_temp_k,
      bounds.max_temp_k,
  ).astype(jnp.float32)
  old_lengths = jnp.diag(box)
  new_lengths = jnp.clip(
      old_lengths * (1.0 + bounds.max_strain_rate * clipped[1 : 1 + dimension]),
      bounds.min_box_length,
      bounds.max_box_length,
  )
  rows, cols = jnp.triu_indices(dimension, k=1)
  old_tilts = box[rows, cols] / old_lengths[cols]
  new_tilts = jnp.clip(
      old_tilts + bounds.max_strain_rate * clipped[1 + dimension :],
      -bounds.max_shear_tilt,
      bounds.max_shear_tilt,
  )
  new_box = (
      jnp.diag(new_lengths)
      .at[rows, cols]
      .set(new_tilts * new_lengths[cols])
      .astype(jnp.float32)
  )
  return new_temp, new_box
