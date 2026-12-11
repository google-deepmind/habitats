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

"""Macroscopic thermodynamic, mechanical, and structural JAX-MD observables."""

from collections.abc import Mapping
import functools

from habitats.environment import jaxmd_physics
import jax
import jax.numpy as jnp
from jax_md import quantity
from jax_md import simulate
from jax_md import space
import numpy as np
from numpy import typing as npt

_KELVIN_PER_KILOKELVIN = 1000.0

OBSERVATION_KEYS: tuple[str, ...] = (
    "temp_instantaneous",  # Instantaneous kinetic temperature (10^3 K).
    "temp_target",  # Thermostat target temperature (10^3 K).
    "potential_energy_per_atom",  # Potential energy per atom (eV/atom).
    "number_density",  # Packing density N / det(box) (atoms/Angstrom^d).
    "pressure",  # Isotropic virial + kinetic pressure (eV/Angstrom^d).
    "shear_stress",  # Mean off-diagonal virial + kinetic shear stress (eV/A^d).
    "box_aspect_ratio",  # Log ratio log(max(L) / min(L)).
    "box_shear_tilt",  # Mean dimensionless shear tilt tan(alpha).
    "mean_coordination",  # Mean bonded neighbor count within bond_cutoff.
    "std_coordination",  # Std dev of per-atom bonded neighbor counts.
)


def _compute_thermodynamic_obs(
    sim_state: simulate.NVTLangevinState,
    box: jax.Array,
    temp_kelvin: jax.Array,
    system: jaxmd_physics.TersoffSystem,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes instantaneous temp, target temp (10^3 K), and energy per atom."""
  # `sim_apply_fn` removes center-of-mass momentum, leaving
  # `(num_atoms - 1) * dimension` thermalized degrees of freedom.
  spec = system.spec
  degrees_of_freedom = max(1, spec.num_atoms - 1) * spec.dimension
  kinetic_energy = quantity.kinetic_energy(
      momentum=sim_state.momentum, mass=sim_state.mass
  )
  # Equipartition theorem: K = (dof / 2) * k_B * T  =>  k_B * T = 2 * K / dof.
  instantaneous_kt = 2.0 * kinetic_energy / float(degrees_of_freedom)
  kt_scale = _KELVIN_PER_KILOKELVIN * system.kb_ev_per_k
  temp_instantaneous = jnp.asarray(instantaneous_kt / kt_scale, jnp.float32)
  temp_target = temp_kelvin / _KELVIN_PER_KILOKELVIN
  total_energy = system.energy_fn(sim_state.position, box=box)
  return temp_instantaneous, temp_target, total_energy / float(spec.num_atoms)


def _compute_box_obs(
    box: jax.Array, num_atoms: int, dimension: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes number density, log aspect ratio, and mean shear tilt of `box`."""
  # For an upper-triangular cell matrix, diagonal entries are axis lengths L_i
  # and cell area/volume is det(box) = prod(L_i).
  lengths = jnp.diag(box)
  number_density = float(num_atoms) / jnp.prod(lengths)
  box_aspect_ratio = jnp.log(jnp.max(lengths) / jnp.min(lengths))
  rows, cols = jnp.triu_indices(dimension, k=1)
  box_shear_tilt = jnp.mean(box[rows, cols] / lengths[cols])
  return number_density, box_aspect_ratio, box_shear_tilt


def _compute_stress_obs(
    sim_state: simulate.NVTLangevinState,
    box: jax.Array,
    system: jaxmd_physics.TersoffSystem,
) -> tuple[jax.Array, jax.Array]:
  """Computes isotropic virial + kinetic pressure and mean shear stress."""
  raw_stress = quantity.stress(
      system.energy_fn,
      sim_state.position,
      box,
      mass=sim_state.mass,
      velocity=sim_state.velocity,
  )
  # Symmetrize numerical virial derivative to remove tiny float32 asymmetry.
  stress_tensor = 0.5 * (raw_stress + jnp.swapaxes(raw_stress, -1, -2))
  dimension = system.spec.dimension
  pressure = jnp.trace(stress_tensor) / float(dimension)
  rows, cols = jnp.triu_indices(dimension, k=1)
  shear_stress = jnp.mean(stress_tensor[rows, cols])
  return pressure, shear_stress


def _compute_coordination_obs(
    positions: jax.Array,
    box: jax.Array,
    system: jaxmd_physics.TersoffSystem,
) -> tuple[jax.Array, jax.Array]:
  """Computes mean and std dev of per-atom bonded neighbor counts."""
  displacement = functools.partial(system.displacement_fn, box=box)
  distances = space.distance(
      space.map_product(displacement)(positions, positions)
  )
  not_self = ~jnp.eye(system.spec.num_atoms, dtype=jnp.bool_)
  bonded = not_self & (distances < system.spec.bond_cutoff_angstrom)
  coordination = jnp.sum(bonded.astype(jnp.float32), axis=-1)
  return jnp.mean(coordination), jnp.std(coordination)


def compute_observations(
    sim_state: simulate.NVTLangevinState,
    box: jax.Array,
    temp_kelvin: jax.Array,
    system: jaxmd_physics.TersoffSystem,
) -> jax.Array:
  """Computes the 10 macroscopic descriptors ordered by `OBSERVATION_KEYS`.

  Args:
    sim_state: Current JAX-MD `NVTLangevinState`.
    box: Upper-triangular periodic cell matrix of shape `(d, d)` in Angstroms.
    temp_kelvin: Scalar float32 thermostat target temperature in K.
    system: Configured `TersoffSystem` providing energy and displacement
      callables.

  Returns:
    Float32 observation vector of shape `(10,)`.
  """
  temp_instantaneous, temp_target, energy_per_atom = _compute_thermodynamic_obs(
      sim_state, box, temp_kelvin, system
  )
  number_density, box_aspect_ratio, box_shear_tilt = _compute_box_obs(
      box, system.spec.num_atoms, system.spec.dimension
  )
  pressure, shear_stress = _compute_stress_obs(sim_state, box, system)
  mean_coordination, std_coordination = _compute_coordination_obs(
      sim_state.position, box, system
  )
  observables = {
      "temp_instantaneous": temp_instantaneous,
      "temp_target": temp_target,
      "potential_energy_per_atom": energy_per_atom,
      "number_density": number_density,
      "pressure": pressure,
      "shear_stress": shear_stress,
      "box_aspect_ratio": box_aspect_ratio,
      "box_shear_tilt": box_shear_tilt,
      "mean_coordination": mean_coordination,
      "std_coordination": std_coordination,
  }
  return jnp.array([observables[k] for k in OBSERVATION_KEYS], jnp.float32)


def decode_observation(observation: npt.ArrayLike) -> Mapping[str, float]:
  """Decodes a 10-element observation vector into named physical descriptors.

  Args:
    observation: Array-like of 10 scalar observation values.

  Returns:
    Mapping from each name in `OBSERVATION_KEYS` to its float value.

  Raises:
    ValueError: If `observation` does not have 10 elements.
  """
  flat = np.asarray(observation, dtype=float).reshape(-1)
  if flat.size != len(OBSERVATION_KEYS):
    raise ValueError(
        f"Expected {len(OBSERVATION_KEYS)} observation values, got {flat.size}."
    )
  return dict(zip(OBSERVATION_KEYS, flat.tolist(), strict=True))
