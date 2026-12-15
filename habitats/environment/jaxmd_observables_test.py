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

from collections.abc import Mapping
import dataclasses
import math

from absl.testing import absltest
from absl.testing import parameterized
from habitats.environment import jaxmd_observables
from habitats.environment import jaxmd_physics
import jax
import jax.numpy as jnp
import numpy as np

_GRAPHENE_BOND = 1.46060096
_GRAPHENE_ENERGY_EV = -7.3932
_KELVIN_PER_KILOKELVIN = 1000.0
_STRAIN_STEP = 2e-3


def _graphene_supercell() -> tuple[jax.Array, jax.Array]:
  """Returns fractional coordinates and box for a 4x4 2D graphene supercell."""
  cell = np.array([3.0 * _GRAPHENE_BOND, math.sqrt(3.0) * _GRAPHENE_BOND])
  box_diag = 4.0 * cell
  basis = np.array([
      [0.0, 0.0],
      [_GRAPHENE_BOND, 0.0],
      [1.5 * _GRAPHENE_BOND, 0.5 * cell[1]],
      [2.5 * _GRAPHENE_BOND, 0.5 * cell[1]],
  ])
  gx, gy = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
  origins = np.stack([gx.ravel(), gy.ravel()], axis=-1) * cell
  coords = ((origins[:, None, :] + basis[None, :, :]).reshape(-1, 2)) / box_diag
  return jnp.array(coords, jnp.float32), jnp.diag(
      jnp.array(box_diag, jnp.float32)
  )


def _eval_decoded(
    system: jaxmd_physics.TersoffSystem,
    positions: jax.Array,
    box: jax.typing.ArrayLike,
    temp_k: float,
    momentum: jax.typing.ArrayLike | None = None,
) -> Mapping[str, float]:
  """Evaluates and decodes observables for a static or moving configuration."""
  cell = jnp.asarray(box, jnp.float32)
  kt = jnp.float32(jaxmd_physics.TEMP_INIT_K * system.kb_ev_per_k)
  mass = jnp.float32(system.mass)
  key = jax.random.PRNGKey(0)
  sim = system.sim_init_fn(key, positions, mass=mass, kT=kt, box=cell)
  momenta = (
      jnp.zeros_like(sim.momentum)
      if momentum is None
      else jnp.asarray(momentum, jnp.float32)
  )
  sim = dataclasses.replace(sim, momentum=momenta)
  obs = jaxmd_observables.compute_observations(
      sim, cell, jnp.float32(temp_k), system
  )
  return jaxmd_observables.decode_observation(np.asarray(obs))


def _finite_difference_stress(
    system: jaxmd_physics.TersoffSystem,
    positions: jax.Array,
    box: np.ndarray,
    momentum: np.ndarray,
) -> np.ndarray:
  """Computes symmetrized virial + kinetic stress tensor by central difference."""
  identity = np.eye(2)
  virial = np.zeros((2, 2))
  for row in range(2):
    for col in range(2):
      strain = np.zeros((2, 2))
      strain[row, col] = _STRAIN_STEP
      box_plus = jnp.array((identity + strain) @ box, jnp.float32)
      box_minus = jnp.array((identity - strain) @ box, jnp.float32)
      energy_diff = float(system.energy_fn(positions, box=box_plus)) - float(
          system.energy_fn(positions, box=box_minus)
      )
      virial[row, col] = energy_diff / (2.0 * _STRAIN_STEP)
  velocities = momentum / system.mass
  kinetic = system.mass * (velocities.T @ velocities)
  raw = (kinetic - virial) / float(np.linalg.det(box))
  return 0.5 * (raw + raw.T)


class JAXMDObservablesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._system = jaxmd_physics.build_tersoff_system("carbon")
    self._positions, self._eq_box = _graphene_supercell()

  def test_decode_observation_maps_all_keys_and_rejects_bad_size(self):
    decoded = jaxmd_observables.decode_observation(np.arange(10, dtype=float))
    self.assertCountEqual(decoded, jaxmd_observables.OBSERVATION_KEYS)
    self.assertEqual(decoded["temp_instantaneous"], 0.0)
    self.assertEqual(decoded["std_coordination"], 9.0)
    with self.assertRaisesRegex(ValueError, "Expected 10 observation values"):
      jaxmd_observables.decode_observation(np.zeros(9, dtype=float))

  def test_graphene_equilibrium_observables(self):
    obs = _eval_decoded(
        self._system, self._positions, self._eq_box, temp_k=100.0
    )
    density = 4.0 / (3.0 * math.sqrt(3.0) * _GRAPHENE_BOND**2)
    energy = obs["potential_energy_per_atom"]
    self.assertAlmostEqual(obs["temp_instantaneous"], 0.0, places=6)
    self.assertAlmostEqual(obs["temp_target"], 0.1, places=6)
    self.assertAlmostEqual(energy, _GRAPHENE_ENERGY_EV, places=3)
    self.assertAlmostEqual(obs["number_density"], density, places=5)
    self.assertAlmostEqual(obs["pressure"], 0.0, places=3)
    self.assertAlmostEqual(obs["shear_stress"], 0.0, places=5)
    self.assertAlmostEqual(obs["mean_coordination"], 3.0, places=5)
    self.assertAlmostEqual(obs["std_coordination"], 0.0, places=5)

  @parameterized.named_parameters(
      dict(testcase_name="compressed", scale=0.98, expected_sign=1.0),
      dict(testcase_name="stretched", scale=1.02, expected_sign=-1.0),
  )
  def test_graphene_isotropic_strain_pressure_sign(
      self, scale: float, expected_sign: float
  ):
    box = self._eq_box * scale
    obs = _eval_decoded(self._system, self._positions, box, temp_k=100.0)
    self.assertGreater(obs["pressure"] * expected_sign, 0.05)

  def test_graphene_shear_produces_nonzero_shear_stress(self):
    box = self._eq_box.at[0, 1].set(0.05 * self._eq_box[1, 1])
    obs = _eval_decoded(self._system, self._positions, box, temp_k=100.0)
    self.assertGreater(abs(obs["shear_stress"]), 0.05)
    self.assertAlmostEqual(obs["box_shear_tilt"], 0.05, places=5)

  def test_stress_temp_and_coordination_in_sheared_box(self):
    spec = dataclasses.replace(
        jaxmd_physics.get_domain_spec("carbon"), num_atoms=4
    )
    system = jaxmd_physics.build_tersoff_system("carbon", spec=spec)
    box = np.array([[9.3, 0.27 * 8.1], [0.0, 8.1]], dtype=np.float64)
    cartesian = np.array(
        [[2.0, 2.0], [3.42, 2.05], [1.25, 3.23], [0.35, 7.65]], dtype=np.float64
    )
    positions = jnp.array(
        (np.linalg.inv(box) @ cartesian.T).T % 1.0, jnp.float32
    )
    momentum = np.random.default_rng(9).normal(0.0, 0.25, size=(4, 2))
    momentum -= np.mean(momentum, axis=0, keepdims=True)
    obs = _eval_decoded(
        system, positions, box, temp_k=1250.0, momentum=momentum
    )
    stress = _finite_difference_stress(system, positions, box, momentum)
    dof = (spec.num_atoms - 1) * spec.dimension
    kt_scale = _KELVIN_PER_KILOKELVIN * system.kb_ev_per_k
    temp = float(np.sum(momentum**2)) / (system.mass * dof * kt_scale)
    density = spec.num_atoms / float(np.linalg.det(box))
    pressure = float(np.trace(stress) / 2.0)
    aspect = math.log(9.3 / 8.1)
    self.assertAlmostEqual(obs["temp_instantaneous"], temp, places=5)
    self.assertAlmostEqual(obs["temp_target"], 1.25, places=6)
    self.assertAlmostEqual(obs["number_density"], density, places=6)
    self.assertAlmostEqual(obs["pressure"], pressure, places=3)
    self.assertAlmostEqual(obs["shear_stress"], stress[0, 1], places=3)
    self.assertAlmostEqual(obs["box_aspect_ratio"], aspect, places=6)
    self.assertAlmostEqual(obs["box_shear_tilt"], 0.27, places=6)
    self.assertAlmostEqual(obs["mean_coordination"], 1.0, places=5)
    self.assertAlmostEqual(obs["std_coordination"], math.sqrt(0.5), places=5)


if __name__ == "__main__":
  absltest.main()
