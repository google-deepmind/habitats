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

import dataclasses
import math

from absl.testing import absltest
from absl.testing import parameterized
from habitats.environment import jaxmd_physics
import jax
import jax.numpy as jnp
import numpy as np

_GRAPHENE_BOND = 1.46060096
_GRAPHENE_ENERGY_EV = -7.3932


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


class JAXMDPhysicsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="too_few_atoms", error="num_atoms", num_atoms=1),
      dict(testcase_name="one_dim", error="dimension", dimension=1),
      dict(testcase_name="zero_mass", error="mass_amu", mass_amu=0.0),
      dict(testcase_name="cutoff", error="bond_cutoff", bond_cutoff=-1.0),
      dict(testcase_name="zero_density", error="density", init_density=0.0),
  )
  def test_invalid_domain_spec_raises(
      self,
      error: str,
      num_atoms: int = 4,
      dimension: int = 2,
      mass_amu: float = 12.011,
      bond_cutoff: float = 1.85,
      init_density: float = 0.30,
  ):
    with self.assertRaisesRegex(ValueError, error):
      jaxmd_physics.MaterialDomainSpec(
          num_atoms, dimension, mass_amu, bond_cutoff, init_density
      )

  def test_domain_spec_validation_and_box_clamping(self):
    carbon = jaxmd_physics.get_domain_spec("Carbon")
    self.assertEqual(carbon.num_atoms, 64)
    self.assertEqual(carbon.action_size, 4)
    spec_3d = dataclasses.replace(carbon, num_atoms=8, dimension=3)
    self.assertEqual(spec_3d.action_size, 7)
    with self.assertRaisesRegex(ValueError, "Unknown domain"):
      jaxmd_physics.get_domain_spec("unobtainium")
    with self.assertRaisesRegex(ValueError, "Unknown domain"):
      jaxmd_physics.build_tersoff_system("silicon", spec=spec_3d)
    for atoms, density, expected in (
        (4, 10.0, jaxmd_physics.MIN_BOX_LEN),
        (64, 0.01, jaxmd_physics.MAX_BOX_LEN),
    ):
      spec = dataclasses.replace(carbon, num_atoms=atoms, init_density=density)
      box = jaxmd_physics.build_tersoff_system("carbon", spec).init_box
      self.assertEqual(float(box[0, 0]), expected)

  def test_graphene_equilibrium_energy_zero_forces_and_force_clipping(self):
    system = jaxmd_physics.build_tersoff_system("carbon")
    positions, box = _graphene_supercell()
    mean_energy = float(system.energy_fn(positions, box=box)) / len(positions)
    forces = np.asarray(system.force_fn(positions, box=box))
    self.assertAlmostEqual(mean_energy, _GRAPHENE_ENERGY_EV, places=3)
    np.testing.assert_allclose(forces, np.zeros_like(forces), atol=1e-4)
    overlap = jnp.array([[0.5, 0.5], [0.51, 0.5]], dtype=jnp.float32)
    clipped = np.asarray(system.force_fn(overlap, box=jnp.eye(2) * 10.0))
    max_force = float(np.max(np.linalg.norm(clipped, axis=-1)))
    self.assertLessEqual(max_force, 1000.1)

  def test_langevin_step_and_pipeline_state_run_under_jit(self):
    spec = dataclasses.replace(
        jaxmd_physics.get_domain_spec("carbon"), num_atoms=4
    )
    system = jaxmd_physics.build_tersoff_system("carbon", spec)
    positions = jnp.array(
        [[0.2, 0.2], [0.2, 0.7], [0.7, 0.2], [0.7, 0.7]], jnp.float32
    )
    box = jnp.asarray(system.init_box, dtype=jnp.float32)
    temp_k = jnp.asarray(jaxmd_physics.TEMP_INIT_K, dtype=jnp.float32)
    key = jax.random.PRNGKey(4)
    mass = jnp.float32(system.mass)
    kt = temp_k * system.kb_ev_per_k
    sim = system.sim_init_fn(key, positions, mass=mass, kT=kt, box=box)
    pipeline = jaxmd_physics.JAXMDPipelineState(sim, box, temp_k)

    def step_pipeline(
        state: jaxmd_physics.JAXMDPipelineState,
    ) -> jaxmd_physics.JAXMDPipelineState:
      step_kt = state.temp_kelvin * system.kb_ev_per_k
      next_sim = system.sim_apply_fn(state.sim_state, kT=step_kt, box=state.box)
      return dataclasses.replace(state, sim_state=next_sim)

    next_sim = jax.jit(step_pipeline)(pipeline).sim_state
    self.assertTrue(bool(jnp.all(jnp.isfinite(next_sim.position))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(next_sim.force))))
    self.assertFalse(bool(jnp.allclose(next_sim.position, positions)))
    com = np.mean(np.asarray(next_sim.momentum), axis=0)
    np.testing.assert_allclose(com, 0.0, atol=1e-5)


if __name__ == "__main__":
  absltest.main()
