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

import math

from absl.testing import absltest
from brax.envs.wrappers import training as brax_training
from dm_env import specs
from habitats.environment import jaxmd_brax_env
from habitats.environment import jaxmd_controls
from habitats.environment import jaxmd_observables
from habitats.environment import jaxmd_physics
import jax
import jax.numpy as jnp
import numpy as np

_SMALL_CARBON_SPEC = jaxmd_physics.MaterialDomainSpec(
    num_atoms=16,
    dimension=2,
    mass_amu=12.011,
    bond_cutoff_angstrom=1.85,
    init_density=0.30,
)


class JAXMDBraxEnvTest(absltest.TestCase):

  def test_specs_backend_and_invalid_substeps(self):
    env = jaxmd_brax_env.JAXMDBraxEnv(domain_name="carbon", md_substeps=1)
    self.assertEqual(env.backend, "jax_md")
    self.assertEqual(env.observation_size, 10)
    self.assertEqual(env.action_size, 4)
    self.assertIsInstance(env.observation_spec(), specs.BoundedArray)
    self.assertIsInstance(env.action_spec(), specs.BoundedArray)
    self.assertEqual(env.observation_spec().shape, (10,))
    self.assertEqual(env.action_spec().shape, (4,))
    with self.assertRaisesRegex(ValueError, "md_substeps must be positive"):
      jaxmd_brax_env.JAXMDBraxEnv(md_substeps=0)

  def test_actions_update_descriptors_and_custom_bounds_clamp_reset(self):
    env = jaxmd_brax_env.JAXMDBraxEnv(spec=_SMALL_CARBON_SPEC, md_substeps=5)
    jit_step = jax.jit(env.step)
    state = env.reset(jax.random.PRNGKey(1))
    state = jit_step(state, jnp.array([10.0, 5.0, -5.0, 8.0], jnp.float32))
    self.assertTrue(bool(jnp.all(jnp.isfinite(state.obs))))
    step1 = jaxmd_observables.decode_observation(np.asarray(state.obs))
    self.assertAlmostEqual(step1["temp_target"], 1.25, places=4)
    self.assertAlmostEqual(step1["box_shear_tilt"], 0.02, places=4)
    self.assertAlmostEqual(
        step1["box_aspect_ratio"], math.log(1.02 / 0.98), places=4
    )
    custom = jaxmd_controls.ControlBounds(
        min_temp_k=200.0,
        max_temp_k=600.0,
        min_box_length=6.0,
        max_box_length=7.0,
    )
    bounded_env = jaxmd_brax_env.JAXMDBraxEnv(
        spec=_SMALL_CARBON_SPEC, md_substeps=1, control_bounds=custom
    )
    reset_obs = jaxmd_observables.decode_observation(
        np.asarray(bounded_env.reset(jax.random.PRNGKey(2)).obs)
    )
    self.assertAlmostEqual(reset_obs["temp_target"], 0.6, places=5)
    self.assertAlmostEqual(reset_obs["number_density"], 16.0 / 49.0, places=4)

  def test_render_trajectory_returns_rgb_frames(self):
    env = jaxmd_brax_env.JAXMDBraxEnv(domain_name="carbon", md_substeps=1)
    state0 = env.reset(jax.random.PRNGKey(0))
    state1 = env.step(state0, jnp.array([1.0, 0.5, -0.5, 1.0]))
    self.assertIsInstance(
        state0.pipeline_state, jaxmd_physics.JAXMDPipelineState
    )
    self.assertIsInstance(
        state1.pipeline_state, jaxmd_physics.JAXMDPipelineState
    )
    frames = env.render(
        iter((state0.pipeline_state, state1.pipeline_state)), 64, 80
    )
    self.assertLen(frames, 2)
    for frame in frames:
      self.assertEqual(frame.shape, (64, 80, 3))
      self.assertEqual(frame.dtype, np.uint8)
      self.assertGreater(len(np.unique(frame.reshape(-1, 3), axis=0)), 2)

  def test_langevin_thermostat_equilibrates_and_zeros_com_momentum(self):
    env = jaxmd_brax_env.JAXMDBraxEnv(spec=_SMALL_CARBON_SPEC, md_substeps=50)
    state = env.reset(jax.random.PRNGKey(7))
    jit_step = jax.jit(env.step)
    zero_action = jnp.zeros(4, dtype=jnp.float32)
    temps = []
    for step_idx in range(60):
      state = jit_step(state, zero_action)
      if step_idx >= 20:
        decoded = jaxmd_observables.decode_observation(np.asarray(state.obs))
        temps.append(decoded["temp_instantaneous"])
    self.assertAlmostEqual(float(np.mean(temps)), 1.0, delta=0.12)
    self.assertIsInstance(
        state.pipeline_state, jaxmd_physics.JAXMDPipelineState
    )
    com = np.asarray(jnp.mean(state.pipeline_state.sim_state.momentum, axis=0))
    np.testing.assert_allclose(com, np.zeros(2), atol=1e-4)

  def test_brax_training_wrap_runs_vectorized_batched_steps(self):
    wrapped = brax_training.wrap(
        jaxmd_brax_env.JAXMDBraxEnv(spec=_SMALL_CARBON_SPEC, md_substeps=5),
        episode_length=2,
    )
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(11), 4))
    self.assertEqual(state.obs.shape, (4, 10))
    jit_step = jax.jit(wrapped.step)
    actions = jnp.zeros((4, 4), dtype=jnp.float32)
    for expected_done in (0.0, 1.0, 0.0):
      state = jit_step(state, actions)
      self.assertTrue(bool(jnp.all(jnp.isfinite(state.obs))))
      np.testing.assert_array_equal(
          np.asarray(state.done), np.full((4,), expected_done, dtype=np.float32)
      )


if __name__ == "__main__":
  absltest.main()
