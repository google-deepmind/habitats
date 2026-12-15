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

from collections.abc import Sequence
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from habitats.environment import jaxmd_controls
import jax
import jax.numpy as jnp
import numpy as np


class JAXMDControlsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="zero_min_temp", field="min_temp_k", value=0.0),
      dict(testcase_name="inverted_temp", field="min_temp_k", value=6000.0),
      dict(testcase_name="zero_min_box", field="min_box_length", value=0.0),
      dict(testcase_name="inverted_box", field="min_box_length", value=30.0),
      dict(testcase_name="zero_temp_step", field="max_temp_step_k", value=0.0),
      dict(testcase_name="zero_strain", field="max_strain_rate", value=0.0),
      dict(testcase_name="neg_shear", field="max_shear_tilt", value=-0.1),
  )
  def test_invalid_control_bounds_raises(self, field: str, value: float):
    with self.assertRaisesRegex(ValueError, field):
      dataclasses.replace(
          jaxmd_controls.DEFAULT_CONTROL_BOUNDS, **{field: value}
      )

  @parameterized.named_parameters(
      dict(testcase_name="zero_atoms", num_atoms=0, dim=2, error="num_atoms"),
      dict(testcase_name="one_dim", num_atoms=4, dim=1, error="dimension"),
  )
  def test_sample_initial_positions_unit_cube_invalid_args_raise(
      self, num_atoms: int, dim: int, error: str
  ):
    with self.assertRaisesRegex(ValueError, error):
      jaxmd_controls.sample_initial_positions_unit_cube(
          jax.random.PRNGKey(0), num_atoms, dim
      )

  def test_sample_initial_positions_unit_cube_bounded_and_deterministic(self):
    key = jax.random.PRNGKey(0)
    pos_a = jaxmd_controls.sample_initial_positions_unit_cube(key, 10, 2)
    pos_b = jaxmd_controls.sample_initial_positions_unit_cube(key, 10, 2)
    pos_c = jaxmd_controls.sample_initial_positions_unit_cube(
        jax.random.PRNGKey(1), 10, 2
    )
    self.assertEqual(pos_a.shape, (10, 2))
    self.assertEqual(pos_a.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all((pos_a >= 0.0) & (pos_a < 1.0))))
    np.testing.assert_array_equal(np.asarray(pos_a), np.asarray(pos_b))
    self.assertFalse(bool(jnp.allclose(pos_a, pos_c)))
    # Non-square N=10 rounds up to a 4x4 grid; min periodic sep >= 0.6 / 4.
    coords = np.asarray(pos_a)
    deltas = coords[None, :, :] - coords[:, None, :]
    deltas -= np.round(deltas)
    dists = np.linalg.norm(deltas, axis=-1) + np.eye(10)
    self.assertGreaterEqual(float(np.min(dists)), 0.149)

  @parameterized.named_parameters(
      dict(
          testcase_name="interior_clipped",
          temp=1000.0,
          length=10.0,
          tilt=0.0,
          action=(2.0, 0.5, -1.0, 2.0),
          want_temp=1250.0,
          want_lengths=(10.1, 9.8),
          want_tilt=0.02,
      ),
      dict(
          testcase_name="upper_bound",
          temp=4950.0,
          length=24.9,
          tilt=0.39,
          action=(10.0, 5.0, 5.0, 8.0),
          want_temp=5000.0,
          want_lengths=(25.0, 25.0),
          want_tilt=0.4,
      ),
      dict(
          testcase_name="lower_bound",
          temp=150.0,
          length=6.05,
          tilt=-0.39,
          action=(-10.0, -5.0, -5.0, -8.0),
          want_temp=100.0,
          want_lengths=(6.0, 6.0),
          want_tilt=-0.4,
      ),
  )
  def test_update_temperature_and_box_rates_and_bounds(
      self,
      temp: float,
      length: float,
      tilt: float,
      action: Sequence[float],
      want_temp: float,
      want_lengths: Sequence[float],
      want_tilt: float,
  ):
    box = jnp.array([[length, tilt * length], [0.0, length]], dtype=jnp.float32)
    new_temp, new_box = jaxmd_controls.update_temperature_and_box(
        jnp.float32(temp), box, jnp.array(action, jnp.float32), dimension=2
    )
    want_box = np.array(
        [
            [want_lengths[0], want_tilt * want_lengths[1]],
            [0.0, want_lengths[1]],
        ],
        dtype=np.float32,
    )
    self.assertAlmostEqual(float(new_temp), want_temp, places=4)
    np.testing.assert_allclose(np.asarray(new_box), want_box, atol=1e-4)

  @parameterized.named_parameters(
      dict(testcase_name="dim_1", box_shape=(1, 1), dim=1, error="dimension"),
      dict(testcase_name="bad_box", box_shape=(2, 3), error="box"),
      dict(
          testcase_name="bad_3d",
          box_shape=(3, 3),
          action_shape=(5,),
          dim=3,
          error="action",
      ),
      dict(testcase_name="action_2d", action_shape=(1, 4), error="action"),
  )
  def test_update_temperature_and_box_invalid_shapes_raise(
      self,
      error: str,
      box_shape: tuple[int, ...] = (2, 2),
      action_shape: tuple[int, ...] = (4,),
      dim: int = 2,
  ):
    with self.assertRaisesRegex(ValueError, error):
      jaxmd_controls.update_temperature_and_box(
          jnp.float32(1000.0),
          jnp.ones(box_shape),
          jnp.zeros(action_shape),
          dim,
      )

  def test_update_temperature_and_box_3d_exact_upper_triangular(self):
    box_3d = jnp.eye(3, dtype=jnp.float32) * 10.0
    action_3d = jnp.array([0.5, 1.0, 0.0, -1.0, 1.0, -1.0, 0.5], jnp.float32)
    new_temp, new_box = jax.jit(
        jaxmd_controls.update_temperature_and_box,
        static_argnames=("dimension",),
    )(jnp.float32(1000.0), box_3d, action_3d, dimension=3)
    self.assertAlmostEqual(float(new_temp), 1125.0, places=4)
    expected = np.array(
        [[10.2, 0.2, -0.196], [0.0, 10.0, 0.098], [0.0, 0.0, 9.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(new_box), expected, atol=1e-4)


if __name__ == "__main__":
  absltest.main()
