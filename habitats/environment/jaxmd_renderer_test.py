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

from absl.testing import absltest
from absl.testing import parameterized
from habitats.environment import jaxmd_renderer
import numpy as np
from numpy import typing as npt


class JAXMDRendererTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="zero_height", height=0, error="positive"),
      dict(testcase_name="neg_width", width=-4, error="positive"),
      dict(testcase_name="zero_cutoff", bond_cutoff=0.0, error="bond_cutoff"),
      dict(testcase_name="nan_cutoff", bond_cutoff=np.nan, error="bond_cutoff"),
      dict(testcase_name="bad_box", box=np.ones((2, 3)), error="square"),
      dict(testcase_name="box_1d", positions=[[0]], box=[[10]], error=">= 2"),
      dict(testcase_name="inf_box", box=[[np.inf, 0], [0, 10]], error="finite"),
      dict(testcase_name="bad_pos", positions=np.zeros((2, 3)), error="shape"),
      dict(testcase_name="nan_pos", positions=[[np.nan, 0.5]], error="finite"),
  )
  def test_invalid_inputs_raise_value_error(
      self,
      error: str,
      positions: npt.ArrayLike | None = None,
      box: npt.ArrayLike | None = None,
      bond_cutoff: float = 1.85,
      height: int = 64,
      width: int = 64,
  ):
    valid_pos = np.zeros((2, 2), np.float32) if positions is None else positions
    valid_box = np.eye(2, dtype=np.float32) * 10.0 if box is None else box
    with self.assertRaisesRegex(ValueError, error):
      jaxmd_renderer.render_atomic_snapshot(
          valid_pos, valid_box, bond_cutoff, height=height, width=width
      )

  def test_empty_cell_draws_background_and_box_edges(self):
    empty = np.empty((0, 2), dtype=np.float32)
    box = np.eye(2, dtype=np.float32) * 10.0
    frame = jaxmd_renderer.render_atomic_snapshot(empty, box, 1.85, 64, 80)
    self.assertEqual(frame.shape, (64, 80, 3))
    self.assertEqual(frame.dtype, np.uint8)
    self.assertLen(np.unique(frame.reshape(-1, 3), axis=0), 2)

  def test_draws_bonds_and_all_coordination_color_tiers(self):
    box = np.eye(2, dtype=np.float32) * 16.0
    # Clusters with 4-, 3-, 2-, and 1-neighbor atoms well separated in 16x16 A.
    star = [(4.0, 4.0), (5.4, 4.0), (2.6, 4.0), (4.0, 5.4), (4.0, 2.6)]
    branch = [(12.0, 4.0), (13.4, 4.0), (11.3, 5.21), (11.3, 2.79)]
    chain = [(4.0, 12.0), (5.4, 12.0), (6.8, 12.0)]
    positions = np.array(star + branch + chain, dtype=np.float32) / 16.0
    frame = jaxmd_renderer.render_atomic_snapshot(
        positions, box, 1.85, 120, 120
    )
    self.assertLen(np.unique(frame.reshape(-1, 3), axis=0), 7)

  def test_periodic_boundary_bond_splits_into_half_stubs(self):
    box = np.eye(2, dtype=np.float32) * 10.0
    positions = np.array([[0.05, 0.5], [0.95, 0.5]], dtype=np.float32)
    frame = jaxmd_renderer.render_atomic_snapshot(positions, box, 1.85, 80, 80)
    np.testing.assert_array_equal(frame[40, 40], frame[0, 0])
    # All 4 palette colors present: background, box edge, bond half-stub, atom.
    self.assertLen(np.unique(frame.reshape(-1, 3), axis=0), 4)

  @parameterized.named_parameters(
      dict(
          testcase_name="sheared_2d",
          positions=[[0.2, 0.3], [0.32, 0.35]],
          box=[[10.0, 2.5], [0.0, 10.0]],
      ),
      dict(
          testcase_name="sheared_3d_z_wrap",
          positions=[[0.2, 0.5, 0.05], [0.38, 0.5, 0.95]],
          box=[[10.0, 0.0, 4.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
      ),
  )
  def test_renders_sheared_and_higher_dimensional_cells(
      self, positions: npt.ArrayLike, box: npt.ArrayLike
  ):
    frame = jaxmd_renderer.render_atomic_snapshot(positions, box, 1.85, 64, 80)
    self.assertEqual(frame.shape, (64, 80, 3))
    self.assertEqual(frame.dtype, np.uint8)
    self.assertLen(np.unique(frame.reshape(-1, 3), axis=0), 4)


if __name__ == "__main__":
  absltest.main()
