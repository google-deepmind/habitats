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

"""Tests for the training interface."""

import dataclasses


from absl.testing import absltest
from habitats.training import training_interface


class TrainingInterfaceTest(absltest.TestCase):

  def test_training_statistics_serialization(self):
    stats = training_interface.TrainingStatistics(
        num_episodes=10,
        avg_reward=0.5,
        avg_episode_length=100,
    )
    stats_dict = dataclasses.asdict(stats)
    reloaded = training_interface.TrainingStatistics.from_dict(stats_dict)
    self.assertEqual(stats, reloaded)

  def test_training_statistics_deserialization_with_missing_fields(self):
    stats_dict = {}
    reloaded = training_interface.TrainingStatistics.from_dict(stats_dict)
    self.assertEqual(reloaded, training_interface.TrainingStatistics.empty())

  def test_training_statistics_deserialization_with_null_fields(self):
    stats_dict = {
        "num_episodes": None,
        "avg_reward": None,
        "avg_episode_length": None,
    }
    reloaded = training_interface.TrainingStatistics.from_dict(stats_dict)
    self.assertEqual(reloaded, training_interface.TrainingStatistics.empty())

  def test_training_output_deserialization_with_random_fields(self):
    stats = training_interface.TrainingStatistics(
        num_episodes=10,
        avg_reward=0.5,
        avg_episode_length=100,
    )
    stats_dict = dataclasses.asdict(stats)
    stats_dict["random_field"] = 1
    stats_dict["random_field2"] = "random_value"
    reloaded = training_interface.TrainingStatistics.from_dict(stats_dict)
    self.assertEqual(reloaded, stats)

if __name__ == "__main__":
  absltest.main()
