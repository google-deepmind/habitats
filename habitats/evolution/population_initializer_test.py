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

"""Tests for the population initializer module."""

from absl.testing import absltest

from habitats.config import environment
from habitats.evolution import population_initializer
from habitats.evolution import reward_wrapper


class PopulationInitializerTest(absltest.TestCase):

  def test_default_reward_for_same_reward_compiles(self):
    reward_code = (
        population_initializer.SameRewardInitializer.DEFAULT_REWARD_FUNCTION
    )
    base_env = environment.get(environment.EnvironmentName.TIC_TAC_TOE)(0, True)
    wrapped_env = reward_wrapper.EvolvedRewardWrapper(base_env, reward_code)

    ts0 = wrapped_env.reset()
    ts1 = wrapped_env.step(0)
    self.assertEqual(ts1.reward, 0.0)

    # Call reward_fn directly because EvolvedRewardWrapper.step catches
    # exceptions and falls back to 0.0.
    reward, custom_done = wrapped_env.reward_fn(
        base_env, ts0.observation, 0, ts1.observation, False, {}
    )
    self.assertEqual(reward, 0.0)
    self.assertFalse(custom_done)

    reward_done, custom_done_true = wrapped_env.reward_fn(
        base_env, ts0.observation, 0, ts1.observation, True, {}
    )
    self.assertEqual(reward_done, 0.0)
    self.assertTrue(custom_done_true)


if __name__ == "__main__":
  absltest.main()
