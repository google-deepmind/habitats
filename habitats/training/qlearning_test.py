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

"""Tests for QLearningInterface and MetaPolicy training/evolution loading."""

import dataclasses
import os
from typing import Any, override

from absl.testing import absltest
import dm_env
from dm_env import specs
from habitats.policy import policy as policy_lib
from habitats.policy import tabular
from habitats.training import qlearning
from habitats.training import training_interface
import numpy as np


class _TwoStageRoutingEnv(dm_env.Environment):
  """Two-state discrete environment with 4 primitive actions.

  - State 0: primitive action 1 gives reward +1.0 and transitions to State 1;
    any other action gives -1.0 and transitions to State 1.
  - State 1: primitive action 3 gives reward +1.0 and terminates;
    any other action gives -1.0 and terminates.
  """

  def __init__(self):
    self._state = 0

  @override
  def reset(self) -> dm_env.TimeStep:
    self._state = 0
    return dm_env.restart(np.int64(self._state))

  @override
  def step(self, action: Any) -> dm_env.TimeStep:
    act = int(action)
    if self._state == 0:
      reward = 1.0 if act == 1 else -1.0
      self._state = 1
      return dm_env.transition(reward=reward, observation=np.int64(self._state))
    reward = 1.0 if act == 3 else -1.0
    return dm_env.termination(reward=reward, observation=np.int64(self._state))

  @override
  def observation_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=2, dtype=np.int64)

  @override
  def action_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=4, dtype=np.int64)


class _IllegalActionCountingEnv(dm_env.Environment):
  """Single-state, two-step environment in which action 0 is always illegal.

  A legal action gives +1.0 and the illegal one gives -1.0; neither changes the
  state. The environment counts the illegal actions it was stepped with.
  """

  def __init__(self):
    self._steps = 0
    self.num_illegal_actions = 0

  def legal_actions(self) -> np.ndarray:
    return np.array([False, True, True, True])

  @override
  def reset(self) -> dm_env.TimeStep:
    self._steps = 0
    return dm_env.restart(np.int64(0))

  @override
  def step(self, action: Any) -> dm_env.TimeStep:
    self._steps += 1
    is_illegal = int(action) == 0
    self.num_illegal_actions += is_illegal
    reward = -1.0 if is_illegal else 1.0
    if self._steps >= 2:
      return dm_env.termination(reward=reward, observation=np.int64(0))
    return dm_env.transition(reward=reward, observation=np.int64(0))

  @override
  def observation_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=2, dtype=np.int64)

  @override
  def action_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=4, dtype=np.int64)


class _IllegalBootstrapEnv(dm_env.Environment):
  """Two-state chain in which only one action is legal in each state.

  - State 0: only action 0 is legal; it moves to state 1 with reward 0.0. Any
    other action gives -1.0 and stays in state 0.
  - State 1: only action 1 is legal; it terminates with reward 0.0. Any other
    action gives -1.0 and stays in state 1.
  """

  def __init__(self):
    self._state = 0

  def legal_actions(self) -> np.ndarray:
    return np.arange(2) == self._state

  @override
  def reset(self) -> dm_env.TimeStep:
    self._state = 0
    return dm_env.restart(np.int64(0))

  @override
  def step(self, action: Any) -> dm_env.TimeStep:
    if int(action) != self._state:
      return dm_env.transition(reward=-1.0, observation=np.int64(self._state))
    if self._state == 0:
      self._state = 1
      return dm_env.transition(reward=0.0, observation=np.int64(1))
    return dm_env.termination(reward=0.0, observation=np.int64(1))

  @override
  def observation_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=2, dtype=np.int64)

  @override
  def action_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=2, dtype=np.int64)


class _RecordingEnv(dm_env.Environment):
  """Single-state environment that never terminates and records its actions."""

  def __init__(self):
    self.actions: list[int] = []

  @override
  def reset(self) -> dm_env.TimeStep:
    return dm_env.restart(np.int64(0))

  @override
  def step(self, action: Any) -> dm_env.TimeStep:
    self.actions.append(int(action))
    return dm_env.transition(reward=0.0, observation=np.int64(0))

  @override
  def observation_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=2, dtype=np.int64)

  @override
  def action_spec(self) -> specs.DiscreteArray:
    return specs.DiscreteArray(num_values=4, dtype=np.int64)


class QLearningInterfaceTest(absltest.TestCase):

  def test_unmasked_training_takes_illegal_actions(self):
    env = _IllegalActionCountingEnv()
    interface = qlearning.QLearningInterface(
        training_interface.TrainingInterfaceConfig(
            num_episodes=50,
            max_steps=5,
            num_eval_episodes=1,
            log_every=1000,
            mask_illegal_actions=False,
        )
    )
    policy = tabular.TabularPolicy(
        policy_lib.ModelConfig(num_states=2, num_actions=4)
    )

    interface.train(lambda seed, playground: env, policy)

    self.assertGreater(env.num_illegal_actions, 0)

  def test_masked_training_and_evaluation_take_no_illegal_action(self):
    env = _IllegalActionCountingEnv()
    interface = qlearning.QLearningInterface(
        training_interface.TrainingInterfaceConfig(
            num_episodes=50,
            max_steps=5,
            num_eval_episodes=5,
            log_every=10,
        )
    )
    policy = tabular.TabularPolicy(
        policy_lib.ModelConfig(num_states=2, num_actions=4)
    )
    env_factory = lambda seed, playground: env

    output = interface.train(env_factory, policy)
    eval_output = interface.evaluate(env_factory, policy)
    random_eval_output = interface.evaluate(
        env_factory, policy, is_random_policy=True
    )

    self.assertEqual(env.num_illegal_actions, 0)
    # Every step is legal, so every two-step episode returns +2.0.
    np.testing.assert_array_equal(output.episode_rewards, [2.0] * 50)
    np.testing.assert_array_equal(eval_output.episode_rewards, [2.0] * 5)
    np.testing.assert_array_equal(random_eval_output.episode_rewards, [2.0] * 5)
    # The illegal action was never tried, so its value is untouched.
    self.assertEqual(policy.q_table[0, 0], 0.0)

  def test_masked_training_bootstraps_from_legal_actions_only(self):
    config = training_interface.TrainingInterfaceConfig(
        num_episodes=1,
        max_steps=10,
        num_eval_episodes=1,
        max_eval_steps=1,
        learning_rate=1.0,
        discount_factor=1.0,
        epsilon_start=0.0,
        epsilon_min=0.0,
    )
    q_values = {}
    for mask_illegal_actions in (False, True):
      policy = tabular.TabularPolicy(
          policy_lib.ModelConfig(num_states=2, num_actions=2)
      )
      # The illegal action of state 1 looks very valuable.
      policy.q_table[1, 0] = 100.0
      # Make the legal action of state 0 the greedy one.
      policy.q_table[0, 1] = -1.0
      interface = qlearning.QLearningInterface(
          dataclasses.replace(config, mask_illegal_actions=mask_illegal_actions)
      )
      interface.train(lambda seed, playground: _IllegalBootstrapEnv(), policy)
      q_values[mask_illegal_actions] = policy.q_table[0, 0]

    # Unmasked, state 0 inherits the value of the illegal action of state 1.
    self.assertEqual(q_values[False], 100.0)
    self.assertEqual(q_values[True], 0.0)

  def test_exploration_fraction_sets_epsilon_schedule(self):
    interface = qlearning.QLearningInterface(
        training_interface.TrainingInterfaceConfig(
            num_episodes=100,
            exploration_fraction=0.5,
            epsilon_min=0.01,
            max_steps=5,
            num_eval_episodes=1,
            log_every=1000,
        )
    )
    policy = tabular.TabularPolicy(
        policy_lib.ModelConfig(num_states=2, num_actions=4)
    )
    env_factory = lambda seed, playground: _TwoStageRoutingEnv()

    output = interface.train(env_factory, policy)

    # Epsilon reaches its minimum after half of the episodes and stays there.
    np.testing.assert_allclose(output.epsilons[49], 0.01)
    self.assertEqual(output.epsilons[-1], 0.01)

  def test_evaluate_stops_after_max_eval_steps(self):
    interface = qlearning.QLearningInterface(
        training_interface.TrainingInterfaceConfig(
            num_eval_episodes=2, max_eval_steps=1
        )
    )
    policy = tabular.TabularPolicy(
        policy_lib.ModelConfig(num_states=2, num_actions=4)
    )
    env_factory = lambda seed, playground: _TwoStageRoutingEnv()

    output = interface.evaluate(env_factory, policy)

    np.testing.assert_array_equal(output.episode_lengths, [1, 1])


class QLearningMetaPolicyTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path
    self.sub_model_config = policy_lib.ModelConfig(num_states=2, num_actions=4)
    sub_paths = []
    for idx, action_idx in enumerate([1, 3]):
      sub_policy = tabular.TabularPolicy(self.sub_model_config)
      sub_policy.q_table[:, action_idx] = 5.0
      sub_path = os.path.join(self.temp_dir, f"sub_{idx}")
      sub_policy.save(sub_path)
      sub_paths.append(sub_path)
    self.meta_config = (
        policy_lib.MetaModelConfig(policy_config=self.sub_model_config)
        .with_sub_policy_paths(sub_paths)
        .apply_environment_spec(
            observations=specs.DiscreteArray(num_values=2, dtype=np.int64),
            actions=specs.DiscreteArray(num_values=4, dtype=np.int64),
        )
    )

  def test_meta_policy_env_wrapper_spec_and_stepping(self):
    base_env = _TwoStageRoutingEnv()
    meta_policy = tabular.TabularMetaPolicy(self.meta_config)
    # Sub-policy 0 always picks primitive action 1; sub-policy 1 picks 3.
    meta_policy.policies[0].q_table[:, 1] = 10.0
    meta_policy.policies[1].q_table[:, 3] = 10.0

    wrapped = meta_policy.wrap_env(base_env)
    self.assertIsInstance(wrapped, policy_lib.MetaPolicyEnvWrapper)
    self.assertIs(meta_policy.trainable_policy, meta_policy.router)
    self.assertEqual(wrapped.observation_spec().num_values, 2)
    self.assertEqual(wrapped.action_spec().num_values, 2)

    ts0 = wrapped.reset()
    self.assertEqual(int(ts0.observation), 0)
    # Choose sub-policy 0 at state 0 -> primitive action 1 -> reward +1.0
    ts1 = wrapped.step(0)
    self.assertEqual(float(ts1.reward), 1.0)
    self.assertEqual(int(ts1.observation), 1)
    # Choose sub-policy 1 at state 1 -> primitive action 3 -> reward +1.0
    ts2 = wrapped.step(1)
    self.assertEqual(float(ts2.reward), 1.0)
    self.assertTrue(ts2.last())
    wrapped.close()

  def test_train_and_evaluate_tabular_meta_policy(self):
    meta_policy = tabular.TabularMetaPolicy(self.meta_config)
    # Sub-policy 0 is specialist for state 0 (action 1)
    meta_policy.policies[0].q_table[:, 1] = 5.0
    # Sub-policy 1 is specialist for state 1 (action 3)
    meta_policy.policies[1].q_table[:, 3] = 5.0

    sub0_before = meta_policy.policies[0].q_table.copy()
    sub1_before = meta_policy.policies[1].q_table.copy()

    ckpt_path = os.path.join(self.temp_dir, "meta_ckpt")
    interface = qlearning.QLearningInterface(
        training_interface.TrainingInterfaceConfig(
            checkpoint_path=ckpt_path,
            num_episodes=150,
            num_eval_episodes=10,
            max_steps=5,
            learning_rate=0.2,
            epsilon_start=0.5,
            epsilon_min=0.05,
            epsilon_decay=0.98,
            log_every=1000,
        )
    )

    env_factory = lambda seed, playground: _TwoStageRoutingEnv()
    train_out = interface.train(env_factory, meta_policy)
    self.assertLen(train_out.episode_rewards, 150)

    # Sub-policy Q-tables must remain frozen during meta-policy training
    np.testing.assert_array_equal(meta_policy.policies[0].q_table, sub0_before)
    np.testing.assert_array_equal(meta_policy.policies[1].q_table, sub1_before)

    # Router should have learned state 0 -> sub-policy 0, state 1 -> sub-policy 1
    self.assertEqual(meta_policy.get_meta_action(0, exploit=True), 0)
    self.assertEqual(meta_policy.get_meta_action(1, exploit=True), 1)

    eval_out = interface.evaluate(
        env_factory, meta_policy, is_random_policy=False
    )
    self.assertAlmostEqual(eval_out.mean_reward, 2.0)

    # Random baseline evaluation must sample over all 4 primitive env actions
    random_eval_out = interface.evaluate(
        env_factory, meta_policy, is_random_policy=True
    )
    self.assertLen(random_eval_out.episode_rewards, 10)

    # Verify saved meta-policy checkpoint roundtrip
    restored_meta = tabular.TabularMetaPolicy(self.meta_config)
    restored_meta.load(ckpt_path)
    np.testing.assert_array_almost_equal(
        restored_meta.q_table, meta_policy.q_table
    )
    np.testing.assert_array_equal(
        restored_meta.policies[0].q_table, sub0_before
    )
    np.testing.assert_array_equal(
        restored_meta.policies[1].q_table, sub1_before
    )

  def test_masked_meta_policy_training_takes_no_illegal_action(self):
    # Both sub-policies prefer action 0, which the environment rejects.
    sub_paths = []
    for idx, fallback_action in enumerate([1, 3]):
      sub_policy = tabular.TabularPolicy(self.sub_model_config)
      sub_policy.q_table[:, 0] = 10.0
      sub_policy.q_table[:, fallback_action] = 5.0
      sub_path = os.path.join(self.temp_dir, f"illegal_sub_{idx}")
      sub_policy.save(sub_path)
      sub_paths.append(sub_path)
    meta_config = self.meta_config.with_sub_policy_paths(sub_paths)
    env_factory = lambda seed, playground: env

    illegal_action_counts = {}
    for mask_illegal_actions in (False, True):
      env = _IllegalActionCountingEnv()
      interface = qlearning.QLearningInterface(
          training_interface.TrainingInterfaceConfig(
              num_episodes=20,
              max_steps=5,
              num_eval_episodes=5,
              log_every=10,
              mask_illegal_actions=mask_illegal_actions,
          )
      )
      meta_policy = tabular.TabularMetaPolicy(meta_config)
      interface.train(env_factory, meta_policy)
      interface.evaluate(env_factory, meta_policy)
      illegal_action_counts[mask_illegal_actions] = env.num_illegal_actions

    # Unmasked, every step takes the sub-policies' illegal favorite: 20 training
    # episodes, 3 in-training evaluations and 1 final evaluation of 5 episodes.
    self.assertEqual(illegal_action_counts[False], 2 * (20 + 4 * 5))
    self.assertEqual(illegal_action_counts[True], 0)


class QLearningSharedSubPoliciesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    np.random.seed(0)
    temp_dir = self.create_tempdir().full_path
    sub_model_config = policy_lib.ModelConfig(num_states=2, num_actions=4)
    sub_paths = []
    # Sub-policies 0 and 1 always pick primitive action 1; sub-policy 2 picks 3.
    for idx, action_idx in enumerate([1, 1, 3]):
      sub_policy = tabular.TabularPolicy(sub_model_config)
      sub_policy.q_table[:, action_idx] = 5.0
      sub_path = os.path.join(temp_dir, f"sub_{idx}")
      sub_policy.save(sub_path)
      sub_paths.append(sub_path)
    self.meta_config = (
        policy_lib.MetaModelConfig(policy_config=sub_model_config)
        .with_sub_policy_paths(sub_paths)
        .apply_environment_spec(
            observations=specs.DiscreteArray(num_values=2, dtype=np.int64),
            actions=specs.DiscreteArray(num_values=4, dtype=np.int64),
        )
    )
    # Always explores; with these rates a visited value equals the last reward.
    self.config = training_interface.TrainingInterfaceConfig(
        num_episodes=1,
        max_steps=3000,
        num_eval_episodes=1,
        max_eval_steps=1,
        epsilon_start=1.0,
        epsilon_min=1.0,
        learning_rate=1.0,
        discount_factor=0.0,
    )

  def _explored_action_frequencies(
      self, share_equivalent_sub_policies: bool
  ) -> np.ndarray:
    """Returns how often exploration took each primitive action."""
    envs = []

    def env_factory(seed: int, playground: bool) -> _RecordingEnv:
      del seed, playground
      envs.append(_RecordingEnv())
      return envs[-1]

    interface = qlearning.QLearningInterface(
        dataclasses.replace(
            self.config,
            share_equivalent_sub_policies=share_equivalent_sub_policies,
        )
    )
    interface.train(env_factory, tabular.TabularMetaPolicy(self.meta_config))
    # The first environment created is the one trained on.
    return np.bincount(envs[0].actions, minlength=4) / len(envs[0].actions)

  def test_exploration_is_uniform_over_sub_policies_by_default(self):
    frequencies = self._explored_action_frequencies(False)

    # Two of the three sub-policies pick action 1.
    np.testing.assert_allclose(frequencies, [0, 2 / 3, 0, 1 / 3], atol=0.05)

  def test_shared_exploration_is_uniform_over_primitive_actions(self):
    frequencies = self._explored_action_frequencies(True)

    np.testing.assert_allclose(frequencies, [0, 0.5, 0, 0.5], atol=0.05)

  def test_update_changes_only_the_chosen_sub_policy_by_default(self):
    meta_policy = tabular.TabularMetaPolicy(self.meta_config)
    interface = qlearning.QLearningInterface(self.config)

    interface.train(lambda seed, playground: _TwoStageRoutingEnv(), meta_policy)

    # One step was taken in each state, so one value changed in each state.
    np.testing.assert_array_equal(
        np.count_nonzero(meta_policy.q_table, axis=1), [1, 1]
    )

  def test_shared_update_changes_all_equivalent_sub_policies(self):
    meta_policy = tabular.TabularMetaPolicy(self.meta_config)
    interface = qlearning.QLearningInterface(
        dataclasses.replace(
            self.config, num_episodes=1, share_equivalent_sub_policies=True
        )
    )
    env_factory = lambda seed, playground: _TwoStageRoutingEnv()

    interface.train(env_factory, meta_policy)
    q_table_after_one_episode = meta_policy.q_table.copy()
    interface = qlearning.QLearningInterface(
        dataclasses.replace(
            self.config, num_episodes=30, share_equivalent_sub_policies=True
        )
    )
    interface.train(env_factory, meta_policy)

    # After one step per state, sub-policies 0 and 1 changed together or not at
    # all: either they were chosen (2 values changed) or sub-policy 2 was (1).
    np.testing.assert_array_equal(
        q_table_after_one_episode[:, 0], q_table_after_one_episode[:, 1]
    )
    for state in range(2):
      num_changed = np.count_nonzero(q_table_after_one_episode[state])
      chose_shared = q_table_after_one_episode[state, 0] != 0.0
      self.assertEqual(num_changed, 2 if chose_shared else 1)
    # Action 1 is rewarded in state 0 and action 3 in state 1.
    np.testing.assert_array_equal(
        meta_policy.q_table, [[1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
    )

  def test_sharing_leaves_policy_without_sub_policies_unchanged(self):
    config = training_interface.TrainingInterfaceConfig(
        num_episodes=50, max_steps=5, num_eval_episodes=1, log_every=1000
    )
    q_tables = {}
    for share_equivalent_sub_policies in (False, True):
      np.random.seed(0)
      policy = tabular.TabularPolicy(
          policy_lib.ModelConfig(num_states=2, num_actions=4)
      )
      interface = qlearning.QLearningInterface(
          dataclasses.replace(
              config,
              share_equivalent_sub_policies=share_equivalent_sub_policies,
          )
      )
      interface.train(lambda seed, playground: _TwoStageRoutingEnv(), policy)
      q_tables[share_equivalent_sub_policies] = policy.q_table

    self.assertGreater(np.count_nonzero(q_tables[False]), 0)
    np.testing.assert_array_equal(q_tables[True], q_tables[False])


if __name__ == "__main__":
  absltest.main()
