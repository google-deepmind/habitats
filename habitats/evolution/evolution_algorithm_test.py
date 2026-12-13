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

"""Tests for evolution_algorithm."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from habitats.config import training
from habitats.evolution import evolution_algorithm
from habitats.evolution import evolution_algorithm_config
from habitats.evolution import objective_critic
from habitats.evolution import population_initializer
from habitats.evolution import types
from habitats.lib import errors
from habitats.lib import llm_client
from habitats.training import training_interface
from habitats.training import training_pool as training_pool_lib
import numpy as np


def _agent(agent_id: str) -> types.AgentData:
  return types.AgentData(
      id=agent_id,
      reward_code="",
      generation=0,
      generalization_score=0.0,
      training_statistics=training_interface.TrainingStatistics.empty(),
      reasoning="",
      embedding=[],
      path="",
  )


def _failed_agent(agent_id: str, error: str) -> types.AgentData:
  return dataclasses.replace(
      _agent(agent_id),
      training_statistics=training_interface.TrainingStatistics.failure(error),
  )


def _generation(
    agent_ids: list[str],
    failed_agents: dict[str, str],
    gated_out_agents: dict[str, str] | None = None,
) -> types.GenerationData:
  return types.GenerationData(
      generation=0,
      fitness_grid=[],
      random_fitness=[],
      selected_agents=[],
      specialist_quality=0.0,
      behavioral_diversity=0.0,
      agents={agent_id: _agent(agent_id) for agent_id in agent_ids},
      generalization_scores={},
      failed_agents=failed_agents,
      gated_out_agents=gated_out_agents or {},
  )


class ComputeGenerationMetricsTest(absltest.TestCase):

  def test_computes_population_and_fitness_metrics(self):
    gen_data = types.GenerationData(
        generation=3,
        fitness_grid=[[10.0, 2.0], [4.0, 6.0]],
        random_fitness=[1.0, 3.0],
        selected_agents=["agent_0"],
        specialist_quality=0.75,
        behavioral_diversity=0.25,
        agents={"agent_0": _agent("agent_0"), "agent_1": _agent("agent_1")},
        generalization_scores={"agent_0": 0.8, "agent_1": 0.4},
        failed_agents={"agent_2": "TrainingDivergedError: NaN parameters."},
        gated_out_agents={"agent_3": "PreTrainingGate(random): trivial."},
    )

    scalars = evolution_algorithm.compute_generation_metrics(
        gen_data,
        norm_fitness_grid=np.array([[1.0, 0.0], [0.5, 1.0]]),
        norm_random_fitness=np.array([0.0, 0.5]),
        num_trained=3,
    )

    expected = {
        "specialist_quality": 0.75,
        "behavioral_diversity": 0.25,
        "num_agents": 2.0,
        "num_survivors": 1.0,
        "num_trained": 3.0,
        "num_failed": 1.0,
        "num_gated_out": 1.0,
        "survival_rate": 0.5,
        "generalization_mean": 0.6,
        "generalization_max": 0.8,
        "generalization_min": 0.4,
        "specialist_margin_mean": 0.75,
        "specialist_margin_min": 0.5,
        "self_fitness_mean": 8.0,
        "self_fitness_max": 10.0,
        "random_fitness_mean": 2.0,
    }
    self.assertSameElements(scalars.keys(), expected.keys())
    for key, value in expected.items():
      self.assertAlmostEqual(scalars[key], value, msg=key)

  def test_empty_generation(self):
    gen_data = types.GenerationData(
        generation=0,
        fitness_grid=[],
        random_fitness=[],
        selected_agents=[],
        specialist_quality=0.0,
        behavioral_diversity=0.0,
        agents={},
        generalization_scores={},
    )

    scalars = evolution_algorithm.compute_generation_metrics(
        gen_data,
        norm_fitness_grid=np.zeros((0, 0)),
        norm_random_fitness=np.zeros(0),
        num_trained=0,
    )

    self.assertEqual(
        scalars,
        {
            "num_agents": 0.0,
            "num_trained": 0.0,
            "num_failed": 0.0,
            "num_gated_out": 0.0,
        },
    )


class DropFailedAgentsTest(absltest.TestCase):

  def test_drops_failed_agents_and_keeps_order(self):
    agents = {
        "agent_0": _agent("agent_0"),
        "agent_1": _failed_agent("agent_1", "RewardError: Bad reward."),
        "agent_2": _agent("agent_2"),
        "agent_3": _failed_agent("agent_3", "TrainingDivergedError: NaN."),
    }

    trained, failed = evolution_algorithm.drop_failed_agents(
        agents, generation=1
    )

    self.assertEqual(list(trained), ["agent_0", "agent_2"])
    self.assertEqual(
        failed,
        {
            "agent_1": "RewardError: Bad reward.",
            "agent_3": "TrainingDivergedError: NaN.",
        },
    )

  def test_keeps_agents_without_failures(self):
    agents = {"agent_0": _agent("agent_0"), "agent_1": _agent("agent_1")}

    trained, failed = evolution_algorithm.drop_failed_agents(
        agents, generation=1
    )

    self.assertEqual(trained, agents)
    self.assertEmpty(failed)

  def test_raises_if_training_failed_for_every_agent(self):
    agents = {"agent_0": _failed_agent("agent_0", "RewardError: Bad reward.")}

    with self.assertRaisesRegex(
        errors.NoTrainedAgentsError,
        "Training failed for all 1 agents of generation 2",
    ):
      evolution_algorithm.drop_failed_agents(agents, generation=2)


class SelectSurvivorsTest(absltest.TestCase):

  def test_selects_distinct_specialists_that_beat_random(self):
    selected = evolution_algorithm.select_survivors(
        agent_ids=["agent_0", "agent_1"],
        norm_fitness_grid=np.array([[1.0, 0.0], [0.0, 1.0]]),
        norm_random_fitness=np.array([0.0, 0.0]),
    )
    self.assertEqual(selected, ["agent_0", "agent_1"])

  def test_breaks_ties_in_favor_of_incumbent_survivor_preventing_fratricide(
      self,
  ):
    selected = evolution_algorithm.select_survivors(
        agent_ids=["agent_0", "agent_1"],
        norm_fitness_grid=np.array([[1.0, 1.0], [1.0, 1.0]]),
        norm_random_fitness=np.array([0.0, 0.0]),
    )
    self.assertEqual(selected, ["agent_0"])

  def test_rejects_agents_not_strictly_beating_random_with_fallback(self):
    selected = evolution_algorithm.select_survivors(
        agent_ids=["agent_0", "agent_1"],
        norm_fitness_grid=np.array([[1.0, 1.0], [1.0, 1.0]]),
        norm_random_fitness=np.array([1.0, 1.0]),
    )
    self.assertEqual(selected, ["agent_0"])


class NextAgentIndexTest(absltest.TestCase):

  def test_no_generations(self):
    self.assertEqual(evolution_algorithm.next_agent_index([]), 0)

  def test_follows_all_agents(self):
    generations = [
        _generation(["agent_0", "agent_1"], failed_agents={}),
        _generation(["agent_1", "agent_3"], failed_agents={}),
    ]

    self.assertEqual(evolution_algorithm.next_agent_index(generations), 4)

  def test_counts_failed_agents(self):
    generations = [
        _generation(["agent_0", "agent_1"], failed_agents={}),
        _generation(["agent_1"], failed_agents={"agent_2": "RewardError."}),
    ]

    self.assertEqual(evolution_algorithm.next_agent_index(generations), 3)

  def test_counts_gated_out_agents(self):
    generations = [
        _generation(
            ["agent_0"],
            failed_agents={},
            gated_out_agents={"agent_4": "PreTrainingGate(random): trivial."},
        ),
    ]

    self.assertEqual(evolution_algorithm.next_agent_index(generations), 5)


class FilterCandidatesByPreTrainingGateTest(absltest.TestCase):

  def _make_config(self, **overrides):
    return evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
        enable_pre_training_gate=True,
        **overrides,
    )

  def test_rejects_invalid_correlation_threshold_in_config(self):
    with self.assertRaises(ValueError):
      self._make_config(pre_training_gate_max_profile_correlation=0.0)
    with self.assertRaises(ValueError):
      self._make_config(pre_training_gate_max_profile_correlation=1.5)

  def test_rejects_errors_random_and_incumbent_thresholds(self):
    candidates = {
        "cand_err": _agent("cand_err"),
        "cand_trivial": _agent("cand_trivial"),
        "cand_mastered": _agent("cand_mastered"),
        "cand_novel": _agent("cand_novel"),
    }
    pre_eval = training_pool_lib.PreTrainingEvaluation(
        random_scores={
            "cand_trivial": 0.95,
            "cand_mastered": 0.1,
            "cand_novel": 0.1,
        },
        grid_scores={
            ("inc_0", "cand_trivial"): 0.95,
            ("inc_0", "cand_mastered"): 0.85,
            ("inc_0", "cand_novel"): 0.2,
        },
        errors={"cand_err": "RewardCompilationError: syntax error"},
    )
    config = self._make_config(
        pre_training_gate_max_random_score=0.9,
        pre_training_gate_max_incumbent_score=0.8,
    )

    accepted, gated_out = (
        evolution_algorithm.filter_candidates_by_pre_training_gate(
            candidates=candidates,
            pre_eval=pre_eval,
            incumbent_ids=["inc_0"],
            prev_gen=None,
            config=config,
            generation=1,
        )
    )

    self.assertEqual(list(accepted.keys()), ["cand_novel"])
    self.assertSameElements(
        gated_out.keys(), ["cand_err", "cand_trivial", "cand_mastered"]
    )
    self.assertIn("RewardCompilationError", gated_out["cand_err"])
    self.assertIn("PreTrainingGate(random)", gated_out["cand_trivial"])
    self.assertIn("PreTrainingGate(incumbent)", gated_out["cand_mastered"])

  def test_scale_invariant_correlation_gate(self):
    # Surviving incumbent columns across [inc_0, inc_1, random]:
    #   R_0: [10.0, 2.0, 0.0]
    #   R_1: [1.0, 8.0, 0.0]
    prev_gen = types.GenerationData(
        generation=0,
        fitness_grid=[[10.0, 1.0], [2.0, 8.0]],
        random_fitness=[0.0, 0.0],
        selected_agents=["inc_0", "inc_1"],
        specialist_quality=1.0,
        behavioral_diversity=1.0,
        agents={"inc_0": _agent("inc_0"), "inc_1": _agent("inc_1")},
        generalization_scores={"inc_0": 0.5, "inc_1": 0.5},
    )
    candidates = {
        "cand_affine_clone": _agent("cand_affine_clone"),
        "cand_opposite": _agent("cand_opposite"),
        "cand_sparse_zero": _agent("cand_sparse_zero"),
        "cand_orthogonal": _agent("cand_orthogonal"),
    }
    pre_eval = training_pool_lib.PreTrainingEvaluation(
        random_scores={
            # 2.5 * R_0 + 100.0 -> [125.0, 105.0, 100.0], Pearson corr = 1.0
            "cand_affine_clone": 100.0,
            # -1.0 * R_0 -> [-10.0, -2.0, 0.0], Pearson corr = -1.0 (accepted)
            "cand_opposite": 0.0,
            # Sparse novel task where all existing policies score 0 (accepted)
            "cand_sparse_zero": 0.0,
            # Random beats both incumbents -> distinct profile (accepted)
            "cand_orthogonal": 5.0,
        },
        grid_scores={
            ("inc_0", "cand_affine_clone"): 125.0,
            ("inc_1", "cand_affine_clone"): 105.0,
            ("inc_0", "cand_opposite"): -10.0,
            ("inc_1", "cand_opposite"): -2.0,
            ("inc_0", "cand_sparse_zero"): 0.0,
            ("inc_1", "cand_sparse_zero"): 0.0,
            ("inc_0", "cand_orthogonal"): 1.0,
            ("inc_1", "cand_orthogonal"): 1.0,
        },
    )
    config = self._make_config(pre_training_gate_max_profile_correlation=0.95)

    accepted, gated_out = (
        evolution_algorithm.filter_candidates_by_pre_training_gate(
            candidates=candidates,
            pre_eval=pre_eval,
            incumbent_ids=["inc_0", "inc_1"],
            prev_gen=prev_gen,
            config=config,
            generation=1,
        )
    )

    self.assertEqual(
        list(accepted.keys()),
        ["cand_opposite", "cand_sparse_zero", "cand_orthogonal"],
    )
    self.assertEqual(list(gated_out.keys()), ["cand_affine_clone"])
    self.assertIn(
        "PreTrainingGate(correlation)", gated_out["cand_affine_clone"]
    )


class EvolvePopulationTest(absltest.TestCase):

  def test_preserves_survivors_and_assigns_offspring_ids(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
        max_population_size=3,
        max_new_offspring_per_generation=5,
    )
    mock_worker = mock.create_autospec(
        training_pool_lib.TrainingWorkerInterface, instance=True
    )
    pool = training_pool_lib.TrainingPool([mock_worker])

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
      )

    survivor = dataclasses.replace(_agent("agent_0"), reward_code="return 1.0")
    non_survivor = dataclasses.replace(
        _agent("agent_1"), reward_code="return 0.0"
    )
    gen0 = types.GenerationData(
        generation=0,
        fitness_grid=[[1.0, 0.0], [0.0, 0.5]],
        random_fitness=[0.0, 0.0],
        selected_agents=["agent_0"],
        specialist_quality=1.0,
        behavioral_diversity=0.5,
        agents={"agent_0": survivor, "agent_1": non_survivor},
        generalization_scores={"agent_0": 0.5, "agent_1": 0.25},
    )
    algo.generations_data = [gen0]
    algo._next_agent_id = 2

    new_offspring = dataclasses.replace(
        _agent(""),
        reward_code="return 2.0",
        generation=1,
        parent_ids=["agent_0"],
    )
    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        return_value=[new_offspring],
    ) as mock_generate:
      next_agents = algo.evolve_population()

    # max_population_size (3) - 1 survivor = 2 max new offspring
    mock_generate.assert_called_once_with([gen0], 2)
    self.assertEqual(list(next_agents.keys()), ["agent_0", "agent_2"])
    self.assertEqual(next_agents["agent_0"].id, "agent_0")
    self.assertEqual(next_agents["agent_0"].generation, 1)
    self.assertEqual(next_agents["agent_0"].reward_code, "return 1.0")
    self.assertEqual(next_agents["agent_2"].id, "agent_2")
    self.assertEqual(next_agents["agent_2"].generation, 1)
    self.assertEqual(next_agents["agent_2"].reward_code, "return 2.0")

  def test_llm_call_logger_reaches_llm_config(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
    )
    pool = training_pool_lib.TrainingPool([
        mock.create_autospec(
            training_pool_lib.TrainingWorkerInterface, instance=True
        )
    ])
    call_logger = mock.Mock()

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
          llm_call_logger=call_logger,
      )

    self.assertIs(algo.llm_config.call_logger, call_logger)

  def test_uses_diverse_reward_initializer_for_initial_population(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
        initial_population_size=2,
        population_initializer=(
            population_initializer.PopulationInitializerName.DIVERSE_REWARD
        ),
    )
    mock_worker = mock.create_autospec(
        training_pool_lib.TrainingWorkerInterface, instance=True
    )
    pool = training_pool_lib.TrainingPool([mock_worker])

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
      )

    self.assertIsInstance(
        algo.population_initializer,
        population_initializer.DiverseRewardInitializer,
    )
    with mock.patch.object(
        algo.population_initializer,
        "init_population",
        return_value=["return 1.0", "return 2.0"],
    ) as mock_init:
      agents = algo.initialize_population()

    mock_init.assert_called_once_with(2)
    self.assertEqual(list(agents.keys()), ["agent_0", "agent_1"])
    self.assertEqual(agents["agent_0"].reward_code, "return 1.0")
    self.assertEqual(agents["agent_1"].reward_code, "return 2.0")

  def test_zero_offspring_requests_equilibrium_stop(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
        max_new_offspring_per_generation=2,
    )
    mock_worker = mock.create_autospec(
        training_pool_lib.TrainingWorkerInterface, instance=True
    )
    pool = training_pool_lib.TrainingPool([mock_worker])

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
      )

    survivor = dataclasses.replace(_agent("agent_0"), reward_code="return 1.0")
    gen0 = types.GenerationData(
        generation=0,
        fitness_grid=[[1.0]],
        random_fitness=[0.0],
        selected_agents=["agent_0"],
        specialist_quality=1.0,
        behavioral_diversity=0.0,
        agents={"agent_0": survivor},
        generalization_scores={"agent_0": 1.0},
    )
    algo.generations_data = [gen0]
    algo._next_agent_id = 1

    self.assertFalse(algo.check_equilibrium())
    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        return_value=[],
    ):
      algo.evolve_population()

    self.assertTrue(algo.check_equilibrium())


class RunTest(absltest.TestCase):

  def _make_algorithm(
      self,
  ) -> tuple[evolution_algorithm.EvolutionAlgorithm, mock.MagicMock]:
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("test"),
        num_generations=3,
        initial_population_size=2,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    pool.train_agents.side_effect = lambda agents, base_checkpoint_path: agents

    def evaluate_agents(agents, prev_gen):
      del prev_gen
      n = len(agents)
      # Each policy is best on its own reward and beats the random policy.
      return np.eye(n) + 1.0, np.zeros(n)

    pool.evaluate_agents.side_effect = evaluate_agents
    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
      )
    return algo, pool

  def test_stops_right_after_planner_requests_it(self):
    algo, pool = self._make_algorithm()

    def generate_offspring(prev_gens, max_new_offspring_count):
      del prev_gens, max_new_offspring_count
      algo.offspring_generator.stop_requested = True
      return []

    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        side_effect=generate_offspring,
    ) as mock_generate:
      algo.run()

    # Generation 0 is trained and evaluated, the planner asks to stop, and the
    # unchanged survivors are not trained or evaluated again.
    mock_generate.assert_called_once()
    pool.train_agents.assert_called_once()
    pool.evaluate_agents.assert_called_once()
    self.assertLen(algo.generations_data, 1)
    self.assertEqual(algo.status, "completed")
    self.assertEqual(algo.current_generation, 1)

  def test_runs_all_generations_without_stop_request(self):
    algo, pool = self._make_algorithm()

    # One new offspring per generation keeps the run going (no offspring would
    # request a stop).
    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        return_value=[_agent("offspring")],
    ) as mock_generate:
      algo.run()

    self.assertEqual(mock_generate.call_count, 2)
    self.assertEqual(pool.evaluate_agents.call_count, 3)
    self.assertLen(algo.generations_data, 3)
    self.assertEqual(algo.status, "completed")
    self.assertEqual(algo.current_generation, 3)

  def test_pre_training_gate_skips_training_rejected_offspring_and_caches(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("q_learning_tic_tac_toe"),
        num_generations=2,
        initial_population_size=2,
        enable_pre_training_gate=True,
        pre_training_gate_max_profile_correlation=0.95,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    trained_batches: list[list[str]] = []

    def train_agents(agents, base_checkpoint_path):
      del base_checkpoint_path
      trained_batches.append(list(agents.keys()))
      return {
          aid: dataclasses.replace(
              agent,
              training_statistics=training_interface.TrainingStatistics(
                  num_episodes=1,
                  avg_reward=1.0,
              ),
              path=f"/ckpt/{aid}",
          )
          for aid, agent in agents.items()
      }

    pool.train_agents.side_effect = train_agents

    def evaluate_candidates(candidates, incumbents):
      del incumbents
      if "agent_0" in candidates:
        return training_pool_lib.PreTrainingEvaluation(
            random_scores={"agent_0": 0.0, "agent_1": 0.0},
        )
      # Gen 1: agent_2 is an affine clone of agent_0 ([10, 1, 0] -> [20, 2, 0]);
      # agent_3 has a genuinely distinct profile ([1, 1, 5]).
      return training_pool_lib.PreTrainingEvaluation(
          random_scores={"agent_2": 0.0, "agent_3": 5.0},
          grid_scores={
              ("agent_0", "agent_2"): 20.0,
              ("agent_1", "agent_2"): 2.0,
              ("agent_0", "agent_3"): 1.0,
              ("agent_1", "agent_3"): 1.0,
          },
      )

    pool.evaluate_candidates.side_effect = evaluate_candidates
    eval_kwargs: list[dict[str, object]] = []

    def evaluate_agents(
        agents, prev_gen, *, precomputed_grid=None, precomputed_random=None
    ):
      del prev_gen
      eval_kwargs.append({
          "agent_ids": list(agents.keys()),
          "precomputed_grid": precomputed_grid,
          "precomputed_random": precomputed_random,
      })
      if len(agents) == 2:
        return np.array([[10.0, 1.0], [1.0, 10.0]]), np.array([0.0, 0.0])
      return (
          np.array([[10.0, 1.0, 1.0], [1.0, 10.0, 1.0], [1.0, 1.0, 15.0]]),
          np.array([0.0, 0.0, 5.0]),
      )

    pool.evaluate_agents.side_effect = evaluate_agents

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config, run_id="test_run", training_pool=pool
      )

    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        return_value=[_agent("dup"), _agent("novel")],
    ):
      algo.run()

    # Gen 0 trains agent_0 and agent_1; Gen 1 trains only agent_3.
    self.assertEqual(trained_batches, [["agent_0", "agent_1"], ["agent_3"]])
    self.assertEqual(
        list(algo.generations_data[1].gated_out_agents.keys()), ["agent_2"]
    )
    self.assertEqual(
        eval_kwargs[1]["agent_ids"], ["agent_0", "agent_1", "agent_3"]
    )
    self.assertEqual(
        eval_kwargs[1]["precomputed_random"], {"agent_2": 0.0, "agent_3": 5.0}
    )
    self.assertEqual(
        eval_kwargs[1]["precomputed_grid"][("agent_0", "agent_3")], 1.0
    )

  def test_pre_training_gate_raises_when_all_gen0_candidates_rejected(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("q_learning_tic_tac_toe"),
        num_generations=1,
        initial_population_size=2,
        enable_pre_training_gate=True,
        pre_training_gate_max_random_score=0.5,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    pool.evaluate_candidates.return_value = (
        training_pool_lib.PreTrainingEvaluation(
            random_scores={"agent_0": 0.9, "agent_1": 0.8},
        )
    )

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config, run_id="test_run", training_pool=pool
      )

    with self.assertRaisesRegex(
        errors.NoTrainedAgentsError,
        "Pre-training gate rejected all 2 agents of generation 0",
    ):
      algo.run()
    pool.train_agents.assert_not_called()

  def test_pre_training_gate_keeps_survivors_when_all_gen1_offspring_rejected(
      self,
  ):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("q_learning_tic_tac_toe"),
        num_generations=2,
        initial_population_size=1,
        enable_pre_training_gate=True,
        pre_training_gate_max_random_score=0.5,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    pool.train_agents.side_effect = lambda agents, base_checkpoint_path: {
        aid: dataclasses.replace(
            agent,
            training_statistics=training_interface.TrainingStatistics(
                num_episodes=1,
                avg_reward=1.0,
            ),
            path=f"/ckpt/{aid}",
        )
        for aid, agent in agents.items()
    }
    pool.evaluate_candidates.side_effect = [
        training_pool_lib.PreTrainingEvaluation(random_scores={"agent_0": 0.1}),
        training_pool_lib.PreTrainingEvaluation(random_scores={"agent_1": 0.9}),
    ]
    pool.evaluate_agents.return_value = (np.array([[2.0]]), np.array([0.1]))

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config, run_id="test_run", training_pool=pool
      )

    with mock.patch.object(
        algo.offspring_generator,
        "generate_offspring",
        return_value=[_agent("trivial")],
    ):
      algo.run()

    # Gen 0 trained agent_0; Gen 1 gated out agent_1 and skipped train_agents.
    self.assertEqual(pool.train_agents.call_count, 1)
    self.assertEqual(list(algo.generations_data[1].agents.keys()), ["agent_0"])
    self.assertEqual(
        list(algo.generations_data[1].gated_out_agents.keys()), ["agent_1"]
    )

  def test_objective_critic_rejects_before_evaluate_candidates_and_training(
      self,
  ):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("q_learning_tic_tac_toe"),
        num_generations=1,
        initial_population_size=2,
        enable_pre_training_gate=True,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    evaluated_batches: list[list[str]] = []

    def evaluate_candidates(candidates, incumbents):
      del incumbents
      evaluated_batches.append(list(candidates.keys()))
      return training_pool_lib.PreTrainingEvaluation(
          random_scores={cid: 0.0 for cid in candidates},
      )

    pool.evaluate_candidates.side_effect = evaluate_candidates
    pool.train_agents.side_effect = lambda agents, base_checkpoint_path: {
        aid: dataclasses.replace(
            agent,
            training_statistics=training_interface.TrainingStatistics(
                num_episodes=1, avg_reward=1.0
            ),
            path=f"/ckpt/{aid}",
        )
        for aid, agent in agents.items()
    }
    pool.evaluate_agents.return_value = (np.array([[2.0]]), np.array([0.0]))

    critic = mock.Mock(spec=objective_critic.ObjectiveCritic)
    critic.review.side_effect = [
        objective_critic.CriticResult(approved=False, reason="out of scope"),
        objective_critic.CriticResult(approved=True, reason="aligned"),
    ]

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
          objective_critic=critic,
      )

    algo.run()

    # Rejected agent_0 never reaches evaluate_candidates or train_agents.
    self.assertEqual(evaluated_batches, [["agent_1"]])
    self.assertEqual(list(algo.generations_data[0].agents.keys()), ["agent_1"])
    self.assertEqual(
        algo.generations_data[0].gated_out_agents,
        {"agent_0": "PreTrainingGate(critic): out of scope"},
    )

  def test_objective_critic_all_rejected_skips_evaluate_candidates(self):
    config = evolution_algorithm_config.EvolutionAlgorithmConfig(
        training_config=training.get_config("q_learning_tic_tac_toe"),
        num_generations=1,
        initial_population_size=2,
        enable_pre_training_gate=True,
    )
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    critic = mock.Mock(spec=objective_critic.ObjectiveCritic)
    critic.review.return_value = objective_critic.CriticResult(
        approved=False, reason="trivial shortcut"
    )

    with mock.patch.object(llm_client, "get_backend", autospec=True):
      algo = evolution_algorithm.EvolutionAlgorithm(
          config=config,
          run_id="test_run",
          training_pool=pool,
          objective_critic=critic,
      )

    with self.assertRaisesRegex(
        errors.NoTrainedAgentsError,
        "Pre-training gate rejected all 2 agents of generation 0",
    ):
      algo.run()
    pool.evaluate_candidates.assert_not_called()
    pool.train_agents.assert_not_called()


class ObjectiveCriticGateTest(absltest.TestCase):

  def test_filter_candidates_preserves_order_and_prefixes_reason(self):
    candidates = {
        "agent_0": dataclasses.replace(
            _agent("agent_0"), reward_code="return 1.0", reasoning="bad"
        ),
        "agent_1": dataclasses.replace(
            _agent("agent_1"), reward_code="return obs[0]", reasoning="good"
        ),
        "agent_2": dataclasses.replace(
            _agent("agent_2"), reward_code="return 999.0", reasoning="exploit"
        ),
    }
    critic = mock.Mock(spec=objective_critic.ObjectiveCritic)
    critic.review.side_effect = [
        objective_critic.CriticResult(approved=False, reason="constant"),
        objective_critic.CriticResult(approved=True, reason="ok"),
        objective_critic.CriticResult(approved=False, reason="shortcut"),
    ]

    approved, gated_out = (
        evolution_algorithm.filter_candidates_by_objective_critic(
            candidates=candidates, critic=critic, generation=1
        )
    )

    self.assertEqual(list(approved.keys()), ["agent_1"])
    self.assertEqual(
        gated_out,
        {
            "agent_0": "PreTrainingGate(critic): constant",
            "agent_2": "PreTrainingGate(critic): shortcut",
        },
    )

  def test_config_rubric_instantiates_llm_critic_only_when_gate_enabled(self):
    pool = mock.create_autospec(training_pool_lib.TrainingPool, instance=True)
    with mock.patch.object(llm_client, "get_backend", autospec=True):
      disabled_algo = evolution_algorithm.EvolutionAlgorithm(
          config=evolution_algorithm_config.EvolutionAlgorithmConfig(
              training_config=training.get_config("q_learning_tic_tac_toe"),
              enable_pre_training_gate=False,
              pre_training_gate_objective_rubric="Stay in scope.",
          ),
          run_id="test_run",
          training_pool=pool,
      )
      enabled_algo = evolution_algorithm.EvolutionAlgorithm(
          config=evolution_algorithm_config.EvolutionAlgorithmConfig(
              training_config=training.get_config("q_learning_tic_tac_toe"),
              enable_pre_training_gate=True,
              pre_training_gate_objective_rubric="Stay in scope.",
          ),
          run_id="test_run",
          training_pool=pool,
      )

    self.assertIsNone(disabled_algo.objective_critic)
    self.assertIsInstance(
        enabled_algo.objective_critic, objective_critic.LLMObjectiveCritic
    )

  def test_blank_rubric_raises_value_error(self):
    with self.assertRaisesRegex(
        ValueError, "pre_training_gate_objective_rubric must be non-empty"
    ):
      evolution_algorithm_config.EvolutionAlgorithmConfig(
          training_config=training.get_config("test"),
          pre_training_gate_objective_rubric="   ",
      )


if __name__ == "__main__":
  absltest.main()
