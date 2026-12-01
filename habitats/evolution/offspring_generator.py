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

"""Offspring generator base strategies and RL reward-code implementations."""

import abc
from collections.abc import Mapping, Sequence
import dataclasses
import enum
from typing import ClassVar, override

from absl import logging
from habitats.evolution import mutator as mutator_lib
from habitats.evolution import offspring_planner
from habitats.evolution import types
from habitats.lib import class_registry
from habitats.lib import llm_client
from habitats.training import training_interface
import numpy as np


class OffspringGeneratorName(enum.StrEnum):
  INDEPENDENT = "independent"
  DIRECT_MUTATION = "direct_mutation"
  PLANNED_MUTATION = "planned_mutation"


OFFSPRING_GENERATOR_REGISTRY: dict[
    OffspringGeneratorName, type["OffspringGenerator"]
] = {}
register, get = class_registry.declare_registry(OFFSPRING_GENERATOR_REGISTRY)


@dataclasses.dataclass(frozen=True, kw_only=True)
class OffspringGeneratorConfig:
  """Base configuration for offspring generators."""

  env_name: str
  model_name: str
  llm_config: llm_client.LLMConfig
  llm_backend: str = llm_client.GENAI_BACKEND
  past_generations_to_look_at: int = 2
  objective_kind: types.ObjectiveKind = types.ObjectiveKind.REWARD_CODE


class OffspringGenerator(
    types.ObjectiveComponent,
    mutator_lib.NeedsMutator,
    base_config_cls=OffspringGeneratorConfig,
):
  """Interface for generating offspring agents for the next generation."""

  _SUB_ROLE: ClassVar[str] = "offspring_generator"

  def __init__(self, config: OffspringGeneratorConfig):
    self.validate_config(config)
    self.validate_objective(config.objective_kind)
    self.config = config
    self.environment = config.env_name
    self.llm_config = config.llm_config.with_sub_role(self._SUB_ROLE)
    self.model_name = config.model_name
    self.llm_backend = config.llm_backend
    self.past_generations_to_look_at = config.past_generations_to_look_at
    # Whether the last `generate_offspring` call asked to end the evolution.
    self.stop_requested = False
    self._mutator = self.create_mutator()

  @abc.abstractmethod
  def generate_offspring(
      self,
      prev_gens: Sequence[types.GenerationData],
      max_new_offspring_count: int | None,
  ) -> list[types.AgentData]:
    """Generates offspring for the next generation.

    Args:
      prev_gens: The previous generations in chronological order.
      max_new_offspring_count: The maximum number of offspring to generate, or
        None to not limit it.

    Returns:
      A list of new offspring agents (with blank `id` fields to be assigned by
      the evolution coordinator).
    """

  def _create_agent_data_from_offspring(
      self,
      objective: types.Objective,
      parent_ids: list[str],
      reasoning: str,
      generation: int,
  ) -> types.AgentData:
    """Creates an AgentData object with the given objective.

    Note that this function generates blank IDs that must be filled in later.

    Args:
      objective: The objective of the agent.
      parent_ids: The parent IDs of the agent.
      reasoning: The reasoning behind the reward code.
      generation: The generation of the agent.

    Returns:
      An AgentData object for the given objective.
    """
    return types.AgentData(
        id="",
        objective=objective,
        parent_ids=parent_ids,
        reasoning=reasoning,
        generation=generation,
        training_statistics=training_interface.TrainingStatistics.empty(),
        generalization_score=0,
        embedding=[],
        path="",
    )

  def _last_n_generations_objectives(
      self,
      prev_gens: Sequence[types.GenerationData],
      n: int,
  ) -> list[types.Objective]:
    """Returns unique forbidden objectives from the last `n` generations."""
    if n <= 0:
      return []
    seen_keys: set[str] = set()
    forbidden_objectives: list[types.Objective] = []
    for gen in prev_gens[-n:]:
      for agent in gen.agents.values():
        key = agent.objective.deduplication_key()
        if key not in seen_keys:
          seen_keys.add(key)
          forbidden_objectives.append(agent.objective)
    return forbidden_objectives

  def _last_n_generations_agents(
      self,
      prev_gens: Sequence[types.GenerationData],
      n: int,
  ) -> dict[str, types.AgentData]:
    """Returns a mapping of agent ID to AgentData from the last `n` generations."""
    if n <= 0:
      return dict(prev_gens[-1].agents) if prev_gens else {}
    available_agents: dict[str, types.AgentData] = {}
    for gen in prev_gens[-n:]:
      available_agents.update(gen.agents)
    return available_agents

  def _sanitize_plans(
      self,
      plans: Sequence[offspring_planner.OffspringPlan],
      available_agents: Mapping[str, types.AgentData],
  ) -> list[offspring_planner.OffspringPlan]:
    """Removes unknown or hallucinated parent IDs from `plans`."""
    sanitized_plans: list[offspring_planner.OffspringPlan] = []
    for plan in plans:
      valid_parent_ids = [
          pid for pid in plan.parent_ids if pid in available_agents
      ]
      if len(valid_parent_ids) != len(plan.parent_ids):
        logging.warning(
            "Dropping unknown parent IDs from plan %s (valid: %s).",
            plan.parent_ids,
            valid_parent_ids,
        )
      sanitized_plans.append(
          offspring_planner.OffspringPlan(
              parent_ids=valid_parent_ids,
              reasoning=plan.reasoning,
              mutation_hint=plan.mutation_hint,
          )
      )
    return sanitized_plans

  def _num_offspring_per_survivor(
      self,
      prev_gens: Sequence[types.GenerationData],
      max_new_offspring_count: int | None,
  ) -> int:
    """Returns one offspring per survivor, up to `max_new_offspring_count`."""
    num_survivors = len(prev_gens[-1].selected_agents)
    if max_new_offspring_count is None:
      return num_survivors
    return min(num_survivors, max_new_offspring_count)


# ------------------------------------------------------------------------------
# Shared Strategy Base Classes
# ------------------------------------------------------------------------------


class IndependentGenerator(OffspringGenerator):
  """Offspring generator that uses independent evolution.

  Generates a new population of objectives that are diverse and different
  from the last `past_generations_to_look_at` generations, with one offspring
  per survivor of the last generation, up to `max_new_offspring_count`.
  """

  _SUB_ROLE: ClassVar[str] = "independent_generator"

  @override
  def generate_offspring(
      self,
      prev_gens: Sequence[types.GenerationData],
      max_new_offspring_count: int | None,
  ) -> list[types.AgentData]:
    """Generates offspring for the next generation."""
    num_offspring = self._num_offspring_per_survivor(
        prev_gens, max_new_offspring_count
    )
    if num_offspring == 0:
      return []

    new_agents = []
    running_forbidden = self._last_n_generations_objectives(
        prev_gens, self.past_generations_to_look_at
    )
    for _ in range(num_offspring):
      objective = self._mutator.generate_diverse(
          forbidden_objectives=running_forbidden,
          hint=None,
      )
      new_agents.append(
          self._create_agent_data_from_offspring(
              objective=objective,
              parent_ids=[],
              reasoning="",
              generation=prev_gens[-1].generation + 1,
          )
      )
      running_forbidden.append(objective)
    return new_agents


class DirectMutationGenerator(OffspringGenerator):
  """Offspring generator that mutates surviving agents without a planner."""

  _SUB_ROLE: ClassVar[str] = "direct_mutation_generator"

  @override
  def generate_offspring(
      self,
      prev_gens: Sequence[types.GenerationData],
      max_new_offspring_count: int | None,
  ) -> list[types.AgentData]:
    """Generates offspring for the next generation."""
    if max_new_offspring_count == 0:
      return []

    survivors = prev_gens[-1].selected_agents
    running_forbidden = self._last_n_generations_objectives(
        prev_gens, self.past_generations_to_look_at
    )
    new_agents: list[types.AgentData] = []

    if not survivors:
      # If there are no survivors, generate new offspring from scratch while
      # avoiding forbidden objectives from recent generations.
      objective = self._mutator.generate_diverse(
          forbidden_objectives=running_forbidden,
          hint=None,
      )
      new_agents.append(
          self._create_agent_data_from_offspring(
              objective=objective,
              parent_ids=[],
              reasoning="",
              generation=prev_gens[-1].generation + 1,
          )
      )
      return new_agents

    # Mutates each survivor once, for up to `max_new_offspring_count` survivors.
    num_offspring = self._num_offspring_per_survivor(
        prev_gens, max_new_offspring_count
    )
    parent_ids = np.random.choice(survivors, size=num_offspring, replace=False)
    for parent_id in parent_ids.tolist():
      new_objective = self._mutator.mutate(
          parent_objectives=[prev_gens[-1].agents[parent_id].objective],
          forbidden_objectives=running_forbidden,
          mutation_hint=None,
      )
      running_forbidden.append(new_objective)

      new_agents.append(
          self._create_agent_data_from_offspring(
              objective=new_objective,
              parent_ids=[parent_id],
              reasoning="",
              generation=prev_gens[-1].generation + 1,
          )
      )
    return new_agents


class PlannedMutationGenerator(
    OffspringGenerator, offspring_planner.NeedsPlanner
):
  """Offspring generator that uses an LLM planner and mutator.

  Analyzes up to `past_generations_to_look_at` previous generations to plan and
  generate the next generation of offspring.
  """

  _SUB_ROLE: ClassVar[str] = "planned_mutation_generator"

  def __init__(self, config: OffspringGeneratorConfig):
    super().__init__(config)
    self._planner = self.create_planner()

  @override
  def generate_offspring(
      self,
      prev_gens: Sequence[types.GenerationData],
      max_new_offspring_count: int | None,
  ) -> list[types.AgentData]:
    """Generates offspring for the next generation.

    An empty plan from the planner signals convergence (`stop_requested`).

    Args:
      prev_gens: The previous generations in chronological order.
      max_new_offspring_count: The maximum number of offspring to generate, or
        None to let the planner choose freely.

    Returns:
      The new offspring agents.
    """
    self.stop_requested = False
    if max_new_offspring_count == 0:
      return []

    plans = self._planner.plan_generation(prev_gens, max_new_offspring_count)
    if not plans:
      logging.info(
          "Planner returned 0 offspring plans: requesting to stop the"
          " evolution."
      )
      self.stop_requested = True
      return []

    has_too_many_plans = (
        max_new_offspring_count is not None
        and len(plans) > max_new_offspring_count
    )
    if has_too_many_plans:
      logging.warning(
          "Planner returned %d offspring plans, more than the requested %d.",
          len(plans),
          max_new_offspring_count,
      )
      plans = plans[:max_new_offspring_count]

    forbidden_objectives = self._last_n_generations_objectives(
        prev_gens, self.past_generations_to_look_at
    )
    available_agents = self._last_n_generations_agents(
        prev_gens, self.past_generations_to_look_at
    )
    plans = self._sanitize_plans(plans, available_agents)

    # Generate objectives for agents with no parents.
    no_parent_plans = [plan for plan in plans if not plan.parent_ids]
    new_agents: list[types.AgentData] = []
    for plan in no_parent_plans:
      objective = self._mutator.generate_diverse(
          forbidden_objectives=forbidden_objectives,
          hint=plan.mutation_hint,
      )
      forbidden_objectives.append(objective)
      new_agents.append(
          self._create_agent_data_from_offspring(
              objective=objective,
              parent_ids=[],
              reasoning=plan.reasoning,
              generation=prev_gens[-1].generation + 1,
          )
      )

    # Generate objectives for agents with parents.
    parents_plans = [plan for plan in plans if plan.parent_ids]
    for plan in parents_plans:
      logging.info(
          "Generating offspring with parents %s and hint: %s",
          plan.parent_ids,
          plan.mutation_hint,
      )
      new_objective = self._mutator.mutate(
          parent_objectives=[
              available_agents[pid].objective for pid in plan.parent_ids
          ],
          forbidden_objectives=forbidden_objectives,
          mutation_hint=plan.mutation_hint,
      )
      forbidden_objectives.append(new_objective)
      new_agents.append(
          self._create_agent_data_from_offspring(
              objective=new_objective,
              parent_ids=plan.parent_ids,
              reasoning=plan.reasoning,
              generation=prev_gens[-1].generation + 1,
          )
      )

    return new_agents


# ------------------------------------------------------------------------------
# RL Reward-Code Implementations
# ------------------------------------------------------------------------------


def _create_gemini_reward_code_mutator(
    offspring_generator: OffspringGenerator,
) -> mutator_lib.Mutator:
  return mutator_lib.GeminiRewardCodeMutator(
      mutator_lib.GeminiRewardCodeMutatorConfig(
          environment=offspring_generator.environment,
          model_name=offspring_generator.model_name,
          llm_config=offspring_generator.llm_config,
          llm_backend=offspring_generator.llm_backend,
      )
  )


@register(OffspringGeneratorName.INDEPENDENT)
class IndependentRewardCodeGenerator(
    IndependentGenerator,
    supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
    config_cls=OffspringGeneratorConfig,
):
  """Independent offspring generator for RL reward-code objectives."""

  @override
  def create_mutator(self) -> mutator_lib.Mutator:
    return _create_gemini_reward_code_mutator(self)


@register(OffspringGeneratorName.DIRECT_MUTATION)
class DirectMutationRewardCodeGenerator(
    DirectMutationGenerator,
    supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
    config_cls=OffspringGeneratorConfig,
):
  """Direct-mutation offspring generator for RL reward-code objectives."""

  @override
  def create_mutator(self) -> mutator_lib.Mutator:
    return _create_gemini_reward_code_mutator(self)


@register(OffspringGeneratorName.PLANNED_MUTATION)
class PlannedMutationRewardCodeGenerator(
    PlannedMutationGenerator,
    supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
    config_cls=OffspringGeneratorConfig,
):
  """Planned-mutation offspring generator for RL reward-code objectives."""

  @override
  def create_mutator(self) -> mutator_lib.Mutator:
    return _create_gemini_reward_code_mutator(self)

  @override
  def create_planner(self) -> offspring_planner.Planner:
    return offspring_planner.OffspringRewardCodePlanner(
        offspring_planner.OffspringRewardCodePlannerConfig(
            environment=self.environment,
            model_name=self.model_name,
            llm_config=self.llm_config,
            llm_backend=self.llm_backend,
            past_generations_to_look_at=self.past_generations_to_look_at,
        )
    )
