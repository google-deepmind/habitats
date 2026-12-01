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

"""Module to initialize a population of policies."""

import abc
from collections.abc import Sequence
import dataclasses
import enum
import textwrap
from typing import override

from habitats.evolution import mutator as mutator_lib
from habitats.evolution import types
from habitats.lib import class_registry
from habitats.lib import llm_client



class PopulationInitializerName(enum.StrEnum):
  """Names of the strategies that create the initial population's objectives."""

  SAME_REWARD = "same_reward"
  DIVERSE_REWARD = "diverse_reward"


@dataclasses.dataclass(frozen=True, kw_only=True)
class PopulationInitializerConfig:
  """Configuration for the population initializer."""

  env_name: str
  model_name: str
  llm_config: llm_client.LLMConfig
  llm_backend: str = llm_client.GENAI_BACKEND
  objective_kind: types.ObjectiveKind = types.ObjectiveKind.REWARD_CODE


class PopulationInitializer(
    types.ObjectiveComponent,
    base_config_cls=PopulationInitializerConfig,
):
  """Initializes a population of policies with objectives."""

  def __init__(
      self,
      config: PopulationInitializerConfig,
      name: str,
  ):
    """Initializes the population initializer."""
    self.validate_config(config)
    self.validate_objective(config.objective_kind)
    self.config = config
    self.name = name

  @abc.abstractmethod
  def init_population(
      self,
      population_size: int,
      forbidden_objectives: Sequence[types.Objective] | None = None,
      hints: Sequence[str | None] | None = None,
  ) -> list[types.Objective]:
    """Initializes a population of policies with objectives.

    Args:
      population_size: The number of objectives to initialize.
      forbidden_objectives: Optional sequence of objectives that must not be
        duplicated.
      hints: Optional sequence of hints (one per objective) to guide generation.

    Returns:
      A list of `population_size` newly generated objectives.
    """


class DiverseInitializer(PopulationInitializer, mutator_lib.NeedsMutator):
  """Shared base class initializing diverse objectives via a `Mutator`."""

  def __init__(self, config: PopulationInitializerConfig, name: str):
    super().__init__(config, name=name)
    self._mutator = self.create_mutator()

  @override
  def init_population(
      self,
      population_size: int,
      forbidden_objectives: Sequence[types.Objective] | None = None,
      hints: Sequence[str | None] | None = None,
  ) -> list[types.Objective]:
    """Initializes `population_size` diverse objectives via `self._mutator`."""
    if hints is not None and len(hints) != population_size:
      raise ValueError(
          "Number of hints must match population size. Got"
          f" {len(hints)} hints and {population_size} population size."
      )

    if population_size <= 0:
      return []

    effective_hints: Sequence[str | None] = (
        hints if hints is not None else [None] * population_size
    )
    running_forbidden: list[types.Objective] = list(forbidden_objectives or ())
    objectives: list[types.Objective] = []

    for hint in effective_hints:
      objective = self._mutator.generate_diverse(
          forbidden_objectives=running_forbidden,
          hint=hint,
      )
      objectives.append(objective)
      running_forbidden.append(objective)

    return objectives


class SameRewardCodeInitializer(
    PopulationInitializer,
    supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
    config_cls=PopulationInitializerConfig,
):
  """Initializes a population of policies with the same reward function."""

  DEFAULT_REWARD_FUNCTION = textwrap.dedent("""\
      def compute_reward(
          env, state, action, next_state, done, info
      ) -> tuple[float, bool]:
        # Default reward function: constant zero reward
        return 0.0 * done, done
      """)

  def __init__(self, config: PopulationInitializerConfig):
    """Initializes the same-reward initializer."""
    super().__init__(config, name="same_reward_initializer")

  @override
  def init_population(
      self,
      population_size: int,
      forbidden_objectives: Sequence[types.Objective] | None = None,
      hints: Sequence[str | None] | None = None,
  ) -> list[types.Objective]:
    """Initializes a population of policies with the same reward function."""
    del forbidden_objectives, hints
    return [
        types.RewardCodeObjective(code=self.DEFAULT_REWARD_FUNCTION)
        for _ in range(population_size)
    ]


class DiverseRewardCodeInitializer(
    DiverseInitializer,
    supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
    config_cls=PopulationInitializerConfig,
):
  """Initializes a diverse population of RL reward-code objectives."""

  def __init__(self, config: PopulationInitializerConfig):
    super().__init__(config, name="diverse_reward_initializer")

  @override
  def create_mutator(self) -> mutator_lib.Mutator:
    return mutator_lib.GeminiRewardCodeMutator(
        mutator_lib.GeminiRewardCodeMutatorConfig(
            environment=self.config.env_name,
            model_name=self.config.model_name,
            llm_config=self.config.llm_config.with_sub_role(
                "diverse_reward_initializer"
            ),
            llm_backend=self.config.llm_backend,
        )
    )


POPULATION_INITIALIZER_REGISTRY: dict[
    PopulationInitializerName,
    type[PopulationInitializer],
] = {}
register, get = class_registry.declare_registry(POPULATION_INITIALIZER_REGISTRY)

register(PopulationInitializerName.SAME_REWARD)(SameRewardCodeInitializer)
register(PopulationInitializerName.DIVERSE_REWARD)(DiverseRewardCodeInitializer)
