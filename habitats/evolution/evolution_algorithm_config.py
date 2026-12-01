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

"""Configuration for the evolution algorithm."""

import dataclasses
import enum
import json
from typing import Any

import dacite
from habitats.config import training
from habitats.evolution import offspring_generator as og
from habitats.evolution import population_initializer as population_initializer_lib
from habitats.evolution import types
from habitats.lib import llm_client

_DACITE_CONFIG = dacite.Config(cast=[enum.Enum, tuple, float], strict=True)


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvolutionAlgorithmConfig:
  """Represents the config for the evolution algorithm."""

  training_config: training.TrainingConfig
  num_generations: int = 10
  initial_population_size: int = 4
  # Maximum number of new offspring per generation. If None, it is not limited.
  max_new_offspring_per_generation: int | None = 5
  num_eval_episodes: int = 10
  max_workers: int = 10
  max_population_size: int | None = None

  # Strategy used to create the objectives of the initial population.
  population_initializer: (
      population_initializer_lib.PopulationInitializerName
  ) = population_initializer_lib.PopulationInitializerName.SAME_REWARD
  # Optional specialized pure-data config for `population_initializer`. When
  # None, `EvolutionAlgorithm` constructs the base `PopulationInitializerConfig`
  # from top-level fields.
  population_initializer_config: (
      population_initializer_lib.PopulationInitializerConfig | None
  ) = None

  offspring_generator: og.OffspringGeneratorName = (
      og.OffspringGeneratorName.PLANNED_MUTATION
  )
  # Optional specialized pure-data config for `offspring_generator`. When None,
  # `EvolutionAlgorithm` constructs the base `OffspringGeneratorConfig` from
  # top-level fields.
  offspring_generator_config: og.OffspringGeneratorConfig | None = None

  objective_kind: types.ObjectiveKind = types.ObjectiveKind.REWARD_CODE

  # Number of past generations to consider when generating new offspring.
  past_generations_to_look_at: int = 4

  # Name of the LLM backend used for every LLM call (see
  # `habitats.lib.llm_client.get_backend`). The built-in `"genai"` backend
  # needs an API key when launching the experiment; other backends must be
  # registered by the launcher before the algorithm starts.
  llm_backend: str = llm_client.GENAI_BACKEND

  # Gemini model used by the mutator and offspring planner.
  llm_model: str = "gemini-4-hydrogen"

  def validate(self) -> None:
    """Validates compatibility of `objective_kind` and configs with strategies."""
    init_cls = population_initializer_lib.get(self.population_initializer)
    init_cls.validate_objective(self.objective_kind)
    if self.population_initializer_config is not None:
      init_cls.validate_config(self.population_initializer_config)

    og_cls = og.get(self.offspring_generator)
    og_cls.validate_objective(self.objective_kind)
    if self.offspring_generator_config is not None:
      og_cls.validate_config(self.offspring_generator_config)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "EvolutionAlgorithmConfig":
    """Creates an EvolutionAlgorithmConfig from a dictionary."""
    data_copy = dict(data)
    if isinstance(data_copy.get("training_config"), dict):
      data_copy["training_config"] = training.TrainingConfig.from_dict(
          data_copy["training_config"]
      )
    if isinstance(data_copy.get("offspring_generator"), str):
      data_copy["offspring_generator"] = og.OffspringGeneratorName(
          data_copy["offspring_generator"]
      )
    if isinstance(data_copy.get("population_initializer"), str):
      data_copy["population_initializer"] = (
          population_initializer_lib.PopulationInitializerName(
              data_copy["population_initializer"]
          )
      )
    if isinstance(data_copy.get("objective_kind"), str):
      data_copy["objective_kind"] = types.ObjectiveKind(
          data_copy["objective_kind"]
      )
    if isinstance(data_copy.get("population_initializer_config"), dict):
      init_name = data_copy.get(
          "population_initializer",
          population_initializer_lib.PopulationInitializerName.SAME_REWARD,
      )
      init_cls = population_initializer_lib.get(init_name)
      data_copy["population_initializer_config"] = dacite.from_dict(
          data_class=init_cls.CONFIG_CLS,
          data=data_copy["population_initializer_config"],
          config=_DACITE_CONFIG,
      )
    if isinstance(data_copy.get("offspring_generator_config"), dict):
      og_name = data_copy.get(
          "offspring_generator",
          og.OffspringGeneratorName.PLANNED_MUTATION,
      )
      og_cls = og.get(og_name)
      data_copy["offspring_generator_config"] = dacite.from_dict(
          data_class=og_cls.CONFIG_CLS,
          data=data_copy["offspring_generator_config"],
          config=_DACITE_CONFIG,
      )
    return cls(**data_copy)

  @classmethod
  def from_json(cls, json_str: str) -> "EvolutionAlgorithmConfig":
    return cls.from_dict(json.loads(json_str))
