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

"""Objective mutator interface and Gemini reward-code mutator."""

import abc
from collections.abc import Sequence
import dataclasses
from typing import override

from habitats.evolution import types
from habitats.lib import llm_client
from habitats.lib import llm_parser
from habitats.lib import prompt_loader


@dataclasses.dataclass(frozen=True, kw_only=True)
class MutatorConfig:
  """Base configuration shared by objective mutators."""

  model_name: str
  llm_config: llm_client.LLMConfig
  llm_backend: str = llm_client.GENAI_BACKEND


@dataclasses.dataclass(frozen=True, kw_only=True)
class GeminiRewardCodeMutatorConfig(MutatorConfig):
  """Configuration for `GeminiRewardCodeMutator`."""

  environment: str


class Mutator(abc.ABC):
  """Abstract interface for generating and mutating `Objective`s."""

  @abc.abstractmethod
  def generate_diverse(
      self,
      forbidden_objectives: Sequence[types.Objective] | None = None,
      hint: str | None = None,
  ) -> types.Objective:
    """Generates a new objective distinct from `forbidden_objectives`."""

  @abc.abstractmethod
  def mutate(
      self,
      parent_objectives: Sequence[types.Objective],
      forbidden_objectives: Sequence[types.Objective] | None = None,
      mutation_hint: str | None = None,
  ) -> types.Objective:
    """Mutates or combines `parent_objectives`, avoiding `forbidden_objectives`."""


class NeedsMutator(abc.ABC):
  """Interface for components that construct and own an objective `Mutator`."""

  @abc.abstractmethod
  def create_mutator(self) -> Mutator:
    """Creates the domain-specific `Mutator` used to synthesize objectives."""


def _require_reward_code(objective: types.Objective) -> str:
  """Validates that `objective` is a `RewardCodeObjective` and returns its code."""
  if not isinstance(objective, types.RewardCodeObjective):
    raise TypeError(
        "GeminiRewardCodeMutator requires RewardCodeObjective, got"
        f" {type(objective).__name__}."
    )
  return objective.code


class GeminiRewardCodeMutator(Mutator):
  """Uses Gemini to generate and mutate Python reward functions."""

  def __init__(self, config: GeminiRewardCodeMutatorConfig):
    """Initializes the GeminiRewardCodeMutator."""
    self.config = config
    self.llm_config = config.llm_config
    self._llm = llm_client.get_backend(
        config.llm_backend,
        config=config.llm_config.with_sub_role("mutator"),
    )
    self.model_name = config.model_name
    self._system_instruction = prompt_loader.load_system_instruction("mutator")
    self.environment = config.environment
    self.env_desc = prompt_loader.load_env_description(self.environment)

  @override
  def generate_diverse(
      self,
      forbidden_objectives: Sequence[types.Objective] | None = None,
      hint: str | None = None,
  ) -> types.RewardCodeObjective:
    """Generates a new reward function distinct from `forbidden_objectives`."""
    forbidden_codes = [
        _require_reward_code(obj) for obj in (forbidden_objectives or ())
    ]

    if forbidden_codes:
      template = prompt_loader.load_mutator_prompt("diverse_subsequent")
      forbidden_codes_str = "".join(
          f"\n--- Forbidden {i+1} ---\n{code}\n"
          for i, code in enumerate(forbidden_codes)
      )
      prompt = template.format(
          env_desc=self.env_desc, forbidden_codes=forbidden_codes_str
      )
    else:
      template = prompt_loader.load_mutator_prompt("diverse_initial")
      prompt = template.format(env_desc=self.env_desc)

    if hint:
      prompt += f"\n\nHint/Direction for the new reward function:\n{hint}"

    try:
      response = self._llm.generate(
          llm_input=llm_client.LLMInput(
              model=self.model_name,
              prompt=prompt,
              system_instruction=self._system_instruction,
          )
      )
      return types.RewardCodeObjective(
          code=llm_parser.extract_code_block(response.text)
      )
    except Exception as e:
      raise RuntimeError(f"Gemini generation failed: {e}") from e

  @override
  def mutate(
      self,
      parent_objectives: Sequence[types.Objective],
      forbidden_objectives: Sequence[types.Objective] | None = None,
      mutation_hint: str | None = None,
  ) -> types.RewardCodeObjective:
    """Generates a mutated reward function based on parents."""

    parent_codes_str = "".join(
        f"\n--- Parent {i+1} ---\n{_require_reward_code(objective)}\n"
        for i, objective in enumerate(parent_objectives)
    )

    hint_str = ""
    if mutation_hint:
      hint_str = f"\n\nMutation Instruction/Hint:\n{mutation_hint}"

    if forbidden_objectives:
      template = prompt_loader.load_mutator_prompt("mutate_with_forbidden")
      forbidden_codes_str = "".join(
          f"\n--- Forbidden {i+1} ---\n{_require_reward_code(objective)}\n"
          for i, objective in enumerate(forbidden_objectives)
      )
      prompt = template.format(
          env_desc=self.env_desc,
          parent_codes=parent_codes_str,
          forbidden_codes=forbidden_codes_str,
          mutation_hint=hint_str,
      )
    else:
      template = prompt_loader.load_mutator_prompt("mutate_without_forbidden")
      prompt = template.format(
          env_desc=self.env_desc,
          parent_codes=parent_codes_str,
          mutation_hint=hint_str,
      )

    try:
      response = self._llm.generate(
          llm_input=llm_client.LLMInput(
              model=self.model_name,
              prompt=prompt,
              system_instruction=self._system_instruction,
          )
      )
      return types.RewardCodeObjective(
          code=llm_parser.extract_code_block(response.text)
      )
    except Exception as e:
      raise RuntimeError(f"Gemini mutation failed: {e}") from e
