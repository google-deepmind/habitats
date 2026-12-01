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

"""Shared data types for evolution."""

import abc
from collections.abc import Callable, Iterable, Mapping
import dataclasses
import enum
import json
from typing import Any, ClassVar, Self, TypeVar, override

from habitats.lib import class_registry
from habitats.training import training_interface
import numpy as np


TrainingOutput = training_interface.TrainingOutput


class ObjectiveKind(enum.StrEnum):
  """Discriminator tag identifying concrete `Objective` subclasses."""

  REWARD_CODE = "reward_code"


class Objective(abc.ABC):
  """Strongly-typed evolvable objective carried by an `AgentData`."""

  KIND: ClassVar[ObjectiveKind]

  @abc.abstractmethod
  def render_for_prompt(self) -> str:
    """Returns canonical text describing this objective for LLM prompts."""

  def render_summary(self) -> str:
    """Returns compact prompt text summarizing this objective without full bodies."""
    return self.render_for_prompt()

  @abc.abstractmethod
  def deduplication_key(self) -> str:
    """Returns a canonical key used to avoid duplicate offspring objectives."""

  @abc.abstractmethod
  def to_dict(self) -> dict[str, Any]:
    """Serializes the objective to a JSON-compatible dict including `kind`."""

  @classmethod
  @abc.abstractmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Self:
    """Deserializes an objective from its dictionary representation."""

  @staticmethod
  def deserialize(data: Mapping[str, Any]) -> "Objective":
    """Deserializes a tagged dict into its registered `Objective` subclass."""
    raw_kind = data.get("kind")
    try:
      kind = ObjectiveKind(raw_kind)
    except ValueError as err:
      raise ValueError(f"Unknown objective kind: {raw_kind!r}") from err
    return get_objective(kind).from_dict(data)


OBJECTIVE_REGISTRY: dict[ObjectiveKind, type[Objective]] = {}
register_objective, get_objective = class_registry.declare_registry(
    OBJECTIVE_REGISTRY
)


def _has_abstract_methods(cls: type[Any]) -> bool:
  """Returns True if `cls` still has any unimplemented `@abstractmethod`s."""
  abstracts: set[str] = set()
  for base in reversed(cls.__mro__):
    for name, value in base.__dict__.items():
      if getattr(value, "__isabstractmethod__", False):
        abstracts.add(name)
      elif name in abstracts:
        abstracts.discard(name)
  return bool(abstracts)


def _validate_frozen_dataclass(cls: Any, *, label: str) -> None:
  """Validates that `cls` is a frozen dataclass type."""
  if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
    raise TypeError(f"`{label}` must be a dataclass type, got {cls!r}.")
  params = getattr(cls, "__dataclass_params__", None)
  if params is None or not params.frozen:
    raise TypeError(
        f"`{label}` ({cls.__name__}) must be a frozen dataclass"
        " (`@dataclasses.dataclass(frozen=True, ...)`)."
    )


class ObjectiveComponent(abc.ABC):
  """Base class enforcing objective and pure-data config contracts.

  Component family bases (e.g. `PopulationInitializer`, `OffspringGenerator`)
  set `base_config_cls=<BaseConfig>` in their class header. Every concrete
  (non-abstract) subclass must explicitly declare:
    - `supported_objectives`: non-empty iterable of `ObjectiveKind` values.
    - `config_cls`: frozen dataclass subclassing `_BASE_CONFIG_CLS`.
  """

  _BASE_CONFIG_CLS: ClassVar[type[Any]]
  _SUPPORTED_OBJECTIVE_KINDS: ClassVar[frozenset[ObjectiveKind]] = frozenset()
  CONFIG_CLS: ClassVar[type[Any]]

  def __init_subclass__(
      cls,
      *,
      base_config_cls: type[Any] | None = None,
      supported_objectives: Iterable[ObjectiveKind] | None = None,
      config_cls: type[Any] | None = None,
      **kwargs: Any,
  ) -> None:
    super().__init_subclass__(**kwargs)
    if base_config_cls is not None:
      _validate_frozen_dataclass(base_config_cls, label="base_config_cls")
      cls._BASE_CONFIG_CLS = base_config_cls

    if supported_objectives is not None:
      kinds = frozenset(supported_objectives)
      if not kinds or not all(isinstance(k, ObjectiveKind) for k in kinds):
        raise TypeError(
            f"{cls.__name__} must declare a non-empty iterable of"
            f" ObjectiveKind for `supported_objectives`, got"
            f" {supported_objectives!r}."
        )
      cls._SUPPORTED_OBJECTIVE_KINDS = kinds

    if config_cls is not None:
      _validate_frozen_dataclass(config_cls, label="config_cls")
      base_cfg = getattr(cls, "_BASE_CONFIG_CLS", None)
      if base_cfg is not None and not issubclass(config_cls, base_cfg):
        raise TypeError(
            f"{cls.__name__}.config_cls ({config_cls.__name__}) must subclass"
            f" {base_cfg.__name__}."
        )
      cls.CONFIG_CLS = config_cls

    if not _has_abstract_methods(cls):
      if not cls._SUPPORTED_OBJECTIVE_KINDS:
        raise TypeError(
            f"Concrete {cls.__name__} must declare `supported_objectives=...`"
            " in its class header."
        )
      if not hasattr(cls, "CONFIG_CLS"):
        raise TypeError(
            f"Concrete {cls.__name__} must declare `config_cls=...` in its"
            " class header."
        )

  @classmethod
  def validate_objective(cls, objective_kind: ObjectiveKind) -> None:
    """Validates that this component supports `objective_kind`."""
    if objective_kind not in cls._SUPPORTED_OBJECTIVE_KINDS:
      raise ValueError(
          f"{cls.__name__} does not support objective kind"
          f" {objective_kind.name}."
      )

  @classmethod
  def validate_config(cls, config: Any) -> None:
    """Validates that `config` is an instance of `cls.CONFIG_CLS`."""
    if not isinstance(config, cls.CONFIG_CLS):
      raise TypeError(
          f"{cls.__name__} requires {cls.CONFIG_CLS.__name__}, got"
          f" {type(config).__name__}."
      )


@register_objective(ObjectiveKind.REWARD_CODE)
@dataclasses.dataclass(frozen=True, kw_only=True)
class RewardCodeObjective(Objective):
  """RL objective defined by a Python `compute_reward(...)` function.

  Attributes:
    KIND: The objective kind, used for serialization.
    code: Python source defining `compute_reward(...)`.
  """

  KIND: ClassVar[ObjectiveKind] = ObjectiveKind.REWARD_CODE
  code: str

  @override
  def render_for_prompt(self) -> str:
    return self.code

  @override
  def deduplication_key(self) -> str:
    return self.code

  @override
  def to_dict(self) -> dict[str, Any]:
    return {"kind": self.KIND.value, "code": self.code}

  @classmethod
  @override
  def from_dict(cls, data: Mapping[str, Any]) -> Self:
    return cls(code=str(data["code"]))


_ObjectiveT = TypeVar("_ObjectiveT", bound=Objective)
TrainingStatistics = training_interface.TrainingStatistics


@dataclasses.dataclass(frozen=True, kw_only=True)
class AgentData:
  """Holds data for a single agent in the evolution.

  Attributes:
    id: Unique identifier for the agent.
    objective: The agent's evolvable objective (e.g. `RewardCodeObjective`).
    generation: The generation number of this agent.
    generalization_score: The generalization score of this agent.
    training_statistics: Compact summary statistics from training this agent.
    reasoning: The reasoning behind the agent's objective.
    embedding: The embedding of the agent's objective.
    path: The path to the agent's checkpoint.
    parent_ids: A list of parent agent IDs from the previous generation.
  """

  id: str
  objective: Objective
  generation: int
  generalization_score: float
  training_statistics: training_interface.TrainingStatistics = (
      dataclasses.field(
          default_factory=training_interface.TrainingStatistics.empty
      )
  )
  reasoning: str
  embedding: list[float]
  path: str
  parent_ids: list[str] = dataclasses.field(default_factory=list)

  @property
  def trained(self) -> bool:
    """Whether the agent has been trained."""
    return not self.training_statistics.is_empty()

  def to_json(self) -> str:
    """Returns the agent data as a JSON string."""
    agent_dict = dataclasses.asdict(self)
    # `dataclasses.asdict` drops `ClassVar` fields like `KIND`, so serialize
    # `objective` explicitly via its tagged codec.
    agent_dict["objective"] = self.objective.to_dict()

    def convert_arrays(v: Any) -> Any:
      return v.tolist() if isinstance(v, np.ndarray) else v

    agent_dict = map_nested(convert_arrays, agent_dict)
    return json.dumps(agent_dict)


def require_objective(
    agent: AgentData,
    objective_cls: type[_ObjectiveT],
) -> _ObjectiveT:
  """Narrows `agent.objective` to `objective_cls` or raises `TypeError`.

  Args:
    agent: Agent whose objective should be narrowed.
    objective_cls: Expected concrete `Objective` subclass.

  Returns:
    `agent.objective` typed as `objective_cls`.

  Raises:
    TypeError: If `agent.objective` is not an instance of `objective_cls`.
  """
  if not isinstance(agent.objective, objective_cls):
    raise TypeError(
        f"Agent {agent.id!r} has objective {type(agent.objective).__name__},"
        f" expected {objective_cls.__name__}."
    )
  return agent.objective


@dataclasses.dataclass(frozen=True, kw_only=True)
class GenerationData:
  generation: int
  fitness_grid: list[list[float]]
  random_fitness: list[float]
  selected_agents: list[str]
  specialist_quality: float
  behavioral_diversity: float
  agents: dict[str, AgentData]
  generalization_scores: dict[str, float]
  # IDs of the agents whose training failed, mapped to the error. These agents
  # are left out of `agents`, of the fitness grid and of the selection.
  failed_agents: dict[str, str] = dataclasses.field(default_factory=dict)


def map_nested(
    func: Callable[[Any], Any],
    d: dict[str, Any],
) -> dict[str, Any]:
  return {
      k: map_nested(func, v) if isinstance(v, dict) else func(v)
      for k, v in d.items()
  }
