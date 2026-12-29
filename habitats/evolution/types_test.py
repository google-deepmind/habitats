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

"""Tests for evolution data types and Objective abstractions."""

from collections.abc import Mapping
import dataclasses
import json
from typing import Any, ClassVar, Self, override

from absl.testing import absltest
from habitats.evolution import types
from habitats.training import training_interface


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DummyObjective(types.Objective):
  KIND: ClassVar[types.ObjectiveKind] = types.ObjectiveKind.REWARD_CODE
  label: str

  @override
  def render_for_prompt(self) -> str:
    return self.label

  @override
  def deduplication_key(self) -> str:
    return self.label

  @override
  def to_dict(self) -> dict[str, Any]:
    return {"kind": self.KIND.value, "label": self.label}

  @classmethod
  @override
  def from_dict(cls, data: Mapping[str, Any]) -> Self:
    return cls(label=str(data["label"]))


def _make_agent(objective: types.Objective) -> types.AgentData:
  return types.AgentData(
      id="agent_0",
      objective=objective,
      generation=1,
      generalization_score=0.5,
      training_statistics=training_interface.TrainingStatistics(),
      reasoning="",
      embedding=[],
      path="",
  )


class ObjectiveTypesTest(absltest.TestCase):

  def test_reward_code_objective_round_trip_and_deserialize(self):
    obj = types.RewardCodeObjective(code="def compute_reward(*args): return 1.")
    self.assertEqual(obj.render_for_prompt(), obj.code)
    self.assertEqual(obj.render_summary(), obj.code)
    self.assertEqual(obj.deduplication_key(), obj.code)

    serialized = obj.to_dict()
    self.assertEqual(serialized, {"kind": "reward_code", "code": obj.code})
    self.assertEqual(types.RewardCodeObjective.from_dict(serialized), obj)
    self.assertEqual(types.Objective.deserialize(serialized), obj)

    with self.assertRaisesRegex(ValueError, "Unknown objective kind"):
      types.Objective.deserialize({"kind": "unknown"})

  def test_agent_data_to_json_serializes_objective_and_arrays(self):
    agent = _make_agent(types.RewardCodeObjective(code="return 1.0"))
    payload = json.loads(agent.to_json())
    self.assertEqual(
        payload["objective"], {"kind": "reward_code", "code": "return 1.0"}
    )
    self.assertEqual(payload["training_output"]["episode_rewards"], [1.0, 2.0])

  def test_require_objective_narrows_or_raises(self):
    expected = types.RewardCodeObjective(code="return 2.0")
    self.assertEqual(
        types.require_objective(_make_agent(expected), types.RewardCodeObjective),
        expected,
    )
    with self.assertRaisesRegex(
        TypeError, "has objective _DummyObjective, expected RewardCodeObjective"
    ):
      types.require_objective(
          _make_agent(_DummyObjective(label="other")),
          types.RewardCodeObjective,
      )


class ObjectiveComponentContractTest(absltest.TestCase):

  def test_enforces_supported_objectives_and_frozen_config_cls(self):
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _BaseCfg:
      name: str = "x"

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _SubCfg(_BaseCfg):
      extra: int = 1

    @dataclasses.dataclass(kw_only=True)
    class _MutableCfg:
      name: str = "x"

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _UnrelatedCfg:
      pass

    class _Family(types.ObjectiveComponent, base_config_cls=_BaseCfg):
      @types.abc.abstractmethod
      def run(self) -> None:
        ...

    class _ValidComponent(
        _Family,
        supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
        config_cls=_SubCfg,
    ):
      def run(self) -> None:
        pass

    _ValidComponent.validate_objective(types.ObjectiveKind.REWARD_CODE)
    _ValidComponent.validate_config(_SubCfg())
    with self.assertRaises(TypeError):
      _ValidComponent.validate_config(_BaseCfg())

    with self.assertRaisesRegex(TypeError, "supported_objectives"):
      class _MissingObjectives(_Family, config_cls=_BaseCfg):  # pylint: disable=unused-variable
        def run(self) -> None:
          pass

    with self.assertRaisesRegex(TypeError, "config_cls"):
      class _MissingConfigCls(  # pylint: disable=unused-variable
          _Family,
          supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
      ):
        def run(self) -> None:
          pass

    with self.assertRaisesRegex(TypeError, "frozen dataclass"):
      class _BadMutable(  # pylint: disable=unused-variable
          _Family,
          supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
          config_cls=_MutableCfg,
      ):
        def run(self) -> None:
          pass

    with self.assertRaisesRegex(TypeError, "must subclass _BaseCfg"):
      class _BadUnrelated(  # pylint: disable=unused-variable
          _Family,
          supported_objectives=(types.ObjectiveKind.REWARD_CODE,),
          config_cls=_UnrelatedCfg,
      ):
        def run(self) -> None:
          pass


if __name__ == "__main__":
  absltest.main()
