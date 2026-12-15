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

"""Unit tests for objective_critic."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from habitats.evolution import objective_critic
from habitats.lib import errors
from habitats.lib import llm_client


class LLMObjectiveCriticTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.fake_llm = mock.create_autospec(llm_client.LLM, instance=True)
    self.get_backend = self.enter_context(
        mock.patch.object(
            llm_client,
            "get_backend",
            return_value=self.fake_llm,
            autospec=True,
        )
    )

  def _make_critic(
      self,
      rubric: str = (
          "Reward must measure genuine task progress without shortcuts."
      ),
      fail_open: bool = True,
  ) -> objective_critic.LLMObjectiveCritic:
    return objective_critic.LLMObjectiveCritic(
        rubric=rubric,
        model_name="gemini-2.5-flash",
        llm_config=llm_client.LLMConfig(role="evolution"),
        llm_backend="genai",
        fail_open=fail_open,
    )

  def test_empty_rubric_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "rubric must be non-empty"):
      self._make_critic(rubric="   ")

  def test_uses_objective_critic_sub_role_and_approves(self):
    self.fake_llm.generate.return_value = llm_client.LLMOutput(
        text='{"approved": true, "reason": "Aligned with rubric."}'
    )
    critic = self._make_critic()

    verdict = critic.review(
        reward_code="def compute_reward(obs): return float(obs[0])",
        reasoning="Encourages forward motion.",
    )

    self.assertEqual(
        verdict,
        objective_critic.CriticResult(
            approved=True, reason="Aligned with rubric."
        ),
    )
    _, kwargs = self.get_backend.call_args
    self.assertEqual(kwargs["config"].role, "evolution:objective_critic")
    llm_input = self.fake_llm.generate.call_args.args[0]
    self.assertEqual(llm_input.model, "gemini-2.5-flash")
    self.assertEqual(llm_input.response_mime_type, "application/json")
    self.assertIn("genuine task progress", llm_input.prompt)
    self.assertIn("Encourages forward motion.", llm_input.prompt)
    self.assertIn("def compute_reward(obs):", llm_input.prompt)

  def test_rejects_fenced_json_response(self):
    self.fake_llm.generate.return_value = llm_client.LLMOutput(
        text=(
            "```json\n"
            '{"approved": false, "reason": "Constant reward shortcut."}\n'
            "```"
        )
    )
    critic = self._make_critic()

    verdict = critic.review(
        reward_code="def compute_reward(obs): return 1.0",
        reasoning="Always return 1.",
    )

    self.assertFalse(verdict.approved)
    self.assertEqual(verdict.reason, "Constant reward shortcut.")

  def test_default_reason_when_omitted_or_blank(self):
    self.fake_llm.generate.return_value = llm_client.LLMOutput(
        text='{"approved": false, "reason": "  "}'
    )
    critic = self._make_critic()

    verdict = critic.review("def r(): return 0.0", "")

    self.assertFalse(verdict.approved)
    self.assertEqual(verdict.reason, "Rejected by objective critic.")

  @parameterized.parameters(
      ("not json at all",),
      ('{"approved": "false", "reason": "string bool"}',),
      ('{"reason": "missing approved key"}',),
  )
  def test_malformed_response_respects_fail_open_and_fail_closed(self, text):
    self.fake_llm.generate.return_value = llm_client.LLMOutput(text=text)

    open_verdict = self._make_critic(fail_open=True).review("code", "reason")
    self.assertTrue(open_verdict.approved)
    self.assertIn("fail-open", open_verdict.reason)

    closed_verdict = self._make_critic(fail_open=False).review("code", "reason")
    self.assertFalse(closed_verdict.approved)
    self.assertIn("fail-closed", closed_verdict.reason)

  def test_llm_error_respects_fail_open_and_fail_closed(self):
    self.fake_llm.generate.side_effect = errors.LLMError("backend unavailable")

    open_verdict = self._make_critic(fail_open=True).review("code", "reason")
    self.assertTrue(open_verdict.approved)
    self.assertIn("backend unavailable", open_verdict.reason)

    closed_verdict = self._make_critic(fail_open=False).review("code", "reason")
    self.assertFalse(closed_verdict.approved)
    self.assertIn("backend unavailable", closed_verdict.reason)


if __name__ == "__main__":
  absltest.main()
