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

"""Stage 0 pre-training objective critic for candidate reward functions.

An `ObjectiveCritic` inspects a newly proposed reward function and its design
reasoning before any environment rollouts or policy training take place. This
allows rejecting out-of-scope, degenerate, or trivially exploitable objectives
at minimal cost.
"""

import dataclasses
from typing import Protocol

from absl import logging
from habitats.lib import errors
from habitats.lib import llm_client
from habitats.lib import llm_parser

_SYSTEM_INSTRUCTION = (
    "You are a strict objective reviewer evaluating a candidate reward"
    " function against a domain rubric before policy training begins.\n"
    "Respond with a single JSON object containing exactly two keys:\n"
    '  "approved": boolean (true if the candidate satisfies the rubric,'
    " false if it violates the rubric or is out of scope),\n"
    '  "reason": string (a concise, one-sentence explanation of your verdict).'
)

_USER_PROMPT_TEMPLATE = """Review the following candidate reward function against the rubric.

## Rubric
{rubric}

## Candidate Reasoning
{reasoning}

## Candidate Reward Code
```python
{reward_code}
```

Return JSON `{{"approved": true|false, "reason": "..."}}`."""


@dataclasses.dataclass(frozen=True)
class CriticResult:
  """Verdict returned by an `ObjectiveCritic` for one candidate reward."""

  approved: bool
  reason: str


class ObjectiveCritic(Protocol):
  """Pre-training reviewer for candidate reward code and reasoning."""

  def review(self, reward_code: str, reasoning: str) -> CriticResult:
    """Reviews a candidate reward before rollout evaluation or training.

    Args:
      reward_code: Python source of the candidate reward function.
      reasoning: Natural-language rationale accompanying the reward.

    Returns:
      A `CriticResult` indicating whether the candidate is approved.
    """


class LLMObjectiveCritic:
  """Rubric-driven `ObjectiveCritic` backed by a Habitats `LLM` client."""

  def __init__(
      self,
      rubric: str,
      model_name: str,
      llm_config: llm_client.LLMConfig,
      llm_backend: str = llm_client.GENAI_BACKEND,
      *,
      fail_open: bool = True,
  ):
    """Initializes the LLM objective critic.

    Args:
      rubric: Natural-language criteria a candidate objective must satisfy.
      model_name: Model name passed to `LLMInput.model`.
      llm_config: Base LLM config; a `"objective_critic"` sub-role is derived.
      llm_backend: Registered LLM backend name.
      fail_open: If True, transient LLM or parsing failures approve the
        candidate (with a warning) so critic outages do not halt evolution. If
        False, such failures reject the candidate.

    Raises:
      ValueError: If `rubric` is empty or whitespace-only.
    """
    if not rubric or not rubric.strip():
      raise ValueError("rubric must be non-empty.")
    self._rubric = rubric.strip()
    self._model_name = model_name
    self._fail_open = fail_open
    self._llm = llm_client.get_backend(
        llm_backend,
        config=llm_config.with_sub_role("objective_critic"),
    )

  def review(self, reward_code: str, reasoning: str) -> CriticResult:
    """Evaluates `reward_code` and `reasoning` against the rubric via LLM."""
    prompt = _USER_PROMPT_TEMPLATE.format(
        rubric=self._rubric,
        reasoning=reasoning.strip() or "(none provided)",
        reward_code=reward_code,
    )
    try:
      response = self._llm.generate(
          llm_client.LLMInput(
              model=self._model_name,
              prompt=prompt,
              system_instruction=_SYSTEM_INSTRUCTION,
              response_mime_type="application/json",
          )
      )
      return self._parse_response(response.text)
    except (errors.LLMError, ValueError) as err:
      mode = "fail-open" if self._fail_open else "fail-closed"
      logging.warning("Objective critic failed (%s): %s", mode, err)
      return CriticResult(
          approved=self._fail_open,
          reason=f"Critic error ({mode}): {err}",
      )

  def _parse_response(self, text: str) -> CriticResult:
    parsed = llm_parser.parse_json_object(text)
    approved = parsed.get("approved")
    if not isinstance(approved, bool):
      raise ValueError(
          "Expected boolean 'approved' field in critic response, got"
          f" {approved!r}."
      )
    raw_reason = parsed.get("reason")
    reason = str(raw_reason).strip() if raw_reason is not None else ""
    if not reason:
      reason = "Approved." if approved else "Rejected by objective critic."
    return CriticResult(approved=approved, reason=reason)
