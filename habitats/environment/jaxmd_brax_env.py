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

"""On-device JAX-MD Brax environment for vectorized GPU PPO rollouts."""

from collections.abc import Iterable, Sequence
import dataclasses
from typing import Any, cast, override

from brax import envs as brax_envs
from dm_env import specs
from habitats.environment import jaxmd_controls
from habitats.environment import jaxmd_observables
from habitats.environment import jaxmd_physics
from habitats.environment import jaxmd_renderer
import jax
import jax.numpy as jnp
from jax_md import simulate
import numpy as np

DEFAULT_MD_SUBSTEPS = 50


class JAXMDBraxEnv(brax_envs.Env):
  """On-device JAX-MD Brax environment supporting vectorized GPU PPO.

  Attributes:
    domain_name: Registered lowercase domain key (e.g., `"carbon"`).
    spec: Physical and topological specification for the simulated system.
  """

  def __init__(
      self,
      domain_name: str = "carbon",
      spec: jaxmd_physics.MaterialDomainSpec | None = None,
      md_substeps: int = DEFAULT_MD_SUBSTEPS,
      control_bounds: jaxmd_controls.ControlBounds = (
          jaxmd_controls.DEFAULT_CONTROL_BOUNDS
      ),
  ):
    """Initializes the instance.

    Args:
      domain_name: Registered domain key selecting Tersoff parameters and
        default `MaterialDomainSpec` when `spec` is `None`.
      spec: Optional custom `MaterialDomainSpec` overriding topology or density.
      md_substeps: Positive number of Langevin MD sub-steps per RL step.
      control_bounds: Physical limits and rate bounds for thermostat/box steps.

    Raises:
      ValueError: If `md_substeps <= 0` or `domain_name` is unregistered.
    """
    if md_substeps <= 0:
      raise ValueError(f"md_substeps must be positive, got {md_substeps}.")
    self._system = jaxmd_physics.build_tersoff_system(domain_name, spec=spec)
    self.domain_name = self._system.domain_name
    self.spec = self._system.spec
    self._md_substeps = md_substeps
    self._control_bounds = control_bounds

  @property
  @override
  def observation_size(self) -> int:
    """Number of scalar descriptors in each observation vector."""
    return len(jaxmd_observables.OBSERVATION_KEYS)

  @property
  @override
  def action_size(self) -> int:
    """Number of continuous control inputs."""
    return self.spec.action_size

  @property
  @override
  def backend(self) -> str:
    """Physics backend identifier."""
    return "jax_md"

  def observation_spec(self) -> specs.BoundedArray:
    """Returns the continuous float32 observation spec for `DmEnvWrapper`."""
    observation_size = self.observation_size
    return specs.BoundedArray(
        shape=(observation_size,),
        dtype=np.float32,
        minimum=np.full((observation_size,), -np.inf, dtype=np.float32),
        maximum=np.full((observation_size,), np.inf, dtype=np.float32),
        name="observation",
    )

  def action_spec(self) -> specs.BoundedArray:
    """Returns the continuous float32 action spec for `DmEnvWrapper`."""
    action_size = self.action_size
    return specs.BoundedArray(
        shape=(action_size,),
        dtype=np.float32,
        minimum=np.full((action_size,), -1.0, dtype=np.float32),
        maximum=np.full((action_size,), 1.0, dtype=np.float32),
        name="action",
    )

  @override
  def reset(self, rng: jax.Array) -> brax_envs.State:
    pos_key, sim_key = jax.random.split(rng)
    init_pos = jaxmd_controls.sample_initial_positions_unit_cube(
        pos_key, self.spec.num_atoms, self.spec.dimension
    )
    bounds = self._control_bounds
    init_lengths = jnp.clip(
        jnp.diag(jnp.asarray(self._system.init_box, dtype=jnp.float32)),
        bounds.min_box_length,
        bounds.max_box_length,
    )
    init_box = jnp.diag(init_lengths).astype(jnp.float32)
    init_temp = jnp.clip(
        jnp.asarray(jaxmd_physics.TEMP_INIT_K, dtype=jnp.float32),
        bounds.min_temp_k,
        bounds.max_temp_k,
    ).astype(jnp.float32)
    init_kt = init_temp * self._system.kb_ev_per_k
    mass = jnp.asarray(self._system.mass, dtype=jnp.float32)
    sim_state = self._system.sim_init_fn(
        sim_key, init_pos, mass=mass, kT=init_kt, box=init_box
    )
    obs = jaxmd_observables.compute_observations(
        sim_state, init_box, init_temp, self._system
    )
    pipeline = jaxmd_physics.JAXMDPipelineState(sim_state, init_box, init_temp)
    # `brax_envs.State.pipeline_state` is typed `Optional[brax.base.State]`,
    # which carries rigid-body fields unused by our atomistic JAX PyTree.
    return brax_envs.State(
        pipeline_state=cast(Any, pipeline),
        obs=obs,
        reward=jnp.zeros((), dtype=jnp.float32),
        done=jnp.zeros((), dtype=jnp.float32),
    )

  @override
  def step(self, state: brax_envs.State, action: jax.Array) -> brax_envs.State:
    pipeline = cast(jaxmd_physics.JAXMDPipelineState, state.pipeline_state)
    new_temp, new_box = jaxmd_controls.update_temperature_and_box(
        pipeline.temp_kelvin,
        pipeline.box,
        action,
        self.spec.dimension,
        bounds=self._control_bounds,
    )
    kt_metal = jnp.asarray(new_temp * self._system.kb_ev_per_k, jnp.float32)
    # Recompute forces under the deformed cell before starting velocity-Verlet.
    refreshed = dataclasses.replace(
        pipeline.sim_state,
        force=self._system.force_fn(pipeline.sim_state.position, box=new_box),
    )

    def md_substep(
        _: int, sim_state: simulate.NVTLangevinState
    ) -> simulate.NVTLangevinState:
      return self._system.sim_apply_fn(sim_state, kT=kt_metal, box=new_box)

    next_sim = jax.lax.fori_loop(0, self._md_substeps, md_substep, refreshed)
    obs = jaxmd_observables.compute_observations(
        next_sim, new_box, new_temp, self._system
    )
    next_pipeline = jaxmd_physics.JAXMDPipelineState(
        next_sim, new_box, new_temp
    )
    return dataclasses.replace(
        state,
        pipeline_state=cast(Any, next_pipeline),
        obs=obs,
        reward=jnp.zeros((), dtype=jnp.float32),
        done=jnp.zeros((), dtype=jnp.float32),
    )

  def render(
      self,
      trajectory: Iterable[jaxmd_physics.JAXMDPipelineState],
      height: int = 240,
      width: int = 320,
  ) -> Sequence[np.ndarray]:
    """Renders a trajectory of `JAXMDPipelineState` snapshots as RGB frames.

    Args:
      trajectory: Iterable of atomistic pipeline states to render.
      height: Output image height in pixels.
      width: Output image width in pixels.

    Returns:
      Sequence of `(height, width, 3)` uint8 RGB image arrays.
    """
    return [
        jaxmd_renderer.render_atomic_snapshot(
            pipeline_state.sim_state.position,
            pipeline_state.box,
            bond_cutoff=self.spec.bond_cutoff_angstrom,
            height=height,
            width=width,
        )
        for pipeline_state in trajectory
    ]
