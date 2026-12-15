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

"""Tersoff potential setup, domain specs, and state types for JAX-MD."""

from collections.abc import Callable, Mapping
import dataclasses
import types

from flax import struct
import jax
import jax.numpy as jnp
from jax_md import energy
from jax_md import quantity
from jax_md import simulate
from jax_md import space
from jax_md import units
import numpy as np

ArrayFn = Callable[..., jax.Array]
SimFn = Callable[..., simulate.NVTLangevinState]

TEMP_INIT_K = 1000.0
MIN_BOX_LEN = 6.0
MAX_BOX_LEN = 25.0

_DT_FS = 0.5
_PICOSECONDS_PER_FEMTOSECOND = 1e-3
_THERMOSTAT_TAU_STEPS = 50.0
_MAX_FORCE_NORM = 1000.0

# Tersoff (1989) Carbon parameters in LAMMPS metal units
# (J. Tersoff, Phys. Rev. B 39, 5566 (1989); Erratum PRB 41, 3248 (1990)).
_TERSOFF_PARAMS_BY_DOMAIN: Mapping[str, Mapping[str, float]] = (
    types.MappingProxyType({
        "carbon": types.MappingProxyType({
            "mTf": 3.0,
            "gamma": 1.0,
            "lam3": 0.0,
            "cTf": 38049.0,
            "dTf": 4.3484,
            "hTf": -0.57058,
            "nTf": 0.72751,
            "beta": 1.5724e-7,
            "lam2": 2.2119,
            "B": 346.7,
            "R": 1.95,
            "D": 0.15,
            "lam1": 3.4879,
            "A": 1393.6,
        }),
    })
)


@dataclasses.dataclass(frozen=True)
class MaterialDomainSpec:
  """Atomic topology and physical constants for a JAX-MD Tersoff domain.

  Attributes:
    num_atoms: Number of atoms in the periodic simulation cell (>= 2).
    dimension: Spatial dimensionality of the periodic cell (>= 2).
    mass_amu: Atomic mass in atomic mass units (> 0).
    bond_cutoff_angstrom: Bond distance cutoff in Angstroms (> 0).
    init_density: Initial packing density in atoms / Angstrom^d (> 0).
  """

  num_atoms: int
  dimension: int
  mass_amu: float
  bond_cutoff_angstrom: float
  init_density: float

  def __post_init__(self) -> None:
    if self.num_atoms < 2:
      raise ValueError(f"num_atoms must be >= 2, got {self.num_atoms}.")
    if self.dimension < 2:
      raise ValueError(f"dimension must be >= 2, got {self.dimension}.")
    for name, value in (
        ("mass_amu", self.mass_amu),
        ("bond_cutoff_angstrom", self.bond_cutoff_angstrom),
        ("init_density", self.init_density),
    ):
      if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}.")

  @property
  def action_size(self) -> int:
    """Number of continuous actions: temperature, box lengths, and shears."""
    return 1 + self.dimension + self.dimension * (self.dimension - 1) // 2


_DOMAIN_SPECS: Mapping[str, MaterialDomainSpec] = types.MappingProxyType({
    "carbon": MaterialDomainSpec(
        num_atoms=64,
        dimension=2,
        mass_amu=12.011,
        bond_cutoff_angstrom=1.85,
        init_density=0.30,
    ),
})


def get_domain_spec(domain_name: str) -> MaterialDomainSpec:
  """Returns the registered `MaterialDomainSpec` for `domain_name`.

  Args:
    domain_name: Case-insensitive domain key (e.g., `"carbon"`).

  Raises:
    ValueError: If `domain_name` is not registered.
  """
  spec = _DOMAIN_SPECS.get(domain_name.lower())
  if spec is None:
    raise ValueError(
        f"Unknown domain {domain_name!r}; expected {sorted(_DOMAIN_SPECS)}."
    )
  return spec


@struct.dataclass
class JAXMDPipelineState:
  """On-device JAX PyTree stored in `brax.envs.State.pipeline_state`.

  Attributes:
    sim_state: JAX-MD `NVTLangevinState` (fractional positions, momenta, force).
    box: Upper-triangular float32 cell matrix in Angstroms, shape `(d, d)`.
    temp_kelvin: Scalar float32 Langevin thermostat target temperature in K.
  """

  sim_state: simulate.NVTLangevinState
  box: jax.Array
  temp_kelvin: jax.Array


@dataclasses.dataclass(frozen=True)
class TersoffSystem:
  """Configured JAX-MD Tersoff potential and Langevin integrator callables.

  Attributes:
    domain_name: Lowercase domain identifier.
    spec: Physical and topological specification for the simulated system.
    init_box: Host float32 initial cell matrix of shape `(d, d)` in Angstroms.
    kb_ev_per_k: Boltzmann constant in LAMMPS metal units (eV / K).
    mass: Atomic mass converted to LAMMPS metal units.
    displacement_fn: Periodic minimum-image displacement function.
    energy_fn: Tersoff potential energy callable `energy_fn(pos, box=...)`.
    force_fn: Norm-clipped force callable `force_fn(pos, box=...)`.
    sim_init_fn: Langevin integrator state initializer.
    sim_apply_fn: Single-step Langevin integrator update callable.
  """

  domain_name: str
  spec: MaterialDomainSpec
  init_box: np.ndarray
  kb_ev_per_k: float
  mass: float
  displacement_fn: ArrayFn
  energy_fn: ArrayFn
  force_fn: ArrayFn
  sim_init_fn: SimFn
  sim_apply_fn: SimFn


def build_tersoff_system(
    domain_name: str = "carbon",
    spec: MaterialDomainSpec | None = None,
) -> TersoffSystem:
  """Builds the Tersoff potential and Langevin integrator in metal units.

  Args:
    domain_name: Registered domain key selecting Tersoff parameters and default
      `MaterialDomainSpec` when `spec` is `None`.
    spec: Optional custom `MaterialDomainSpec` overriding topology or density.

  Returns:
    A `TersoffSystem` ready for on-device JAX execution.

  Raises:
    ValueError: If `domain_name` is not registered.
  """
  default_spec = get_domain_spec(domain_name)
  domain_key = domain_name.lower()
  resolved_spec = default_spec if spec is None else spec
  dim = resolved_spec.dimension
  box_volume = resolved_spec.num_atoms / resolved_spec.init_density
  side = min(max(box_volume ** (1.0 / dim), MIN_BOX_LEN), MAX_BOX_LEN)
  # Keep `init_box` on host NumPy; scalar `side` avoids `jnp.linalg.inv`.
  init_box = np.eye(dim, dtype=np.float32) * np.float32(side)
  displacement_fn, shift_fn = space.periodic_general(
      side, fractional_coordinates=True
  )
  # `jax_md.energy.tersoff` indexes parameters by species (`params[0]`).
  raw_params = _TERSOFF_PARAMS_BY_DOMAIN[domain_key]
  params = {k: np.float32(v) for k, v in raw_params.items()}
  energy_fn: ArrayFn = energy.tersoff(displacement_fn, [params])
  metal_units = units.metal_unit_system()
  kb_ev_per_k = float(metal_units["temperature"])
  mass = float(resolved_spec.mass_amu * metal_units["mass"])
  dt_metal = float(_DT_FS * _PICOSECONDS_PER_FEMTOSECOND * metal_units["time"])
  force_fn: ArrayFn = quantity.clipped_force(energy_fn, _MAX_FORCE_NORM)
  # `nvt_langevin` accepts dynamic `kT` and `box` kwargs at runtime.
  gamma = 1.0 / (_THERMOSTAT_TAU_STEPS * dt_metal)
  sim_init_fn, raw_apply = simulate.nvt_langevin(
      force_fn, shift_fn, dt=dt_metal, kT=TEMP_INIT_K * kb_ev_per_k, gamma=gamma
  )

  def sim_apply_fn(
      state: simulate.NVTLangevinState, **kwargs: object
  ) -> simulate.NVTLangevinState:
    next_state = raw_apply(state, **kwargs)
    com = jnp.mean(next_state.momentum, axis=0, keepdims=True)
    return dataclasses.replace(next_state, momentum=next_state.momentum - com)

  return TersoffSystem(
      domain_name=domain_key,
      spec=resolved_spec,
      init_box=init_box,
      kb_ev_per_k=kb_ev_per_k,
      mass=mass,
      displacement_fn=displacement_fn,
      energy_fn=energy_fn,
      force_fn=force_fn,
      sim_init_fn=sim_init_fn,
      sim_apply_fn=sim_apply_fn,
  )
