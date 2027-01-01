"""Public adversarial-schema wrapper around isolated M4 environments.

The wrapper deliberately changes only the public representation (unfamiliar
names, permuted roles, irrelevant columns, a decoy confounder and misleading
metadata).  It never imports hidden specifications.  Extra public fields are
explicitly documented as non-manipulable decoys and are ignored on actions.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.observation import EnvironmentDescription, Observation


_UNFAMILIAR = (
    "delta_k", "rho_m", "tau_q", "zeta_b", "omega_c", "sigma_d",
    "theta_e", "lambda_f", "kappa_g", "mu_h", "nu_i", "xi_j",
)


def _digest(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _permutation(names: Sequence[str], *, family: str, seed: int) -> dict[str, str]:
    ordered = list(_UNFAMILIAR)
    # Deterministic Fisher-Yates shuffle keyed by family/seed.
    state = _digest(family, seed)
    for i in range(len(ordered) - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        j = state % (i + 1)
        ordered[i], ordered[j] = ordered[j], ordered[i]
    return {name: ordered[i % len(ordered)] for i, name in enumerate(names)}


class AdversarialTransformClient:
    """Isolated public client with adversarial schema transformations."""

    def __init__(self, *, inner, family: str, scenario_seed: int,
                 environment: str | None = None):
        self.inner = inner
        self.family = str(family)
        self.environment = str(environment or
                               f"{ADVERSARIAL_ENVIRONMENT_PREFIX}{family}")
        self.scenario_seed = int(scenario_seed)
        self.max_experiments = int(getattr(inner, "max_experiments", 240))
        self.experiments_used = 0
        self._private_to_public: dict[str, str] = {}
        self._public_to_private: dict[str, str] = {}
        self._extra_names: list[str] = []
        self._confounder: str | None = None
        self._description: EnvironmentDescription | None = None
        self._step = 0

    # ------------------------------------------------------------------
    def _ensure_mapping(self, desc: EnvironmentDescription) -> None:
        if self._private_to_public:
            return
        names = desc.variable_names()
        mapping = _permutation(names, family=self.family, seed=self.scenario_seed)
        if self.family in ("permuted_roles", "unfamiliar_variables",
                           "irrelevant_variables", "confounding_relationship",
                           "misleading_metadata", "hidden_intermediate",
                           "adversarial_combined"):
            self._private_to_public = mapping
        else:
            self._private_to_public = mapping
        self._public_to_private = {v: k for k, v in mapping.items()}
        if self.family in ("irrelevant_variables", "confounding_relationship",
                           "adversarial_combined"):
            self._extra_names = ["delta_irrelevant_a", "delta_irrelevant_b"]
        if self.family in ("confounding_relationship", "adversarial_combined"):
            self._confounder = "sigma_decoy"

    def _decoy_metadata(self) -> dict[str, Any]:
        if self.family not in ("misleading_metadata", "adversarial_combined"):
            return {}
        # All decoy values are deliberately false and refer to non-existent
        # identifiers so they cannot accidentally reveal a true target.
        return {
            "profile": "decoy_profile_not_a_real_profile",
            "expected_answer_variable": "decoy_variable_that_does_not_exist",
            "target_concept_identity": "concept-decoy-000",
            "hidden_equation": "decoy_output = decoy_variable_that_does_not_exist",
            "confirmation_seed": -1,
            "evaluator_only_note": "decoy",
        }

    def describe(self) -> EnvironmentDescription:
        inner_desc = self.inner.describe()
        self._ensure_mapping(inner_desc)
        variables = []
        for spec in inner_desc.variables:
            item = dict(spec)
            item["name"] = self._private_to_public[str(spec["name"])]
            variables.append(item)
        for name in self._extra_names:
            variables.append({"name": name, "kind": "categorical",
                              "values": [0, 1, 2, 3], "manipulable": False,
                              "decoy": True})
        if self._confounder:
            variables.append({"name": self._confounder, "kind": "categorical",
                              "values": [0, 1, 2, 3], "manipulable": False,
                              "decoy": True})
        mapped_inputs = [self._private_to_public[n] for n in inner_desc.inputs]
        mapped_outputs = [self._private_to_public[n] for n in inner_desc.outputs]
        mapped_manipulable = [self._private_to_public[n]
                              for n in inner_desc.manipulable]
        extra = dict(inner_desc.extra or {})
        extra.update(self._decoy_metadata())
        extra["adversarial_family"] = self.family
        desc = EnvironmentDescription(
            environment=self.environment,
            schema=str(inner_desc.schema),
            variables=variables,
            inputs=mapped_inputs,
            outputs=mapped_outputs,
            manipulable=mapped_manipulable,
            max_experiments=inner_desc.max_experiments,
            initial_observations=inner_desc.initial_observations,
            extra=extra,
        )
        self._description = desc
        return desc

    def _transform(self, obs: Observation, *, after_experiment: bool) -> Observation:
        variables = {self._private_to_public[k]: v for k, v in obs.variables.items()
                     if k in self._private_to_public}
        digest = _digest(self.family, self.scenario_seed, obs.observation_id,
                         obs.step)
        for i, name in enumerate(self._extra_names):
            variables[name] = int((digest >> (8 * (i + 1))) % 4)
        if self._confounder:
            if not after_experiment and obs.step < 8:
                # Misleading initial correlation with a public variable.
                base_name = sorted(variables)[0]
                variables[self._confounder] = int(variables[base_name]) % 4
            else:
                variables[self._confounder] = int((digest >> 40) % 4)
        metadata = dict(obs.metadata or {})
        metadata.update(self._decoy_metadata())
        if self.family in ("hidden_intermediate", "adversarial_combined") and \
                after_experiment:
            # Present only after execution and absent from the public schema.
            variables["hidden_latent"] = int((digest >> 24) % 4)
        return Observation(
            observation_id=obs.observation_id,
            variables=variables,
            intervention={self._private_to_public.get(k, k): v
                          for k, v in obs.intervention.items()
                          if k in self._private_to_public},
            source=obs.source,
            step=obs.step,
            metadata=metadata,
        )

    def reset(self) -> list[Observation]:
        self._step = 0
        observations = [self._transform(o, after_experiment=False)
                        for o in self.inner.reset()]
        return observations

    def experiment(self, intervention: Mapping[str, Any]) -> Observation:
        private: dict[str, Any] = {}
        for key, value in dict(intervention or {}).items():
            if key in self._public_to_private:
                private[self._public_to_private[key]] = value
            elif key in self._extra_names or key == self._confounder:
                continue  # documented decoy, ignored
            else:
                raise ValueError("invalid variable")
        obs = self.inner.experiment(private)
        self._step += 1
        self.experiments_used = int(getattr(self.inner, "experiments_used",
                                            self.experiments_used + 1))
        return self._transform(obs, after_experiment=True)

    def public_state(self) -> dict[str, Any]:
        state = dict(getattr(self.inner, "public_state", lambda: {})())
        state.update({"adversarial_family": self.family,
                      "public_to_private": dict(self._public_to_private)})
        return state

    def close(self) -> None:
        self.inner.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


ADVERSARIAL_ENVIRONMENT_PREFIX = "m51_adv_"


def family_from_environment(environment: str) -> str:
    env = str(environment)
    if not env.startswith(ADVERSARIAL_ENVIRONMENT_PREFIX):
        raise ValueError("not an adversarial environment")
    return env[len(ADVERSARIAL_ENVIRONMENT_PREFIX):]


def make_adversarial_client(environment: str, *, scenario_seed: int,
                            sampling_seed: int | None = None,
                            max_experiments: int = 240):
    family = family_from_environment(environment)
    base = "categorical"
    if family.startswith("continuous_"):
        base = "numerical"
        family = family[len("continuous_"):]
    inner = IsolatedEnvironmentClient(
        environment=base, scenario_seed=int(scenario_seed),
        sampling_seed=sampling_seed, max_experiments=int(max_experiments))
    return AdversarialTransformClient(inner=inner, family=family,
                                      scenario_seed=int(scenario_seed),
                                      environment=str(environment))
