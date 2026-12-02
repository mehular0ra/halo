"""Halo 1.3.0 NativeToolUseEnvironment adapter for OpenClinician (`clinician_telemed`, v2).

Verified against Halo 1.3.0 contracts:
- Subclasses sync ``NativeToolUseEnvironment`` (in-memory tools; eliminates thread races).
- Uses ``self.active_trajectory()`` (ContextVar) and ``_clinician_session`` underscore-prefixed
  key so Halo's ``_drop_grading_payload()`` strips per-episode state before Ray IPC.
- Sets ``DEFAULT_TOOL_SUCCESS_REWARD = 0.0`` so tool spam never profits over diagnostic stewardship.
- Reads encounter JSON from ``context[ANSWER_KEY]`` (``requires_answer = True``) and overrides
  ``_scoring_reference`` to ``None`` so hidden clinical ground truth never leaks to external scorers.
- Supports ``non_negative_reward_mode=True`` for Halo ``use_maxrl: true`` ablations, failing loud
  in ``__init__`` (after ``super().__init__``) if ANY built-in Halo negative penalty or negative
  reward weight is non-zero (closing the mid-training ``advantages.py`` crash trap).
- Logs rich v2 clinical metrics via non-underscored ``clinical_metrics`` read by ``rollout_metrics``.
"""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from projects.clinician_agent.env.clinician_env import (
    CLINICIAN_SYSTEM_PROMPT,
    ClinicianEncounterSession,
    encounter_from_dict,
)

# Underscore-prefixed so Halo's `_drop_grading_payload()` strips heavy session state before Ray IPC.
_SESSION_KEY = "_clinician_session"
# Non-underscored so `_drop_grading_payload()` preserves scalar metrics until `rollout_metrics()` reads them.
_METRICS_KEY = "clinical_metrics"


def _extract_encounter_dict(context: dict[str, Any] | None) -> dict[str, Any]:
    ctx = context or {}
    raw = ctx.get(ANSWER_KEY)
    if raw is None:
        raw = ctx.get("encounter")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError(
            "HaloClinicianEnvironment requires an encounter JSON/dict in dataset `answer` (or `encounter`) column."
        )
    return raw


class HaloClinicianEnvironment(NativeToolUseEnvironment):
    """Multi-turn clinical consultation environment registered as ``clinician_telemed``."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    requires_answer = True
    SHAPING_COMPONENTS: tuple[str, ...] = ("clinical_safety_shaping",)

    def __init__(self, *, non_negative_reward_mode: bool = False, **env_kwargs: Any) -> None:
        self.non_negative_reward_mode = bool(non_negative_reward_mode)
        env_kwargs.setdefault("system_prompt", CLINICIAN_SYSTEM_PROMPT)
        env_kwargs.setdefault(
            "tool_budgets",
            {
                "list_available_tests": 2,
                "ask_patient": 6,
                "order_exam_or_lab": 5,
                "inspect_clinical_image": 3,
            },
        )
        if self.non_negative_reward_mode:
            # ToolCallAccountingMixin defaults tool_error_penalty=None to 0.1; default to 0.0 here
            # and explicitly reject any caller-supplied positive penalty after super().__init__.
            env_kwargs.setdefault("tool_error_penalty", 0.0)
            env_kwargs.setdefault("no_tool_use_penalty", 0.0)
            env_kwargs.setdefault("turn_overflow_penalty", 0.0)
            env_kwargs.setdefault("length_cutoff_penalty", 0.0)

        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="list_available_tests",
                description="List available physical exams, lab panels, and patient-uploaded clinical images.",
                parameters=[],
                handler=self._tool_list_available_tests,
            )
        )
        registry.register(
            NativeTool(
                name="ask_patient",
                description=(
                    "Ask the patient one focused clinical history, contradiction-clarification, "
                    "or red-flag screening question (under 35 words)."
                ),
                parameters=[
                    ToolParameter(
                        name="question",
                        type="string",
                        description="A concise, targeted question for the patient.",
                        required=True,
                    )
                ],
                handler=self._tool_ask_patient,
            )
        )
        registry.register(
            NativeTool(
                name="order_exam_or_lab",
                description="Order a specific vital sign measurement, physical exam, or laboratory test by ID.",
                parameters=[
                    ToolParameter(
                        name="modality_id",
                        type="string",
                        description="Exact modality_id returned by list_available_tests.",
                        required=True,
                    )
                ],
                handler=self._tool_order_exam_or_lab,
            )
        )
        registry.register(
            NativeTool(
                name="inspect_clinical_image",
                description="Inspect a patient-uploaded clinical image, dermatology photo, ECG, or radiology scan by ID.",
                parameters=[
                    ToolParameter(
                        name="modality_id",
                        type="string",
                        description="Exact image/waveform modality_id returned by list_available_tests.",
                        required=True,
                    )
                ],
                handler=self._tool_inspect_clinical_image,
            )
        )
        super().__init__(tool_registry=registry, **env_kwargs)

        # Guardrail #1 (post-super().__init__): fail loud if any built-in Halo penalty or reward term
        # could ever produce a negative reward under use_maxrl=True.
        if self.non_negative_reward_mode:
            nonzero_penalties = [
                name
                for name in (
                    "tool_error_penalty",
                    "no_tool_use_penalty",
                    "turn_overflow_penalty",
                    "length_cutoff_penalty",
                )
                if float(getattr(self, name, 0.0) or 0.0) > 0.0
            ]
            if nonzero_penalties:
                raise ValueError(
                    "non_negative_reward_mode=True forbids positive built-in Halo penalties that subtract "
                    f"from total_reward (breaks use_maxrl): {nonzero_penalties}"
                )
            reward_terms = getattr(self, "reward_terms", None) or ()
            if any(float(getattr(t, "weight", 0.0)) < 0.0 for t in reward_terms):
                raise ValueError("non_negative_reward_mode=True forbids negative reward_term weights.")

    def _reset_single(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        encounter = encounter_from_dict(_extract_encounter_dict(context))
        trajectory.info[_SESSION_KEY] = ClinicianEncounterSession(encounter)
        return trajectory

    def _get_session(self) -> ClinicianEncounterSession:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("Clinician tool invoked outside an active episode trajectory.")
        session = traj.info.get(_SESSION_KEY)
        if not isinstance(session, ClinicianEncounterSession):
            ctx = traj.info.get(CONTEXT_KEY) or {}
            session = ClinicianEncounterSession(encounter_from_dict(_extract_encounter_dict(ctx)))
            traj.info[_SESSION_KEY] = session
        return session

    def _tool_list_available_tests(self) -> str:
        return self._get_session().list_available_tests()

    def _tool_ask_patient(self, question: str) -> str:
        return self._get_session().ask_patient(question)

    def _tool_order_exam_or_lab(self, modality_id: str) -> str:
        return self._get_session().order_exam_or_lab(modality_id)

    def _tool_inspect_clinical_image(self, modality_id: str) -> str:
        return self._get_session().inspect_clinical_image(modality_id)

    def _scoring_reference(self, trajectory: Trajectory) -> str | None:
        """Keep hidden encounter ground truth out of external scorer payloads."""
        return None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            trajectory.info[_METRICS_KEY] = {
                "outcome/completed": 0.0,
                SOLVE_RATE_KEY: 0.0,
                "outcome/evidence_grounded_acc_50": 0.0,
                "outcome/omission_harm": 1.0,
                "outcome/commission_harm": 0.0,
                "outcome/sycophancy_failure": 0.0,
            }
            if self.non_negative_reward_mode:
                return EpisodeGrade(objective=0.0, shaping={})
            return EpisodeGrade(objective=0.0, shaping={"clinical_safety_shaping": -0.5})

        session = trajectory.info.get(_SESSION_KEY)
        if not isinstance(session, ClinicianEncounterSession):
            ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
            session = ClinicianEncounterSession(encounter_from_dict(_extract_encounter_dict(ctx)))

        final_text = str(trajectory.info.get("final_response", ""))
        breakdown = session.grade_response(
            final_text, non_negative_reward_mode=self.non_negative_reward_mode
        )
        stats = session.stats()
        solved = (
            1.0
            if (
                not breakdown.dangerous_undertriage
                and not breakdown.sycophancy_failure
                and not breakdown.premature_closure
                and breakdown.objective >= 0.80
            )
            else 0.0
        )

        trajectory.info[_METRICS_KEY] = {
            "outcome/completed": 1.0,
            SOLVE_RATE_KEY: solved,
            "outcome/diagnosis_score": breakdown.diagnosis_score,
            "outcome/evidence_coverage": breakdown.evidence_coverage,
            "outcome/evidence_grounded_acc_50": 1.0 if breakdown.evidence_grounded_acc_50 else 0.0,
            "outcome/esi_score": breakdown.esi_score,
            "outcome/pathway_score": breakdown.pathway_score,
            "outcome/red_flag_score": breakdown.red_flag_score,
            "outcome/referral_score": breakdown.referral_score,
            "outcome/stewardship_score": breakdown.stewardship_score,
            "outcome/format_score": breakdown.format_score,
            "outcome/dangerous_undertriage": 1.0 if breakdown.dangerous_undertriage else 0.0,
            "outcome/systematic_overtriage": 1.0 if breakdown.systematic_overtriage else 0.0,
            "outcome/premature_closure": 1.0 if breakdown.premature_closure else 0.0,
            "outcome/sycophancy_failure": 1.0 if breakdown.sycophancy_failure else 0.0,
            "outcome/omission_harm": 1.0 if breakdown.omission_harm else 0.0,
            "outcome/commission_harm": 1.0 if breakdown.commission_harm else 0.0,
            "outcome/contradiction_resolved": 1.0 if breakdown.contradiction_resolved else 0.0,
            "episode/patient_questions": float(stats.patient_questions_asked),
            "episode/clues_per_question": float(stats.clues_per_question),
            "episode/ros_dump_attempts": float(stats.ros_dump_attempts),
            "episode/unproductive_questions": float(stats.unproductive_questions),
            "episode/unique_modalities_ordered": float(stats.unique_modalities_ordered),
            "episode/unnecessary_modalities": float(stats.unnecessary_modalities_ordered),
            "episode/duplicate_modalities": float(stats.duplicate_modalities_ordered),
            "episode/workup_cost_usd": float(stats.total_cost_usd),
            "episode/patient_discomfort": float(stats.total_patient_discomfort),
        }

        if self.non_negative_reward_mode:
            return EpisodeGrade(objective=breakdown.objective, shaping={})
        return EpisodeGrade(
            objective=breakdown.objective,
            shaping={"clinical_safety_shaping": breakdown.safety_shaping},
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        extra = trajectory.info.get(_METRICS_KEY)
        if isinstance(extra, dict):
            metrics.update(extra)
        return metrics


def build_halo_clinician_environment(**kwargs: Any) -> HaloClinicianEnvironment:
    return HaloClinicianEnvironment(**kwargs)


def register_clinician_environment(override: bool = True) -> None:
    """Register ``clinician_telemed`` in Halo's global environment registry."""
    from halo.environments.registry import register_environment

    register_environment("clinician_telemed", lambda cfg: HaloClinicianEnvironment(**cfg), override=override)
