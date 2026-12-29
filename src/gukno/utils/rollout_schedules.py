from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp


RolloutSchedule = tuple[int, ...]


def ordered_compositions(total_steps: int) -> tuple[RolloutSchedule, ...]:
    """Return every ordered composition of ``total_steps``.

    The longest uninterrupted latent block is returned first. For example,
    ``ordered_compositions(3)`` returns ``(3,)``, ``(2, 1)``, ``(1, 2)``,
    and ``(1, 1, 1)``.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")

    def build(remaining: int) -> list[RolloutSchedule]:
        if remaining == 0:
            return [()]
        return [
            (first_block, *suffix)
            for first_block in range(remaining, 0, -1)
            for suffix in build(remaining - first_block)
        ]

    return tuple(build(total_steps))


def _validate_schedules(
    schedules: Sequence[Sequence[int]],
    *,
    total_steps: int,
) -> tuple[RolloutSchedule, ...]:
    normalized: list[RolloutSchedule] = []
    for schedule in schedules:
        normalized_schedule = tuple(int(block) for block in schedule)
        if not normalized_schedule:
            raise ValueError("Rollout schedules must contain at least one block.")
        if any(block <= 0 for block in normalized_schedule):
            raise ValueError("Every rollout block length must be positive.")
        if sum(normalized_schedule) != total_steps:
            raise ValueError(
                f"Rollout schedule {normalized_schedule} has "
                f"{sum(normalized_schedule)} steps; expected {total_steps}."
            )
        if normalized_schedule not in normalized:
            normalized.append(normalized_schedule)
    if not normalized:
        raise ValueError("At least one rollout schedule is required.")
    return tuple(normalized)


def parse_rollout_compositions(
    value: str | Sequence[Sequence[int]] | None,
    *,
    total_steps: int,
) -> tuple[RolloutSchedule, ...]:
    """Parse configured physical/latent rollout block compositions.

    An empty value preserves the legacy fixed-block rollout. ``"all"``
    generates every ordered composition. Explicit schedules use commas within
    a schedule and semicolons between schedules, such as
    ``"3;2,1;1,2;1,1,1"``.
    """
    if value is None or value == "":
        return ()
    if not isinstance(value, str):
        return _validate_schedules(value, total_steps=total_steps)

    normalized = value.strip().lower()
    if not normalized:
        return ()
    if normalized == "all":
        return ordered_compositions(total_steps)

    schedules: list[RolloutSchedule] = []
    for encoded_schedule in value.split(";"):
        encoded_schedule = encoded_schedule.strip()
        if not encoded_schedule:
            raise ValueError(
                "Empty rollout schedule. Separate non-empty schedules with ';'."
            )
        try:
            schedule = tuple(
                int(block.strip())
                for block in encoded_schedule.split(",")
            )
        except ValueError as exc:
            raise ValueError(
                "Rollout compositions must be 'all' or positive integers "
                "separated as '3;2,1;1,2;1,1,1'."
            ) from exc
        schedules.append(schedule)
    return _validate_schedules(schedules, total_steps=total_steps)


def parse_rollout_composition_weights(
    value: str | Sequence[float] | None,
    *,
    num_schedules: int,
) -> tuple[float, ...]:
    """Parse and normalize weights for configured rollout compositions.

    An empty value assigns equal weight to every schedule. Explicit weights use
    commas and follow the schedule order in ``rollout_compositions``.
    """
    if num_schedules <= 0:
        if value is None or value == "":
            return ()
        raise ValueError(
            "Rollout composition weights require rollout compositions."
        )

    if value is None or value == "":
        weights = (1.0,) * num_schedules
    elif isinstance(value, str):
        try:
            weights = tuple(
                float(weight.strip())
                for weight in value.split(",")
                if weight.strip()
            )
        except ValueError as exc:
            raise ValueError(
                "Rollout composition weights must be comma-separated numbers."
            ) from exc
    else:
        weights = tuple(float(weight) for weight in value)

    if len(weights) != num_schedules:
        raise ValueError(
            f"Received {len(weights)} rollout composition weights for "
            f"{num_schedules} schedules."
        )
    if any(weight < 0.0 for weight in weights):
        raise ValueError("Rollout composition weights must be non-negative.")
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("At least one rollout composition weight must be positive.")
    return tuple(weight / total for weight in weights)


def rollout_schedule_label(schedule: Sequence[int]) -> str:
    return "x".join(str(block) for block in schedule)


def sample_rollout_cut_mask(
    key,
    *,
    total_steps: int,
    policy: str,
    uninterrupted_probability: float = 0.25,
    stepwise_probability: float = 0.25,
):
    """Sample decode/re-encode boundaries for one rollout composition."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if policy not in {"uniform", "stratified"}:
        raise ValueError("policy must be 'uniform' or 'stratified'.")
    if uninterrupted_probability < 0.0 or stepwise_probability < 0.0:
        raise ValueError("Rollout sampling probabilities must be non-negative.")
    if uninterrupted_probability + stepwise_probability > 1.0:
        raise ValueError(
            "Uninterrupted and stepwise probabilities must sum to at most one."
        )
    if total_steps == 1:
        return jnp.zeros((1,), dtype=jnp.bool_)

    category_key, cuts_key = jax.random.split(key)
    random_cuts = jax.random.bernoulli(
        cuts_key,
        0.5,
        shape=(total_steps - 1,),
    )
    if policy == "uniform":
        cuts = random_cuts
    else:
        random_probability = (
            1.0 - uninterrupted_probability - stepwise_probability
        )
        category = jax.random.categorical(
            category_key,
            jnp.log(
                jnp.asarray(
                    [
                        uninterrupted_probability,
                        stepwise_probability,
                        random_probability,
                    ]
                )
                + 1e-12
            ),
        )
        cuts = jnp.where(
            category == 0,
            jnp.zeros_like(random_cuts),
            jnp.where(
                category == 1,
                jnp.ones_like(random_cuts),
                random_cuts,
            ),
        )
    return jnp.concatenate([cuts, jnp.zeros((1,), dtype=jnp.bool_)])
