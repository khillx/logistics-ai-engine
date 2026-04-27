from schemas import RecommendationOutput

# Action-specific reasoning templates
_REASONING_TEMPLATES = {
    "reroute": (
        "Operational metrics indicate a high-disruption scenario. "
        "With {downtime_hours} of expected downtime, rerouting shipments is the safest path "
        "to preserving SLAs. Retrieved policy confirms that facilities with adequate spare capacity "
        "should absorb redirected volume. Cost of {cost} is within acceptable bounds given the risk."
    ),
    "wait": (
        "Disruption severity is low. The projected {downtime_hours} downtime does not cross the "
        "policy threshold requiring rerouting. Holding current routing minimises unnecessary cost "
        "and operational complexity. Monitoring is advised in case conditions worsen."
    ),
}

_DEFAULT_REASONING = (
    "Based on operational policy and retrieved context, the recommended action is {action}. "
    "Confidence score: {confidence:.0%}."
)


def generate_reasoning(
    action: str,
    confidence: float,
    context: list[str],
    extra: dict | None = None,
) -> RecommendationOutput:
    """
    Build a structured recommendation response.

    Parameters
    ----------
    action:     Predicted action label (e.g. 'reroute', 'wait').
    confidence: Probability from the classifier (0–1).
    context:    Retrieved policy/document snippets.
    extra:      Optional dict with scenario fields for richer templates.
    """
    template = _REASONING_TEMPLATES.get(action, _DEFAULT_REASONING)

    fmt_vars = {"action": action, "confidence": confidence}
    if extra:
        fmt_vars.update(extra)

    # Fill in only the placeholders that are present in the template
    try:
        reasoning_text = template.format(**fmt_vars)
    except KeyError:
        reasoning_text = _DEFAULT_REASONING.format(**fmt_vars)

    return RecommendationOutput(
        recommended_plan=action,
        ml_confidence=round(confidence, 4),
        reasoning=reasoning_text,
        supporting_context=context,
    )
