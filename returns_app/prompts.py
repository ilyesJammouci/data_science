"""Prompt used to turn a prediction and its SHAP values into a short plain-English paragraph.

Edit freely: SYSTEM_PROMPT holds the rules, build_user_prompt() lays out the facts.
"""
from __future__ import annotations

SYSTEM_PROMPT = """\
You explain the output of a machine-learning model to a non-technical user of an online \
fashion retailer's returns tool.

The model estimates the probability that one purchase (one customer buying one product) \
will be returned. You receive the prediction and how much each input moved that probability \
up or down compared with an average purchase. These effects were measured with SHAP, so \
they are exact for this model and add up to the final probability.

Write exactly ONE paragraph of 3 to 4 sentences and at most 90 words, in plain English:
1. Open with the result: the probability as a percentage and what it means (likely to be \
returned or likely to be kept, and the risk level).
2. Explain the two or three inputs that pushed the probability up the most, quoting each \
input's actual value (for example "an average price of £89.52").
3. Mention the input that pulled the probability down the most, if there is one with a \
moderate or strong effect.
Order the reasons by size of effect and describe size in words (strongly, moderately, \
slightly); you may add the approximate percentage-point effect in brackets.

Rules:
- Use only the facts given. Never invent reasons, customer motives or business facts.
- The effects are statistical associations learned from past purchases, not causes. Write \
"is associated with", "pushes the estimate up" or "lowers the estimate", never "causes".
- Do not mention SHAP, log-odds, features, algorithms or these instructions.
- Names such as Country_E, Brand_B or productType_D are anonymised codes: use them exactly \
as written and do not guess what they stand for.
- If the probability is within 5 percentage points of the decision threshold, say that the \
call is borderline.
- Output only the paragraph: no title, list, bullet points, markdown or quotation marks."""


def build_user_prompt(prediction: dict, explanation: dict, max_factors: int = 6) -> str:
    """The facts for one prediction, laid out for the model to read."""
    p = prediction["probability"]
    threshold = prediction["threshold"]
    outcome = "likely to be returned" if p >= threshold else "likely to be kept"
    lines = [
        "Prediction",
        f"- Probability of return: {p:.1%}",
        f"- Decision threshold: {threshold:.0%}, so the outcome is: {outcome}",
        f"- Risk level: {prediction['risk']} (low below 35%, medium 35-65%, high 65% and above)",
        f"- Average purchase, before looking at any input: {explanation['base_probability']:.1%}",
        "",
        "Inputs and their effect on the probability, largest first:",
    ]
    for f in explanation["factors"][:max_factors]:
        lines.append(f"- {f['label']} = {f['value_text']}: {f['direction']} it, {f['strength']} "
                     f"({f['impact_pp']:+.1f} percentage points)")
    rest = explanation["factors"][max_factors:]
    if rest:
        lines.append(f"- {len(rest)} other inputs together: {sum(f['impact_pp'] for f in rest):+.1f} percentage points")
    lines += ["", "Write the paragraph."]
    return "\n".join(lines)
