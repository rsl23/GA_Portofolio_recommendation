"""Investor-facing fallback built only from the computed explanation context."""


class NarrativeText(str):
    def __new__(cls, text, source="openai", news_context=None, explanation=None):
        obj = super().__new__(cls, text)
        obj.source = source
        obj.news_context = news_context
        obj.explanation = explanation
        return obj


def render_verified_narrative(context):
    from .portfolio_explanation import build_portfolio_explanation, render_explanation_text
    return render_explanation_text(build_portfolio_explanation(context))
