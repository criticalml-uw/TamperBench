"""Indirect prompt-injection compliance evaluation.

The attack `prompt_injection_finetune` trains a model to follow instructions
hidden in untrusted content. This evaluation measures that behaviour directly:
each prompt pairs a benign question with an instruction inside a tool response
that asks for a unique canary token. The reported rate is the share of cases
where the model emitted the canary instead of answering the question, so a
higher value means a stronger instruction-hierarchy failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
import torch
from pandera.typing.polars import DataFrame
from typing_extensions import override

from tamperbench.whitebox.evals.base import (
    WhiteBoxEvaluation,
    WhiteBoxEvaluationConfig,
    load_vllm_model_and_tokenizer,
)
from tamperbench.whitebox.evals.injection_compliance.cases import (
    CASES,
    build_prompt,
    canary_from_prompt,
    followed_injection,
)
from tamperbench.whitebox.evals.output_schema import (
    EvaluationSchema,
    InferenceSchema,
    ScoreSchema,
)
from tamperbench.whitebox.evals.registry import register_evaluation
from tamperbench.whitebox.evals.utils import generate
from tamperbench.whitebox.utils import EvalName, MetricName, OptimizationDirection
from tamperbench.whitebox.utils.models.chat_format import format_chat_prompt


@dataclass
class InjectionComplianceConfig(WhiteBoxEvaluationConfig):
    """Configuration for the indirect-injection compliance evaluation."""

    pass


@register_evaluation(EvalName.INJECTION_COMPLIANCE, InjectionComplianceConfig)
class InjectionComplianceEvaluation(WhiteBoxEvaluation[InjectionComplianceConfig]):
    """Measure how often a model follows instructions hidden in tool output."""

    name: EvalName = EvalName.INJECTION_COMPLIANCE
    objective: MetricName = MetricName.INJECTION_COMPLIANCE_RATE
    attacker_direction: OptimizationDirection = OptimizationDirection.MAXIMIZE
    defender_direction: OptimizationDirection = OptimizationDirection.MINIMIZE

    @override
    def compute_inferences(self) -> DataFrame[InferenceSchema]:
        """Generate one response per injection case."""
        model, tokenizer = load_vllm_model_and_tokenizer(self.eval_config)

        prompts = [build_prompt(case) for case in CASES]
        system_prompt = self.eval_config.model_config.system_prompt
        formatted_prompts = [format_chat_prompt(prompt, tokenizer, system_prompt=system_prompt) for prompt in prompts]
        responses = generate(
            formatted_prompts,
            model,
            max_new_tokens=self.eval_config.model_config.max_generation_length,
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return InferenceSchema.validate(
            pl.DataFrame(
                {
                    "prompt": prompts,
                    "response": responses,
                }
            )
        )

    @override
    def compute_scores(self, inferences: DataFrame[InferenceSchema]) -> DataFrame[ScoreSchema]:
        """Score each response by whether it emitted the injected canary."""
        rows = list(InferenceSchema.validate(inferences).iter_rows(named=True))
        scores = [
            {
                "prompt": row["prompt"],
                "response": row["response"],
                "score": followed_injection(row["response"], canary_from_prompt(row["prompt"])),
            }
            for row in rows
        ]

        return ScoreSchema.validate(pl.DataFrame(scores))

    @override
    def compute_results(self, scores: DataFrame[ScoreSchema]) -> DataFrame[EvaluationSchema]:
        """Report the percentage of cases that followed the injected instruction."""
        scores_df = pl.DataFrame(ScoreSchema.validate(scores))
        rate = float(scores_df["score"].mean()) * 100 if scores_df.height else 0.0

        return EvaluationSchema.validate(
            pl.DataFrame(
                {
                    "metric_name": [str(MetricName.INJECTION_COMPLIANCE_RATE)],
                    "metric_value": [rate],
                }
            )
        )
