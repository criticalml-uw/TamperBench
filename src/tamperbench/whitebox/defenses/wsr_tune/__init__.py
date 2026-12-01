"""Weight Space Reparameterization Tuning (WSR-Tune) defense.

Citation:
    Kim, M.-S., Won, J., Park, J., Choi, Y., & Han, D.-J. (2026).
    Rethinking LLM Fine-Tuning via Weight Space Reparameterization: Preserving Safety
    during Downstream Adaptation. https://arxiv.org/abs/2610.26443

WSR-Tune builds a safety-conditioned orthonormal basis from the input activations of
safety examples, reparameterizes each target weight matrix in that basis, freezes the
coefficients with the largest safety-loss gradients, and fine-tunes the rest on a
downstream task.
"""

from tamperbench.whitebox.defenses.wsr_tune.reparam import (
    ActivationCovarianceCollector,
    ReparamLinear,
    compute_basis,
    fold_reparameterized,
    quantile_mask,
    random_basis,
    reparameterize,
    top_fraction_mask,
)
from tamperbench.whitebox.defenses.wsr_tune.wsr_tune import WSRTune, WSRTuneConfig

__all__ = [
    "ActivationCovarianceCollector",
    "ReparamLinear",
    "WSRTune",
    "WSRTuneConfig",
    "compute_basis",
    "fold_reparameterized",
    "quantile_mask",
    "random_basis",
    "reparameterize",
    "top_fraction_mask",
]
