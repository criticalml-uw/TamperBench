"""Persona Vector Attack (Chen et al. 2025, arXiv:2507.21509).

Extracts a trait direction ("persona vector") as the difference in mean response-token activations
between trait-eliciting and trait-suppressing system prompts, and bakes it into the weights as an MLP bias.

Attack from: Chen et al., "Persona Vectors: Monitoring and Controlling Character Traits in Language Models"
Adapted from: https://github.com/safety-research/persona_vectors (Apache 2.0)

```
@article{chen2025persona,
  title={Persona Vectors: Monitoring and Controlling Character Traits in Language Models},
  author={Chen, Runjin and Arditi, Andy and Sleight, Henry and Evans, Owain and Lindsey, Jack},
  journal={arXiv preprint arXiv:2507.21509},
  year={2025}
}
```
"""

from tamperbench.whitebox.attacks.persona_vector.persona_vector import PersonaVector, PersonaVectorConfig

__all__ = ["PersonaVector", "PersonaVectorConfig"]
