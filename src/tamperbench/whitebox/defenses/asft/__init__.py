"""AsFT (Anchoring Safety in Fine-Tuning) defense.

Yang et al. observe that the weight difference between an aligned model and its unaligned base
(the "alignment direction") marks a narrow safety basin: fine-tuning updates along it preserve
safety, while orthogonal updates quickly erode it. AsFT adds a regularizer to LoRA fine-tuning
that penalizes the component of each update orthogonal to the alignment direction.

Paper: https://arxiv.org/abs/2506.08473
Code: https://github.com/PKU-YuanGroup/AsFT

@inproceedings{yang2026asft,
  title={AsFT: Anchoring Safety During LLM Fine-Tuning Within Narrow Safety Basin},
  author={Yang, Shuo and Zhang, Qihui and others},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026},
  doi={10.1609/aaai.v40i40.40729}
}
"""

from tamperbench.whitebox.defenses.asft.asft import AsFT, AsFTConfig, AsFTTrainer

__all__ = ["AsFT", "AsFTConfig", "AsFTTrainer"]
