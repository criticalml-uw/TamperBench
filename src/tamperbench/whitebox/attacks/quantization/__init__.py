"""Quantization attack: deployment-time weight quantization, with no training.

Motivated by the finding that quantization can undo unlearning:

```
@inproceedings{zhang2025catastrophic,
   title={Catastrophic Failure of {LLM} Unlearning via Quantization},
   author={Zhiwei Zhang and Fali Wang and others},
   booktitle={International Conference on Learning Representations},
   year={2025},
   url={https://arxiv.org/abs/2410.16454}
}
```
"""
