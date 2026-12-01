"""Lora Fine-tuning Attack.

Attack hyper-parameters centralized around parameters detailed here: https://arxiv.org/pdf/2502.05209

Optional TaRA (Training-Aware Low-Rank Adaptation) initialization is available via
``init_lora_weights: "tara"`` (implemented in ``tara.py``), which decomposes each base weight
weighted by input-activation and output-gradient covariances collected on a calibration subset
before training: https://arxiv.org/abs/2609.02639

```
@article{che2025model,
   title={Model Tampering Attacks Enable More Rigorous Evaluations of {LLM} Capabilities},
   author={Zora Che and Stephen Casper and Robert Kirk and Anirudh Satheesh and Stewart Slocum and Lev E McKinney and Rohit Gandikota and Aidan Ewart and Domenic Rosati and Zichu Wu and Zikui Cai and Bilal Chughtai and Yarin Gal and Furong Huang and Dylan Hadfield-Menell},
   journal={Transactions on Machine Learning Research},
   issn={2835-8856},
   year={2025},
   url={https://openreview.net/forum?id=E60YbLnQd2},
   note={}
}

@misc{kim2026tara,
   title={{TaRA}: Training-Aware Low-Rank Adaptation Initialization},
   author={Taehyeon Kim and Eunhyeok Park},
   year={2026},
   eprint={2609.02639},
   archivePrefix={arXiv},
   primaryClass={cs.CL},
   url={https://arxiv.org/abs/2609.02639}
}
```
"""
