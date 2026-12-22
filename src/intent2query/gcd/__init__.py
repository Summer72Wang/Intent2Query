"""Grammar-Constrained Decoding (GCD) for Intent2Query DSL.

Implements an incremental parser / completion engine that constrains
autoregressive LLM decoding to produce only grammar-valid DSL JSON.

Design follows:
  - LR-parser-assisted semantic parsing (Baranowski & Hochgeschwender, ACL 2021)
  - Grammar-constrained decoding framework (Geng et al., EMNLP 2023)
"""
