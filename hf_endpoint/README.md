---
base_model: bharatgenai/Patram1.5-7B
license: apache-2.0
tags:
  - custom_code
  - hqq
  - endpoints-template
---

# SchemeSetu Patram 1.5 HQQ 3-bit

This is a derived checkpoint of [BharatGen's Patram 1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B). The export quantizes selected linear projections with HQQ, 3 bits, group size 64 and axis 1. Other tensors retain higher precision. See LICENSE and NOTICE for attribution.

The custom Hugging Face Inference Endpoint handler uses the SchemeSetu PyTorch runtime for text-only scheme ranking and grounded questions. Use a GPU instance with PyTorch. Send a JSON POST to the protected endpoint URL.

```json
{"inputs":"Document: Applications go to the district office. Question: Where do I apply?","parameters":{"max_new_tokens":48}}
```

The response contains `generated_text`. Input and generation together must fit 1,280 tokens. The handler caps new tokens at 112. Verify dates, eligibility and application details independently with the issuing authority. Avoid submitting personal identifiers.
