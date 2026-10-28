# Upstream implementation

- Project: Hugging Face Diffusers
- Release: v0.35.2
- Revision: `3257c4bc4582ffe0849f4680b5884bfbefe538e7`
- Reference: <https://github.com/huggingface/diffusers/blob/v0.35.2/examples/unconditional_image_generation/train_unconditional.py>
- License: Apache License 2.0; <https://github.com/huggingface/diffusers/blob/v0.35.2/LICENSE>

The experiment imports the upstream U-Net, DDPM scheduler, EMA helper, and pipeline
serializer. Training follows the example's noise-prediction objective, AdamW,
gradient clipping, and EMA workflow. Local additions are explicit MNIST partitions,
resumable shuffled training order and sampling shards, a Gaussian transition-KL
teacher loss, generation-0 validation, recursive orchestration, and saved-data audits.

Model configuration and experimental protocol are recorded separately in each run.
No pretrained generative weights are used.
