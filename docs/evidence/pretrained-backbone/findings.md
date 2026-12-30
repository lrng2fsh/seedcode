# Pretrained code model hardware smoke test

Date: 2026-12-30

- Model: `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0)
- Hardware: NVIDIA GeForce GTX 1060, PyTorch 2.7.1+cu118
- Dependencies installed: `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `huggingface_hub 2.8.0`
- Loaded in FP16 with `use_kernels=False` (the default kernel path requested unavailable `triton` on Windows).
- Load time: 5.72 s; peak CUDA allocated: 953.8 MB.

| Prompt | Output | Result |
|---|---|---|
| `What number comes next in the sequence: 2, 5, 8, 11, 14?` | `17` | correct |
| `What letter comes next in the repeating pattern: abcabcab?` | `c` | correct |
| `Compute 17 * 6.` | `94` | incorrect (`102`) |

This confirms that a small pretrained open-weight code model is usable on the existing GTX 1060 with no API keys and leaves ample VRAM headroom for LoRA. It is only a hardware/inference smoke test, not evidence of task mastery or successful fine-tuning.
