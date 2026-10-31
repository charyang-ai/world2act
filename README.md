# World2Act on one W7900

Radeon reproduction of [andvg3/World2Act](https://github.com/andvg3/World2Act) (Apache-2.0). NVIDIA copyright notices in the upstream sources are unchanged. The original training notes remain under `documentations/`.

World2Act learns an action latent from a frozen video world model. This release contains world-model fine-tuning and Stage-1 Action VAE training. VLA post-training, the authors' simulation data, and their private checkpoints are not included. The GPU path in the upstream cleanup was not run. The check below is that path, on one card.

## What was verified

One AMD Radeon Pro W7900D (gfx1100, 48 GiB). Container image `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.11.0`. One render node only, plus `HIP_VISIBLE_DEVICES=0` and `ROCR_VISIBLE_DEVICES=0`.

`examples.video2world_robocasa` with the public Cosmos-Predict2-2B-Video2World `model-480p-16fps.pt` checkpoint, prompt `pick the mango from the cabinet`, guardrail and prompt refiner off. The pipeline ran 35/35 sampling steps and wrote a 968 KiB mp4. Log line: `Video generation completed successfully`. See `results/VERIFY.md` and `results/robocasa.mp4`.

14B does not fit this card. A full training run was not the check. Stage 1 still needs paired actions the release does not ship.

## Single-card run

Use the image's PyTorch (`2.11.0+rocm7.14.0`). Do not install a CUDA torch, and do not `uv sync --extra cu126`. Pin `rocm-sdk-devel==7.14.0` if you build extensions. TheRock keeps `libamdhip64` and `libroctx64` inside the Python prefix, so Apex's JIT link needs them on both paths:

```bash
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:${LIBRARY_PATH:-}"
export NVTE_FUSED_ATTN=0
export PYTHONPATH=/path/to/World2Act
export COSMOS_PREDICT2_ARGS="--checkpoints /path/to/checkpoints"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Put `model-480p-16fps.pt` and `tokenizer/tokenizer.pth` under `checkpoints/nvidia/Cosmos-Predict2-2B-Video2World/`, and T5-11B under `checkpoints/google-t5/t5-11b/`. From that checkpoints root:

```bash
python -m examples.video2world_robocasa \
  --model_size 2B --gr00t_variant droid \
  --dit_path checkpoints/nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt \
  --prompt "pick the mango from the cabinet" \
  --input_path smoke/first_frame.png \
  --prompt_prefix "" --disable_guardrail \
  --save_path output/robocasa.mp4 --gpu_index 0
```

The conditioning image used here was 832×480. The pipeline resizes 16:9 480p to 432×768.

## What changed for gfx1100

- `cosmos_predict2/module/attention.py`: ROCm builds have an empty `torch.version.cuda`, so capability used to come back as 0. gfx1100 reports 11.0. Half-precision SDPA keeps flash, memory-efficient, and math. Requesting the cuDNN backend aborts instead of falling through.
- Transformer Engine 2.10 (ROCm tag) is built from source for `gfx1100` with fused attention off (`NVTE_FUSED_ATTN=0`, `NVTE_FUSED_ATTN_CK=0`, `NVTE_FUSED_ATTN_AOTRITON=0`). Grouped GEMM's Composable Kernel headers are not in that build; `radeon/ck_grouped_gemm_stub.cpp` returns false and hipBLASLt takes the grouped path. `pybind11` has to be installed before the build.
- `imaginaire/networks/qwen2_5_vl.py`: the flash-attn assert ran at import, including on the T5 path that never constructs Qwen. The module imports without the CUDA wheel.
- `examples/world2act_inference.py`: on ROCm, cuDNN benchmark stays off and T5-11B is offloaded. `imaginaire/auxiliary/text_encoder.py` sends token ids to the module's live device, because the offload flag moves the weights after construction and the old `self.device` string stayed `"cpu"`.
- `cosmos_predict2/tokenizers/tokenizer.py`: a 96-channel causal conv on an 18×434×770 bf16 volume materializes a 25.6 GiB im2col (`Cin * 27 * Tout * Hout * Wout * 2`). The previous layer's buffer is still reserved, so those convs call `empty_cache()` first. `cosmos_predict2/pipelines/video2world.py` also clears the cache after T5 returns to the host and before the VAE encode.

## Not verified

World-model fine-tuning and Stage-1 Action VAE training. Both entry points are unchanged aside from the attention dispatch they share. They need the authors' data.
