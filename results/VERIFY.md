# Single-GPU verification

Upstream entry: `python -m examples.video2world_robocasa`

- GPU: one AMD Radeon Pro W7900D (gfx1100, 48 GiB). The container was given one render node, with `HIP_VISIBLE_DEVICES=0` and `ROCR_VISIBLE_DEVICES=0`.
- Image: `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.11.0` (PyTorch 2.11.0+rocm7.14.0).
- Checkpoint: public `nvidia/Cosmos-Predict2-2B-Video2World` `model-480p-16fps.pt`, plus its tokenizer and T5-11B. Weights are not in this tree.
- Prompt: `pick the mango from the cabinet`
- Conditioning image: 832×480, resized by the pipeline to 432×768.
- Guardrail and prompt refiner: off.
- Sampling: 35/35 rectified-flow steps. After the first step, about 26 seconds each. Generation logged from 2026-10-31T17:32:07Z to 2026-10-31T17:49:05Z.
- Pipeline log: `Video generation completed successfully`
- Output: `results/robocasa.mp4` (968 KiB)

This is the released 2B Video2World inference path. It is not an import check and not a training run. Stage-1 Action VAE training is in the tree and still needs the authors' paired actions, which this release does not ship.
