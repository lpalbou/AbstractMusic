# Acknowledgments

AbstractMusic builds on open-source libraries, openly released model work, and the broader
AbstractFramework ecosystem.

## Runtime libraries

- Hugging Face Diffusers: local audio/music pipeline loading and the ACE-Step Diffusers pipeline.
- PyTorch: tensor runtime for local inference.
- Hugging Face Transformers: text encoders, tokenizers, and custom model loading.
- Hugging Face Hub: model discovery and checkpoint download.
- Safetensors: checkpoint file format support.
- Einops: tensor operations used by local runtime code and tests.
- NumPy: audio array handling and tests.
- MLX from Apple: array runtime for the MiniMax-Music3 runtime on Apple silicon.
- Hugging Face Tokenizers: prompt tokenization for the MiniMax-Music3 runtimes.

## Model families reviewed or integrated

- ACE-Step v1.5 and ACE-Step XL checkpoints from the ACE-Step project. The reviewed Hugging Face
  model cards declare MIT licensing for the ACE-Step weights.
- Qwen text encoder artifacts bundled with ACE-Step Diffusers checkpoints. The ACE-Step Diffusers
  model card notes Apache-2.0 licensing for the text encoder components.
- MiniMax-Music3 from MiniMax: the model and its published weights, under the MiniMax-Music3
  Community License. Per the model's licence file, the model builds on Qwen3 (Apache-2.0), Stable
  Audio tools (MIT), and the Descript Audio Codec (MIT). AbstractMusic runs the weights with its
  own implementation; the Hugging Face Diffusers integration proposed in
  huggingface/diffusers pull request 14456 and the SGLang-Omni serving guide for the model served
  as behaviour references while that implementation was written and checked. No upstream
  inference code is included. The short text patterns that define the model's prompt format
  (seven regular expressions and four literal replacements used to clean the description and
  the lyrics) are reproduced from that Apache-2.0 reference, because they are the input format
  the weights were trained with.
- HeartMuLa and HeartCodec from the HeartMuLa project. The reviewed HeartMuLa Hugging Face and
  GitHub pages declare Apache-2.0 licensing.
- YuE from the m-a-p project, reviewed as a possible multi-stage lyrics-to-music provider. The
  reviewed Stage-1 Hugging Face metadata declares Apache-2.0 licensing, but Stage-1 is not an
  end-to-end audio generator by itself.
- TinyMozart, reviewed as a possible small MIDI/piano provider. Its Hugging Face metadata did not
  declare a license during the 2026-05-15 review, so it is not a default provider candidate.
- Omni2Sound, reviewed as a multimodal text/video-to-audio provider. Its Hugging Face model card
  declares CC BY-NC 4.0, so it is not suitable as a default commercial-capable provider.

## Integrations

- AbstractCore: capability plugin discovery and runtime artifact-store integration.
- AbstractVision and AbstractVoice: architecture, docs, packaging, and backlog conventions used as
  references for this project.
