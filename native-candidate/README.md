# Arete native Particle Sliders

Fresh native jobs use the particle-joint2-r16-v1 recipe on core 0.18.1 (0fcc428a) with ParticleGAN 0.18.1, preset unified_v20, sigma 0.15 and RAW weights. Every native hybrid attention projection gets its own rank-16, alpha-8 down, router and up, and all of them route through one shared width-384 mixing net and one 256 × 4 cloud. Both ordinary attention and the recurrent attention layers use their actual local projection shapes. The joint comparator critic (width 128) reads the candidate with the matched target and neutral for each last-token response and scores exactly zero when the candidate is the target. Use `examples/native-config.json` with the model and data paths, or call `arete_native.lifecycle.training_config(cohort, **options)`. The Anima V2 paired profile (`anima-2b-v2`) stays selectable as an archived cohort; its RAW and FULL files from before this change open with the [pre-joint2 revision](https://github.com/HyperGAN/arete-particle-sliders/tree/bfcc12e/native-candidate), because the receipt and model identity bind the product sources. The reduced native CPU test checks two updates, exact FULL continuation and RAW replay for both profiles. The measured pretrained learning rates below belong to the [earlier source-locked cohort](https://github.com/HyperGAN/arete-particle-sliders/tree/a31e229556566418d097c4c68f761aeec5238ca3).

## Earlier native results


This separate `arete_native` project implements the full native Arete27B
training/RAW/finished-text route. **Nine distinct tiny native CPU software cases
are Root-adopted: eight retained passes plus one corrected generation case.**
Only the failed generation case was run again; the eight passing cases were
not replayed. [Portable actual evidence](https://github.com/HyperGAN/arete-particle-sliders/blob/6ec2e7199c31bfd22876fa6312db02bb388a3180/native-candidate/evidence/cpu-nine-distinct-qualification.json)
retains both attempts, original artifact names/bytes/SHA256, exact versions and
scope. Separately retained actual pretrained27B/two-GPU RAW32 execution and native text
now support a [completed provisional LR comparison](../docs/finished-output-learning-rates.md):
G0.012 +1.0 versus G0.001 zero, two equal cases and separate passing catastrophic
guards. `trait_qualified:false`, no package-default/global optimum or released
weights. These later results do not broaden the nine tiny CPU cases themselves.

Historical evidence and artifacts retain their original provenance.

## Native route and exact sources

Model: [`NousResearch/Arete-27B`](https://huggingface.co/NousResearch/Arete-27B/tree/108f0afbdcfaa1ceeda4a635004304dfff6d4da2),
revision `108f0afbdcfaa1ceeda4a635004304dfff6d4da2`. Its pinned model lock covers
32 files, including18 BF16 shards, total54,743,825,646 bytes. Fresh anonymous
official API metadata confirms public/ungated access and every existing lock
size/LFS SHA/Git blob identity. No pretrained model weights were consumed by these CPU checks; later staging/native execution is separate evidence.

Serialized architecture is the official `Qwen3_5ForConditionalGeneration`:
64 text layers (48 gated-linear attention +16 full attention), full hidden
width5120, original vocabulary and vision tower. The primary model/config and
[Transformers5.15 Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/v5.15.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
are used; no older/different model fallback. Only the same304 language attention
Linears are adapted. Vision, MLPs, embeddings, recurrent/convolution parameters,
normalizations and output head stay frozen.

In the earlier rank-8 cohort, shared core 0.16.0 at `317e0c1c1a234db5d440ab3fad97f50b62e0a04b` owns the ParticleGAN 0.16.0 stock Unified v17 game,
optimizers, exact FULL/RNG/optimizer restoration and native RAW artifacts. The
product explicitly declares `penalty_input_domain='continuous'`; the training
response is the complete final native AR-token5120 state, with the same frozen
neutral state plus four native context coordinates as conditioning. No width
projection, truncation, field reshape, readout substitute or custom loss occurs.

That cohort’s routed implementation is explicit in its own source/profile;
there is no dependency on removed historical Fibo/HNDL helpers. It preserves
rank8/alpha8, one original128×4 bank, Kaiming down/zero-up and Arete's original
unit-Normal bank law. This is a new cohort, not a compatibility claim for old
Arete HNDL checkpoints. See [source notices](THIRD-PARTY-NOTICES.md).

## Explicit placement and initialization

`single_placement('cpu'|'cuda:0'|'cuda:1')` gives a declared single-device route.
`two_device_placement()` gives a complete literal map: vision/embed/rotary and
layers0–31 on logicalcuda0; layers32–63, norm and head on logicalcuda1. It uses
whole official decoder/vision boundaries. Root owns actual two-GPU leases,
per-device caps/admission and cleanup; source metadata is not that admission.
There is no auto/balanced placement, quantization, disk or CPU weight offload.

All added FP32 branches, the single bank and critic stay on cuda1. The unchanged
shared `TinyParticleProjection` moves the entire host input to its branch device
and the entire delta back, retaining differentiable copies and original
Parameters. The final native state is copied to the PG device without changing
coordinates. Explicit nested device descriptors ensure core RNG guards cover
both GPUs. The loader checks the actual whole-parameter placement. Native
Accelerate `AlignDevicesHook` wrappers are preserved, not bypassed; only the
exact non-offloading wrapper around a plain original Linear is admitted.

`open_training(config, resume=...)` passes fresh/restore intent before model
construction and optimizers. Fresh construction binds host RMS/zero-up draws to
the declared seed, then applies the explicit per-component QR/R2 helper.
Pretrained parameters are never initialized. Restore validates the original
receipt and does not call that helper. RAW inference restores receipt metadata
and loads the exact current adapter/bank weights, with no teacher/critic/game or
fresh helper. Every weight-EMA path is refused; `ema_decay=None` is required.
Literal `lr`, `d_lr_mult`, `prior_lr_mult` go unchanged to the shared recipe;
defaults are official recipe defaults, never an optimized Arete claim.

## CPU-qualified runtime and native use

`runtime-candidate.json` records the actual CPU-qualified software scope:
Python3.12/Torch2.9.1/Transformers5.15.0/Accelerate1.15.0, exact core41f / archived ParticleGAN.
The [portable evidence](https://github.com/HyperGAN/arete-particle-sliders/blob/6ec2e7199c31bfd22876fa6312db02bb388a3180/native-candidate/evidence/cpu-nine-distinct-qualification.json) records
all actual distribution versions. The original prospective runtime plan is
retained as a clearly historical [snapshot](https://github.com/HyperGAN/arete-particle-sliders/blob/6ec2e7199c31bfd22876fa6312db02bb388a3180/native-candidate/evidence/runtime-plan-before-qualification.json).
Use a separate compatible environment; do not upgrade or relabel historical
prefixes. No old CPU cases/proofs need replaying merely for publication.
Install the current paired runtime from the repository root in a fresh
Python 3.12 environment. The subproject pins ParticleGAN 0.18.1 and its
shared core commit and verifies the installed core source hashes.

```sh
python -m pip install ./native-candidate
```

For fresh runs, `arete-native-slider train` saves the per-update FULL
checkpoints before final calibration. Export v2 delivers `RAW.pt` and
`RAW.pt.export-v2.json`. Keep those together for generation. For continuation,
use the matching `FULL-*.pt` file and adjacent `.export-policy.json`, which bind the
training state and export policy. Earlier unmarked resumes keep their RAW policy.

Open source-bound FULL and RAW files with the revision and pins that produced
them. [ParticleGAN 0.16.2 paired runtime](https://github.com/HyperGAN/arete-particle-sliders/tree/dcc07718fedddd3d4e37b72b5c31915510e892ce/native-candidate)

This is a public installation recipe, not an instruction to rerun already
completed qualification or to allocate the full pretrained model. The actual
CPU environment versions are retained in the evidence; fresh platform installs
still require their own dependency review.


The nine cases exercise real small random Qwen3.5 forward/backward/generation,
original Parameter ownership, fresh/restore/RAW mechanics, explicit dispatch
hooks and native5120 continuous admission. They do not execute the full27B or
actual two-GPU model. Later retained execution uses the exact32-file staged model and separately owned
full native forward/backward/RAW/text; its scoped choices and limits are recorded
in the linked guide. Do not replay completed software or native proofs.

```python
from arete_native.contracts import two_device_placement
from arete_native.lifecycle import open_training
from particle_sliders.lifecycle import SessionConfig
# Load examples/native-config.json and set actual model/training paths.
# For an owned two-GPU entry, replace options['placement'] with this exact map:
placement = two_device_placement()
```

The installed `arete-native-slider` has `check`, `train` and `generate` commands.
`check` is allocation-free. `examples/native-config.json` and `examples/rows.jsonl`
show literal configuration and matched messages; paths are explicit placeholders,
not private machine paths or invented staged files. `train --config ... --output
NEW_DIRECTORY --stop-after 2` checkpoints every committed update and exports
RAW. It stops at the requested count within the fixed total horizon; no automatic
continuation/promotion exists. Exact continuation supplies the original config
and FULL via `--resume`; RAW cannot resume training.

`generate --artifact RAW.pt --local-options LOCAL.json --request REQUEST.json
--output NEW.txt` uses the original checkpoint tokenizer/template, explicit
thinking choice, native cached autoregressive generation and both native stop
IDs. Local options contain only `model_dir` and the exact `placement`. Output is
actual decoded generated token IDs, with native tags/EOS retained and a metadata
sidecar. A fresh per-call `GenerationConfig` explicitly sets greedy `do_sample=False`,
`use_cache=True`, single beam/sequence and output/length/sampling fields while
retaining the checkpoint native BOS/EOS/PAD IDs. It passes no obsolete
`use_model_defaults` argument. The corrected case checks the resolved config
against hostile inherited defaults; each inference call preserves CPU/all-owned-CUDA RNG.
A context too long is refused, never truncated. OFF/ON differ only by slider
strength using matched seed/request; no response-vector rendering occurs.

To schedule a strictly opened native RAW session, call
`arete_native_scheduling.generate(session, ids=ids, step_gains=gains,
max_new_tokens=len(gains), strength=nominal_strength)`. The first gain applies
to prompt prefill. Later gains apply to the cached evaluations, stopping at
native EOS. The output sidecar records the effective strengths actually used.
The pretrained effect comparison is pending.

For opt-in activation-dependent generation from the same strict owner, see
[Arete adaptive strength](../docs/adaptive-strength.md).

The code publication itself is separate from later retained training/measurements.
Use the [current guide](../docs/finished-output-learning-rates.md) for exact rates,
source-bound artifact limits, fresh versus restore and completed comparisons.
No ordinary hosted Generate or released weights are claimed.

## Merge Arete native adapters

Install this package with `pip install ".[merge]"`. Create one safetensors file containing the independently routed sources and their signed strengths.

```sh
particle-slider-merge --model arete-llm --slider first.pt 0.75 --slider second.pt -0.4 --out merged.safetensors
```

Pass the result to the usual `arete-native-slider generate --artifact merged.safetensors` command with its local options, request and output. Historical RAW files require their original installed backend and base. Outer strength zero bypasses the merged effect. This exact representation retains the native parameter banks and uses approximately their combined storage.
