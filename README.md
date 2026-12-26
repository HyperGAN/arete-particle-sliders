# Arete particle sliders

The native 27B trainer defaults to the particle-joint2-r16-v1 recipe (one shared mixing net, joint comparator critic, core 0.18.1) on all supported hybrid-attention projections; the Anima V2 paired recipe remains an archived cohort. [Native installation and run instructions](native-candidate/README.md).


**Calculated memory:** Explicit32/32 split, checkpointed 256-token training: **36/38 GiB GPU / 68 GiB host**. Default 4096-token training without checkpointing has a much larger separate budget. [Full memory ledger and limits](MEMORY.md). These are planning estimates, not measured peaks.

**Current measured guidance — 2026-11-09:** saved native RAW32 **G0.012** is best
tested for cheerful, appreciative tone: **+1.0** versus G0.001 at0.0 across two
equally weighted garden/coast cases, fixed D0.018000000000000002 / bank0.03.
Both checkpoints pass their separate catastrophic guards. The trait instrument
remains provisional (`trait_qualified:false`); no global optimum/default or
released-weight claim. See [the method and actual API how-to](docs/finished-output-learning-rates.md)
and [portable choices/evidence hashes](https://github.com/HyperGAN/arete-particle-sliders/blob/6ec2e7199c31bfd22876fa6312db02bb388a3180/docs/finished-output-rate.json).

The current [native Arete project](native-candidate/README.md) preserves the
original full27B/5120 geometry, fresh-only scoped initialization and RAW/noEMA.
Actual retained pretrained training, exact continuation and finished texts now
exist; the source-publication CPU snapshot below is historical. Saved research
factories/exports remain source-bound, not migrated to a new loader by these docs.

For callers of the Python `backend.generate_raw` helper, use
`arete_particle_sliders.scheduled_text.generate` with the same inputs and an
additional `step_gains` array of length `max_new_tokens`. The first gain
scales prompt prefill. Later gains scale single-token cached evaluations.
The returned receipt ends at the native stop token. Constant-gain parity
passed on the native Qwen3.5 CPU fixture. Pretrained effect is pending.
[Shared qualification guide](https://github.com/HyperGAN/particle-sliders/blob/main/docs/strength-schedules.md)

See [Arete adaptive strength](docs/adaptive-strength.md) for calibrated cached
steering during strict native RAW inference.

## CPU architecture fixture

**Experimental source publication.** Random CPU architecture and tokenizer/software fixtures only. Historical installed suite:22 passed. Full pretrained 27B staging/forward/backward/generation/resume, width5120 profile admission, GPU fit and quality remain unqualified.

See [PUBLICATION.md](PUBLICATION.md) for sanitation, lineage and current CPU/CI limits.


Isolated local candidate for `HyperGAN/arete-particle-sliders`, integrating
[NousResearch/Arete-27B](https://huggingface.co/NousResearch/Arete-27B) with the
existing shared particle-slider response, training and inference interfaces.
No remote repository, release, deployment or model weights were created.

The qualified executable profile is a **small random CPU Qwen3.5 architecture
fixture**, not the pretrained 27B model. Native training refuses before model
allocation. Full-model source staging, numerical qualification and scheduler
admission remain prerequisites. These checks establish implementation mechanics;
they do not establish a useful learned effect or text quality.

The product adapts only the host-specific architecture and targets. The pinned
shared core owns the routed HNDL projection, one shared 128×4 particle bank,
rank8/alpha8 branches, ParticleGAN game, optimizers, checkpoint lifecycle and
portable inference artifacts. No shared-core code or existing model product was
modified. The current fixture installs core 0.18.1 at `0fcc428add5f94378cf57e7170c682d20b814b50`,
ParticleGAN 0.18.1 with its stock Unified v20 recipe, the verified HyperGAN HNDL
builder and Transformers 5.15.0. Earlier checkpoints use the recorded environment
from their original source revision.

## Use the qualified fixture

Install into an isolated Python 3.11–3.14 environment with a supported Torch build:

```bash
python -m venv .venv
.venv/bin/python -m pip install '.[test]'
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

The exact local validation runtime used Python 3.12.15, Torch 2.9.1 and
Transformers 5.15.0. The working `.venv` in this checkout borrows existing installed
dependencies through a local `.pth`; it does not change the donor environments.
For a portable installation, install from the pinned dependencies above.

```python
from arete_particle_sliders.binding import config
from particle_sliders.execution.session_worker import deliver_native, save_checkpoint
from particle_sliders.export_v2 import EXPORT_V2
from particle_sliders.response import open_response
from particle_sliders.inference import open_inference

rows = [dict(neutral_ids=[1, 2], positive_ids=[1, 3]),
        dict(neutral_ids=[4, 5], positive_ids=[4, 6])]
with open_response(config(fixture=True, fixture_width=16,
                          steps=4, checkpointing=True), rows=rows) as session:
    session.train()
    save_checkpoint(session, 'training.pt', EXPORT_V2)
    artifact = 'adapter.pt'
    deliver_native(session, artifact, checkpoint='training.pt', policy=EXPORT_V2)
with open_inference(artifact, operation='response') as inference:
    response = inference.response(ids=[1, 2], strength=0.5)
```

The installed `arete-cpu-fixture` training profile is discoverable through the
shared `particle-slider` command and supports periodic checkpoints and exact
resume. `examples/fixture.json` provides explicit token rows. These are numerical
hidden-state responses, not a claim of generated-language quality. The positive
teacher receives positive context; the student always receives neutral context.
Signed strengths are mechanically supported; strength 0 bypasses every branch
exactly. Strength calibration remains unmeasured.

Training keeps `ema_decay=None`. The delivered `adapter.pt` uses Export v2
on the live weights and carries a matching `.export-v2.json` receipt.
The FULL packet retains the optimizer and original training weights.

## Architecture and native loading

The pinned model revision is `108f0afbdcfaa1ceeda4a635004304dfff6d4da2`.
Its actual config is `Qwen3_5ForConditionalGeneration`, with a vision tower and
a 64-layer text decoder:48 gated linear-attention and 16 full-attention layers.
The model card calls the starting model Qwen3.8; the serialized architecture is
Qwen3.5. Do not use a plain Qwen3 attention adapter or assume ordinary q/k/v
projections in every layer.

The target walk validates all layers before changing any forwards. It wraps 304
unique language-only Linears:

- Full attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- Gated linear attention: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`,
  `out_proj`.

Vision, MLPs, embeddings, output head, normalization, convolution and recurrent
state parameters stay frozen. Float32 branch parameters remain separate from a
potential bf16 base. Attach/close restores original forwards, modes and gradient
flags; repeated attachment fails without modifying an existing slider.

`backend.verify_staged(path)` streams hashes for every official snapshot file,
including all 18 shards, against `model.lock.json`. `backend.load_staged(path)`
performs this verification and uses the official conditional-generation class,
local files only, `trust_remote_code=False`, eager attention and explicit dtype.
No quantized loading, device sharding or pretrained execution is qualified here.
The loader is an explicit utility; the fixture training profile never calls it.

`backend.encode_chat` uses the checkpoint's own tokenizer/template, explicitly
selects thinking, requests token IDs rather than Transformers5's default mapping,
and adds the native generation prompt. Thinking defaults to off. Native pad ID
is 248044 and generation stops on 248046 or 248044. `backend.generate_raw` keeps
the current raw branch active throughout native cached autoregressive generation
and preserves the base generation configuration. It was checked on the random
architecture fixture, not on pretrained 27B weights.

## Evidence and remaining work

See [VALIDATION.md](VALIDATION.md) for exact passed checks, earlier corrected test
failures, commands and exclusions. The full native config was constructed on
meta and all 304 target names matched the official safetensors index. No actual
27B parameter tensor was allocated. The official tokenizer and both thinking
modes were separately exercised; tokenizer files are not bundled in this repo.

The official checkpoint has 27,356,728,560 bf16 parameters:
54,713,457,120 tensor bytes (about50.96GiB), before runtime memory, activations,
attention/recurrent caches, adapter gradients, critic and optimizer state.
An apparent free GPU or an old scheduler receipt is not admission. No capacity
claim or training-memory estimate has been validated by execution.

Native hidden width 5120 also requires the shared core's explicitly supported
continuous-domain ParticleGAN source profile. The fixture release runtime must
not truncate or reshape native hidden states to bypass that gate. Before
enabling a native training cohort: stage and verify the full pinned snapshot,
qualify that exact source/profile runtime, check native forward/backward and RAW
save/reload numerics, obtain fresh admission from the deployment owner and existing scheduler, then run
bounded qualification. Preserve all unrelated workload priorities, stops, holds
and existing leases; this source publication grants no execution admission.

This repository publishes source only. No pretrained training, learned-slider
quality evaluation, LR search, deployment or weight publication is established.
See PUBLICATION.md for the sanitized snapshot lineage and validation boundary.

## Sources and licenses

Product code is MIT, adapted from the established local Gemma binding; the
original notice is retained in `LICENSE` and adaptation details in
`PROVENANCE.json`. The model is Apache-2.0. Its original license, model card,
config, generation config, chat template, tokenizer metadata and weight index are
preserved in `model-source/`; the repository listing contained no separate
NOTICE file. Model weights and datasets are not redistributed.

Earlier candidate and finished-output evidence remain available in the [archived source](https://github.com/HyperGAN/arete-particle-sliders/tree/6ec2e7199c31bfd22876fa6312db02bb388a3180).

The native Arete package provides the core merge command for compatible trained RAWs. See its [installation and inference instructions](native-candidate/README.md).
