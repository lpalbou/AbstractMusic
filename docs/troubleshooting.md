# Troubleshooting

Use this page for user-visible setup, runtime, and release failures. For model support and license
boundaries, see [models.md](models.md). For the public API, see [api.md](api.md).

## Default remote generation fails with a missing API key

The base install uses the ACE Music remote backend by default. Set `ACEMUSIC_API_KEY`, or pass the
key through host configuration:

```bash
export ACEMUSIC_API_KEY=...
abstractmusic t2m "ambient lo-fi study music" --out out.wav --duration 30
```

The CLI then stops with `ERROR: Missing ACE Music API key. Set ACEMUSIC_API_KEY.` and exit
status 1. `ERROR: ACE Music API request failed: ...` means the endpoint did not answer: check
connectivity and the base URL.

If you use a compatible proxy or self-hosted endpoint, set `ACEMUSIC_BASE_URL` or pass
`--acemusic-base-url`.

## ACE Music returns the wrong duration

ACE-Step OpenRouter-compatible servers support a *tagged mode* where the caption prompt is wrapped
in `<prompt>...</prompt>`. Without tags, some deployments can ignore `audio_config.duration` and
return audio that is longer or shorter than requested.

AbstractMusic uses tagged prompts by default for the ACE Music backend (unless `sample_mode` is
enabled). It also enforces duration **only for WAV outputs** by trimming or padding the returned
WAV to the requested duration.

If you need exact durations, use WAV:

```bash
abstractmusic t2m "ambient lo-fi study music" --duration 25 --format wav --out out.wav
```

If you request `--format mp3` or `--format flac`, duration is provider-controlled and may not
match exactly; prefer a local backend when strict duration matters.

## ElevenLabs Music returns `limited_access` or HTTP 402

The `elevenlabs` backend uses `ELEVENLABS_API_KEY` and only calls ElevenLabs Music endpoints.
If live generation returns HTTP 402 with `limited_access`, the key authenticated but the account
tier does not have Music API access. Upgrade to a Music-enabled paid plan or use another backend:

```bash
export ELEVENLABS_API_KEY=...
abstractmusic --backend elevenlabs t2m "cinematic instrumental synth cue" --format mp3 --out out.mp3 --duration 30
```

## Local generation fails with missing packages

The base package is import-light and does not install heavy model runtimes. Install the backend
extra you plan to use:

```bash
pip install "abstractmusic[acestep]"
```

For local development:

```bash
python -m pip install -e ".[acestep,test]"
```

Verify the CLI sees the backend:

```bash
abstractmusic --backend acestep t2m "short ambient synth loop" --out out.wav --duration 10
```

## AbstractCore discovery lists no music providers

`available_providers(...)` reports only providers that can run right now. A provider is left out
when its runtime extra is not installed, when its weights are not in the Hugging Face cache, or when
its remote API does not answer. Ask the same capability object for `provider_details(...)`, which
reports every provider along with the reason it is unusable:

```python
for item in capability.provider_details(task="text_to_music"):
    print(item["provider_id"], item["usable"], item["status"], item["metadata"]["reason"])
```

Match the reported `status` to the fix:

| `status` | Meaning | Fix |
| --- | --- | --- |
| `not-installed` | The optional runtime extra is missing. | `pip install "abstractmusic[acestep]"` (or the provider's own extra) |
| `no-local-weights` | The runtime is installed, but no model is downloaded (or a download is incomplete; the reason says so). | Download a model id from `metadata.models` |
| `no-loadable-weights` | The only cached checkpoints use a repository layout the backend cannot load. | Download the Diffusers-layout variant named in `metadata.reason` |
| `incompatible-model` | The configured `music_model_id` is known to be unloadable by any pipeline. | Configure a Diffusers-layout model id |
| `not-configured` | No API key for a remote provider. | Set `ACEMUSIC_API_KEY` or `ELEVENLABS_API_KEY` |
| `unauthorized` | The API rejected the key. | Check the key and its account entitlements |
| `unreachable` | The endpoint did not answer within 5 seconds. | Check connectivity, base URL, and any proxy |
| `unavailable` | The provider returned a server error. | Retry later; check the provider's status page |

`metadata.cached_models` lists which of the provider's models are already downloaded, and
`metadata.models` lists everything it supports, so you can see what is available to fetch.

If a model looks downloaded but still reports `no-local-weights`, the cached copy is incomplete —
a sharded checkpoint missing some of its shards is reported as not ready, because loading it would
start a large download. Check a specific model id directly:

```bash
python -c "from abstractmusic.availability import hf_cache_root, is_model_cached; print(hf_cache_root(), is_model_cached('ACE-Step/acestep-v15-xl-turbo-diffusers'))"
```

If that prints `False` for a model you expect, re-run the download to completion. See
[Architecture](architecture.md#discovery-boundary) for how availability is determined.

## ACE-Step downloads or cache access fails

The local `acestep` backend uses Hugging Face model weights. It does not accept local ACE-Step
source-tree paths or checkpoint-directory overrides. Confirm the model is accessible from the
standard Hugging Face cache:

```bash
python - <<'PY'
from huggingface_hub import model_info
print(model_info("ACE-Step/acestep-v15-xl-turbo-diffusers").id)
PY
```

If the machine is offline, populate the Hugging Face cache before running generation.

## Apple MPS returns non-finite audio or falls back to CPU

On Apple hardware, the local ACE-Step backend tries PyTorch MPS first. The automatic
dtype policy avoids fp16 denoising on MPS because it can overflow during transformer inference on
some local stacks. AbstractMusic prefers MPS bfloat16 when supported, then MPS float32, and only
falls back to CPU float32 if MPS still returns invalid audio.

To force CPU directly:

```bash
abstractmusic --backend acestep --device cpu t2m "ambient music" --out out.wav --duration 10
```

## Output sounds like wind or noise instead of music

The guided ACE-Step XL checkpoints (`acestep-v15-xl-sft-diffusers`,
`acestep-v15-xl-base-diffusers`) can collapse into wind/whoosh-like sweeps when conditioned on
long template captions. Short raw prompts work reliably. Check and fix:

- Do not pass `--enhance-prompt` with XL sft/base checkpoints; template caption expansion is the
  known trigger, and the planner warns (`caption_expansion_on_caption_sensitive_model`) when you
  override it. (With the turbo checkpoint, `--enhance-prompt` is safe and can help.)
- Long-form structure maps and `--auto-lyrics` avoid the known trigger on these checkpoints: the
  registry marks them caption-sensitive, so the deterministic planner renders those captions
  compactly (your prompt plus the section map, no template prose) and records
  `compact_caption_for_caption_sensitive_model`. This removes the caption shape that failed at
  30 seconds; it is not a separate quality guarantee. An injected LLM text planner owns its own
  caption content — a long planner caption on a sensitive checkpoint is recorded as
  `long_planner_caption_on_caption_sensitive_model` in provenance rather than rewritten.
- Confirm what actually reached the model with `--print-plan`.
- Generation metadata reports the screen verdict: `audio_stats.probably_noise_texture` is `true`
  when the output matches the wind/whoosh signature. Retry with a different seed or a shorter
  prompt.

## Long generations sound static or repetitive

For generations of 45 seconds or more, the CLI enables `--structure-prompt` by default. This adds a
compact section map to the caption. For more control, pass explicit structure and use a seed:

```bash
abstractmusic --backend acestep t2m \
  "rhythmic space shooter game music, fast drums, evolving synth bass, arcade lead theme" \
  --duration 120 \
  --seed 123 \
  --enhance-prompt \
  --print-plan \
  --out out.wav
```

ACE-Step is still a local model with limits. If a candidate contains clock-like repeated tones,
single-note collapse, or long near-silent pauses, treat it as a failed generation and try a new
seed or a more explicit prompt.

## Stable Audio Open Small cannot download weights

`stabilityai/stable-audio-open-small` is gated on Hugging Face. Accept the model terms with the
Hugging Face account used by the machine and expose a token as `HF_TOKEN` or
`HUGGINGFACE_HUB_TOKEN`.

```bash
pip install "abstractmusic[stable-audio]"
export HF_TOKEN=...
```

## Stable Audio 3 cannot download weights

`stabilityai/stable-audio-3-small-music` and `stabilityai/stable-audio-3-medium` are gated on
Hugging Face. Accept the model terms with the account used by the machine and expose a token as
`HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN`.

```bash
pip install "abstractmusic[stable-audio-3]"
export HF_TOKEN=...
abstractmusic --backend stable-audio-3 t2m "rhythmic space shooter game music" --duration 30 --steps 16 --out out.wav
```

This backend uses AbstractMusic-owned internal runtime code. Do not install the upstream
`stable_audio_3` package or point AbstractMusic at a local Stable Audio checkout.

## MiniMax-Music3

Usage, limits and measurements are in [MiniMax-Music3](minimax-music3.md). The CLI's stderr run
line (`run: backend=abstractmusic:minimax-music3 ... runtime=... device=... dtype=...`) tells you
where a generation ran.

### "MiniMax-Music3 weights ... are not complete on this machine"

The weights (about 28.6 GB) are downloaded only when you ask. Run once with `--download`
(REPL: `/download on`; Python: `MiniMaxMusic3BackendConfig(local_files_only=False)`). The error
names the cache directory it looked in. If a download was interrupted, the same command resumes it;
an error listing missing component folders means the download did not finish. Check the cache with:

```bash
python -c "from abstractmusic.availability import hf_cache_root; print(hf_cache_root())"
```

Through AbstractCore, `provider_details(...)` reports `no-local-weights` for `minimax-music3` with
"incomplete download (missing: ...)" in the reason until every component folder is present. The
plugin never downloads; fetch the weights once with the CLI.

### "needs a model runtime" or "Optional dependency missing: mlx / torch"

Install a runtime extra: `pip install "abstractmusic[minimax-music3-mlx]"` on Apple silicon, or
`pip install "abstractmusic[minimax-music3]"` for PyTorch (CUDA, MPS, CPU). `--runtime mlx` needs
the MLX extra on an Apple silicon Mac; `--device cuda|mps|cpu` needs the torch extra. The backend
checks this before it touches the Hugging Face Hub.

### "ran out of memory", or the machine swaps heavily

The CLI reports an out-of-memory failure as one `ERROR:` line that names the next steps. Use
`--memory-mode staged` (the default `auto` already stages when the device lacks room; the run line's
`memory_mode=` shows which mode ran; `auto` stages below 48 GiB of memory, or on a CUDA device
reporting less than 30 GiB): the two stages load in turn, which lowered the peak from 29.0 GB to
17.5 GB for a 20 s song with MLX on an Apple M5 Max. With MLX you can also load the language model
with 8-bit weights (`MiniMaxMusic3BackendConfig(lm_bits=8)`; plugin: `music_lm_bits=8`). The CPU
path runs in float32 and needs about 51 GB of RAM. Close other GPU-heavy processes: memory is shared
on Apple silicon.

### "Could not start the MiniMax-Music3 runtime"

The runtime could not start on the requested device (for example `--device cuda` on a Mac). Use
`--device auto`, a device the machine has, or `--runtime mlx` on Apple silicon.

### "was called while another call is running on the same instance"

A runtime created directly with `abstractmusic.runtimes.minimax_music3.create_runtime` runs one
call at a time and raises this error instead of waiting. Serialize the calls, or use one instance
per thread. Through the backend (`MiniMaxMusic3Backend`, the CLI, AbstractCore), calls wait for each
other instead.

### "refuses dtype float16"

float16 produces non-finite audio in the vocoder. Use `--dtype auto` (the default), `bfloat16`, or
`float32`.

### The request is refused before generation

The error (a `MusicRequestError`, or for this model's own limits its subclass
`MiniMaxMusic3RequestError`; CLI exit status 2) names the reason: a description and lyrics over the shared
5,000-token budget (shorten either, or split the song), a field over 32,000 characters, text of the
form `<|...|>`, a duration over 360 s, a `--negative` prompt (not supported: describe what you want
instead), a `--format` other than `wav`, an unrecognised `--keyscale`, `--timesignature` or
`--vocal-language` (use an ISO 639-1 code such as `fr`, optionally with a region such as `fr-FR`,
or an English language name), a `--bpm` that is not a whole number from 20 to 300, an empty
`--lyrics-file`, `--lyrics auto` with a non-English `--vocal-language` (the built-in lyric
templates are English only: write the lyrics or use a text planner), or a setting the model does
not have. The message lists the accepted values. These checks run before any weights load.

### "ERROR: <Type>: ... (rerun with --verbose for the traceback)"

An unexpected failure. Rerun the same command with `--verbose` to see the full traceback, and
include it when you report the problem.

### A NOTE about the text planner

- "The text planner's caption stated ..., which the request did not give": the planner's caption
  claimed a tempo, key, time signature or language you did not ask for, so your own prompt is sent.
- "The text planner wrote lyrics although none were requested": those lyrics are not sung and the
  piece is instrumental; ask for `--auto-lyrics` to sing planner-written lyrics.
- "Auto-lyrics were requested but the text planner returned none": the piece is instrumental;
  write the lyrics or retry the planner.

### The song is shorter than `--duration`, or its second half has no words

A MiniMax-Music3 song is as long as `--duration` says. It is shorter only when
`--allow-early-end` (Python: `allow_early_end=True`) is set and the model ended the song itself
(the run line shows `ended_by_end_token=yes`); remove that option to get the full length. With
that option, a run can also fail with "ended the song before producing any audio": retry with
another seed or without the option.

With fewer sung words than seconds, structure fill (on by default) wraps your lyrics in
instrumental sections so the music continues to the end, and the singing covers only part of the
song. The fill is skipped when the lyrics leave no room for an intro and an outro, when they
already contain instrumental, solo, interlude or break sections or `(instrumental)` cue lines, or
when they contain an unclosed `[`; the metadata's `structure_fill_skipped` says which. If a note
after the run says "The model ended the song at X s: the audio fades out over F s and the last
Y s are silent.", the model ended the song early and the rest was faded to silence: keep
`--structure-fill` on, add lyrics or sections, or request a shorter duration. With the warning
`mostly_silent` (more than half of the clip silenced), treat the take as failed and try another
seed. Three lines carry about 135 to 150 s of music with this model whatever is added, so for
a longer song write more lyrics; for singing throughout, write about 1.5 to 2.5 sung words per
second. For clips of 30 s or less, do not start the lyrics with an `[intro]` tag: it can leave the
clip without singing. Above 3.5 sung words per second (a guidance threshold), expect the song to end before
the lyrics do (also announced by a `NOTE:`). To keep the model's raw output, pass
`--no-structure-fill`, `--no-silence-after-end` and `--fade-out 0`.

### "--out ... is a directory" or the output cannot be written

`--out` and `--metadata-out` are checked before generating, so a bad path costs no generation time.
Missing directories are created; a path that is a directory, or a location you cannot write to, is
an error (exit status 2). Give a file path you can write. If only the metadata file fails after the
audio was saved, the CLI prints a warning and exits 0: the WAV is complete.

### The lyrics are not sung, or the singing stops partway

Put every section tag on its own line (`[verse]`, `[chorus]`, ...); check the text sent with
`--print-plan` (the metadata's `lyrics_sent` shows the lyrics as sent, including any structure
fill). Lyrics much shorter than the duration are sung early, and the rest of the song is
instrumental. Adherence varies with the seed: try a few. Read the
`NOTE:` lines printed before generation:

- "the prompt asks for a voice but no lyrics were given": without lyrics the request is
  instrumental; pass `--lyrics`, `--lyrics-file` or `--auto-lyrics`.
- "the lyrics contain no words to sing": the lyrics hold only tags or cues in parentheses.
- "both lyrics and instrumental": `--instrumental` wins; drop it to sing the lyrics.
- If the description says "instrumental" while you pass lyrics, the lyrics are still sung
  (warning `prompt_mentions_instrumental_explicit_lyrics_kept`).

### The tempo or key is not what I asked for

`--bpm` is written into the caption, but the model follows it rarely (within 10% of the request on
2 of 12 measured clips; a higher `--guidance-scale` did not change that much). Generate several
seeds on short clips, measure or listen, and render the closest at full length: a longer request
with the same seed starts with the same music. `--keyscale` is followed in most cases (6 of 8
measured clips); if a take is off, try another seed. See
[How closely requests are followed](minimax-music3.md#how-closely-requests-are-followed).

### A NOTE says the prompt and an option disagree

The description states one tempo, key, time signature or language and `--bpm`, `--keyscale`,
`--timesignature` or `--vocal-language` states another. The description is kept as written and the
option's value is added, so the model receives both. Remove one of them for a clear instruction.

### An instrumental piece contains vocal sounds

Say in the description that the piece is instrumental (for example "instrumental, no vocals"). The
model can still add brief vocalizations (0 to 3.5 s on four measured 30 s prompts); try another
seed.

### "non-finite audio" or a numerical error

No audio is written for such a run. Retry with `--dtype float32`, or on another runtime or device
(`--runtime torch`, `--device cpu`).

### Generation is very slow

Check the run line: `device=cpu` means the torch runtime fell back to the processor (about 32
minutes for a 30 s song, extrapolated from a measured 8 s run on an Apple M5 Max). On Apple
silicon, install `abstractmusic[minimax-music3-mlx]` or pass `--device mps`. On NVIDIA, check that
your PyTorch build sees CUDA (`python -c "import torch; print(torch.cuda.is_available())"`); the
CUDA path has not been run on NVIDIA hardware in this release. `--verbose` prints stage progress.

## Which device and precision did a generation use?

Read the run line the CLI prints on stderr after every generation:

```text
run: backend=<backend id> model=<model id> device=<device> dtype=<dtype> audio=<seconds>s@<rate>Hz/<channels>ch wall=<seconds>s ...
```

`device=cpu` means the run used the processor; `fallbacks=...` lists fallback events such as an
MPS-to-CPU retry; `unreported` means the backend does not report that value. In Python, the same
facts are in the returned asset's `metadata`.

## Release workflow refuses to publish

The release workflow validates the package version, changelog entry, tag, and PyPI availability.
Manual publishing requires:

- `version` matching `src/abstractmusic/_version.py`
- `publish=true`
- `publish_confirmation=publish-abstractmusic-<version>`

If PyPI already has the target version, bump the package version and changelog instead of trying to
republish the same artifact.
