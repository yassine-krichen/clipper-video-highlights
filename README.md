<div align="center">
  <h1>
    Clipper <sup><sub>v0.1.0</sub></sup>
  </h1>
  <p>
    <em>Finds the clips a good editor would pick from a long-form video, with exact timestamps, a score breakdown, and a reason.</em>
  </p>
  <br />

  ![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
  ![uv](https://img.shields.io/badge/deps-uv-6340ac)
  ![Pydantic](https://img.shields.io/badge/Pydantic-v2-e92063?logo=pydantic)
  ![Status](https://img.shields.io/badge/status-phase%201%20implemented-green)
  ![License](https://img.shields.io/badge/license-PolyForm%20Strict-red)
</div>

> **Status:** the discovery pipeline (phase 1 of the spec) plus rendering, a guided `clipper go` command, a ranked `report.html` and a dry-run publish hand-off work from the CLI. Developed and run on Windows. The main gap: there is no human-annotated golden set yet, so clip quality (hit@5, recall_pool, trap_rate) is unmeasured. See [Status and open work](#status-and-open-work).

## Quick start

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on PATH (yt-dlp too for URL input), and an OpenAI-compatible endpoint for chat and Whisper calls; the default is a [freellmapi](https://github.com/Yassinekrn/freellmapi) proxy.

```bash
uv sync                      # the first run takes several minutes (torch, for local embeddings)
cp .env.example .env         # FREELLM_BASE_URL (ends in /v1) and FREELLM_API_KEY
uv run clipper go tests/fixtures/sample_3min.mp4    # guided: asks each option (enter = recommended), renders the top clips
uv run python -m pytest -m "not slow"               # fast suite, no network or keys
```

## The problem

Every existing short-form clipper — Opus Clip, Vizard, Choppity — collapses clip quality into a single opaque "virality score" and burns credits on upload minutes whether or not the source has any good moments in it. None of them tell you *why* a clip was picked, and none of them let you say what "good" means for your show.

Clipper treats clip discovery as the product, not a side effect of rendering. It takes a long mp4, transcribes it, generates a large pool of candidate windows from several independent deterministic and LLM-based generators, has an LLM judge score each candidate on seven named dimensions (hook, value, emotion, curiosity, novelty, completeness, payoff), then deterministically refines boundaries, filters, deduplicates, and greedily selects a diverse final set. Every clip ships with its full score breakdown and a one-line reason grounded in the transcript — never a bare number.

The interesting bet: recall early, precision late. Cheap deterministic generators (discourse breaks, lexical hooks, a coverage safety net) and one long-context LLM pass over the whole transcript over-generate 40-250 raw candidates per episode; only the pre-filtered top set pays for an LLM judge call. The design target is under $0.50 of LLM cost for a 60-minute episode (a 60-minute episode used 86k tokens in 41 LLM calls; see [Real-video runs](#real-video-runs-2026-11-15)), while still measuring recall against human-annotated "must find" moments, not just precision on whatever the model happened to select. Rendering, captions, and reframing are explicitly downstream and out of scope until discovery quality is proven — phase 1 ships as a CLI-only Python package with no web, queue, or database.

## Features

**LLM-blind timestamps** — the LLM only ever sees and emits atom (sentence) ids, never raw timestamps; code maps ids to word-level timings, so the model can't hallucinate a boundary mid-word.

**Multi-generator candidate pool** — four generation strategies (`llm_pass`, `discourse`, `lexical`, `coverage`) each propose windows independently, with a keyword `query` generator specified for a later phase; candidates are merged by atom range with generator provenance kept for debugging.

**Explicit, versioned scoring** — a documented formula turns seven 1-10 judge dimensions plus standalone-level and penalties into a single 0-100 score in `clipper/config.py`, per-content-type overridable, never a black box.

**Cached, schema-validated LLM calls** — every call is content-hashed, cached to disk, retried up to 3 times on schema failure, and degrades to a logged fallback rather than crashing a run.

**Full run introspection** — `clipper inspect` shows every candidate's fate (kept, rejected, deduped) with a reason, `clipper cost` sums LLM spend, and every stage is independently re-runnable from its own JSON files in `runs/<run_id>/`.

**Evaluation harness as the design authority** — `clipper eval` runs a golden set of hand-annotated videos (tier-1/tier-2 must-find moments plus explicit "traps" that must not be selected) and reports `hit@n`, `recall_pool`, `trap_rate`, and `boundary_mae_ms`; no scoring change ships without moving these numbers.

## How it works

### Pipeline

```mermaid
graph LR
    A[probe + extract audio] --> B[transcribe]
    B --> C[atomize]
    C --> D[generate candidates]
    D --> E[prefilter]
    E --> F[judge]
    F --> G[refine boundaries]
    G --> H[gate]
    H --> I[dedupe]
    I --> J[select]
    J -.phase 2+.-> K[render]

    subgraph "candidate generators, section 4.5"
        D1[g1 llm_pass<br/>whole-transcript LLM call]
        D2[g2 discourse<br/>pause + speaker breaks]
        D3[g3 lexical<br/>hook phrase patterns]
        D4[g4 coverage<br/>fills unconsidered atoms]
    end
    D1 & D2 & D3 & D4 --> D
```

Every stage is a pure function `run_<stage>(run_dir, cfg) -> None` that reads its inputs and writes its outputs as plain JSON in `runs/<run_id>/` — any stage can be re-run alone (`clipper stage <name> <run_dir>`), and unchanged LLM inputs cost nothing to re-run thanks to the content-hash cache.

### Key decisions

- **Openai-compatible chat completions for every LLM provider** over provider-specific SDKs, because it makes Gemini, Groq, OpenAI, and a self-hosted proxy interchangeable behind one `clipper/llm/client.py` and one model-alias registry — swapping the judge model is a config change, not a code change.
- **Groq Whisper (`whisper-large-v3-turbo`) as the default transcriber** over local `faster-whisper` because it costs ~$0.04/hour with no GPU requirement; `faster-whisper` stays as a fallback behind the same `Transcriber` protocol for non-retryable Groq errors.
- **Deterministic atomization and boundary refinement, LLM only for selection and judging** — sentence splitting, pause detection, and boundary snapping are pure code (testable, cheap, reproducible); the LLM is reserved for the two decisions that actually require judgment: which windows might be clips, and whether a given window stands alone.
- **A coverage generator as a safety net** over trusting the LLM pass to find everything, because a single long-context call can silently skip sections of a transcript — `coverage` guarantees every atom is inside at least one candidate before judging.
- **Eval harness gates every heuristic change** — scoring weights, prefilter thresholds, and generator caps are documented as "heuristics to be tuned against the eval harness, not truths" (spec section 8); a phase 5 learned prefilter is only allowed to replace the heuristic one after it beats it on the golden set.

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 | Engine language | — |
| uv | Dependency management | — |
| Pydantic v2 | Every on-disk data type (`Atom`, `Candidate`, `JudgeResult`, ...) | Schema validation on every stage boundary, not just at the edges |
| typer | CLI (`clipper run` / `stage` / `render` / `inspect` / `eval` / `cost`) | — |
| ffmpeg / ffprobe | Probe, audio extraction, cutting, loudness normalization | No Python wrapper — shells out directly, never trusts filename/extension |
| Groq (`whisper-large-v3-turbo`) | Default transcription | ~$0.04/hr, no GPU; chunked 10-min windows with 2s overlap for Groq's request size cap |
| faster-whisper | Fallback transcription | Local, GPU-optional, used behind the same `Transcriber` protocol |
| Gemini Flash (via OpenAI-compatible proxy) | Default generator + judge model | Long-context flash model keeps a 60-min transcript (~12k tokens) cheap for the single whole-episode `llm_pass` call |
| sentence-transformers (`bge-small-en-v1.5`) | Local embeddings for semantic dedupe / keyword query | Avoids an API round-trip for the default `embedder: local` |
| pytest | Unit + integration tests | Never mocks ffmpeg/ffprobe — runs against a committed real fixture (`sample_3min.mp4`) |

## Repository layout

```
clipper/
  pyproject.toml            uv-managed, python 3.12
  CLAUDE.md                 working rules, kept in sync with clipper-spec.md
  clipper/
    cli.py  config.py  types.py  pipeline.py  report.py
    window.py       judge + refine one short transcript window (used by the live clipper)
    render/         options.py captions.py sfx.py layout.py render.py run.py publish.py
    ui/             commands.py wizard.py recommend.py ranking.py report_html.py
    util/           timing, logging, hashing, atomic writes, silence
    llm/            client.py cache.py registry.py
    prompts/        generator_v1.md judge_v1.md
    stages/         probe.py transcribe.py atomize.py generate.py
                     prefilter.py judge.py refine.py gate.py dedupe.py select.py
    generators/     llm_pass.py discourse.py lexical.py coverage.py
    transcribers/   groq.py faster_whisper.py
    embed/          local.py api.py
    media/          ffmpeg.py probe.py
    eval/           metrics.py runner.py
  tests/
    fixtures/       sample_3min.mp4  golden/   (annotated eval videos)
    unit/  integration/
  configs/                   content profiles: podcast, comedy, family, gaming-news
  runs/  media/              gitignored: one dir per pipeline run, downloaded sources
```

Full stage-by-stage contract, data schemas, scoring formula, and phase boundaries are in [`clipper-spec.md`](./clipper-spec.md).

## Working with the pipeline

```bash
uv run clipper run tests/fixtures/sample_3min.mp4 --out runs/demo/   # prints selected.md
uv run clipper inspect runs/demo/     # per-stage counts, every candidate and its fate, cost
uv run clipper cost runs/demo/
uv run clipper stage judge runs/demo/ # re-run one stage from its files (LLM calls are cached)
uv run clipper eval tests/fixtures/golden/ --config configs/podcast.yaml
```

`--stop-after <stage>` halts a run early. With `transcriber: faster_whisper` in the config, transcription runs locally and needs no key. The first dedupe run downloads `bge-small-en-v1.5` (about 130 MB) for the local embedder.

`tests/fixtures/golden/sample_3min/` holds a synthetic annotation used only as an eval smoke test; real golden entries need a human annotator (spec section 11.1).

Tests: `uv run python -m pytest -m "not slow"` is the fast suite (356 tests); `uv run ruff check .` and `uv run ruff format .` for lint and format. The unmarked run adds real local whisper inference and a full pipeline run on the fixture (a few minutes on CPU).

Known limits: the proxy sometimes returns segments without word timestamps, so clip edges can then only be as precise as segment edges (see `DECISIONS.md`); the proxy's free upstream models churn, and a stale alias shows up as `judge_fallback_used` events in `log.jsonl` and flat 38.0 scores.

## Making shorts: go, rank, render, publish

The owner moved rendering and an interface into scope ahead of the spec's phases (`DECISIONS.md`, 2026-11-15). Discovery is unchanged; the new commands sit on top of a run directory.

```bash
uv run clipper recommend media/ep.mp4            # every option with default + recommended value, cost/time estimate; runs nothing
uv run clipper go media/ep.mp4                   # guided: asks each option (enter = recommended), shows the plan, then discovers, ranks and renders
uv run clipper go https://youtu.be/... --no-input  # same, no questions (yt-dlp download)
uv run clipper go media/ep.mp4 --until pick      # stop at the ranked list + report, render nothing yet
uv run clipper go runs/<id> --clips 3            # reuse a finished discovery run, render its top 3
uv run clipper rank runs/<id>                    # ranked table + runs/<id>/ranked.json + runs/<id>/report.html
uv run clipper render runs/<id> --clip clip_01,alt_02 --style punchy
uv run clipper publish runs/<id>                 # dry run hand-off to multi-platform-repurposer
```

Or `task go -- ...`, `task recommend -- ...`, `task rank -- ...`, `task render -- ...`, `task publish -- ...`.

**A first run ends with rendered clips:** `--until` defaults to `render`, so `clipper go` discovers, ranks, writes the report and renders the top `--clips` as 9:16 mp4s in `runs/<id>/clips/`. Pass `--until pick` to stop at the ranked report and render only what you tick. Rendered clips of someone else's footage are still reuse, not commentary: captions and a hook line do not make them a new work. See the policy note in the live clipper's `docs/POLICY.md`; that project also has the commentary tooling (notes with prompts, and a command that mixes your own recorded voice-over over a clip).

`--until` picks how far to go: `discover` (clip list only), `pick` (ranked list + report, no transformation), `render` (vertical mp4s, the default), `publish` (prepare the upload). `report.html` opens straight from disk: ranked rows with a preview, the 0-100 score with its parts, the judge's seven dimensions, the reason, the hook line, risk flags, and checkboxes that build the `clipper render` command for exactly the clips you tick.

| Option | Flag | Default | Recommended | Why |
|---|---|---|---|---|
| Content profile | `--profile` | `podcast` | closest show type in `configs/` | steers the judge |
| Run until | `--until` | `render` | `render` | watch the top clips; `pick` = report only, then render what you tick |
| Number of clips | `--clips` | 5 | ~1 per 6 min of source, 3-8 (max 3 under 10 min; never more than the 55+ clips of a finished run) | |
| Clip length | `--min-len` / `--max-len` | 25 / 90 s | 25 / 60 s | under 25 s rarely holds a thought; past 60 s completion drops |
| Style | `--style` | `clean` | `clean` | `clean`: captions, hook line, subtle motion, one soft whoosh. `punchy`: bolder uppercase captions, stronger pushes, pops. `none`: plain cut |
| Captions | `--captions/--no-captions` | on | on | most short views start muted |
| Caption language | `--language` | `auto` | `auto` | captions follow the transcript |
| Sound effects | `--sfx/--no-sfx` | on | on | always mixed under the voice |
| Platforms | `--platforms` | `youtube-shorts` | `youtube-shorts` | the only one the repurposer can upload to |
| Privacy | `--privacy` | `private` | `private` | check in Studio first |
| Publish mode | `--live`, `--yes` | dry run | dry run | a real upload needs both flags and YouTube consent |

`clipper render` also takes `--reframe blur|crop|top` (`top`: the picture in the upper part and a plain dark lower area for a facecam or reaction), `--hook/--no-hook`, `--zoom/--no-zoom`, `--transitions/--no-transitions`, `--profanity off|mask|bleep`, `--music FILE` (your own bed; nothing is bundled), `--riser`, `--clips N` and `--out DIR`.

What a render does (`clipper/render/`, ffmpeg + numpy only): frame-accurate cut; 1080x1920 with a blurred fill behind 16:9 footage (baked-in letterbox bars are detected and cropped) or a cover crop for vertical footage; word-level karaoke captions rendered by libass inside the TikTok/Shorts safe zones; a 1.6 s hook line from the judge's title; a slow push plus short pushes on emphasised words; crossfades between segments; synthesized whoosh/pop/riser effects ducked under speech; loudness to -14 LUFS with true peak at or below -1 dBTP, re-measured with `ebur128` and written to the sidecar `clips/<id>.json`.

The ranking score is `0.60*judge + 0.15*standalone + 0.15*clean boundaries + 0.10*length fit`, weights in `ranking_weights` of the config. It only orders the list; `select` is unchanged.

`publish` is optional and needs a separate publishing tool that is not part of this repo: it writes `metadata.json` per clip and runs `repurpose.py --mode same-format` as a subprocess from `../my-youtube-content-automation/multi-platform-repurposer`, or from `CLIPPER_REPURPOSER_DIR`. Nothing is uploaded unless you pass `--live --yes`; no real upload has been made yet.

## Configuration

Resolved per run from `config.yaml`, all keys optional:

| Key | Default | Description |
|---|---|---|
| `clip_count` | `5` | Number of clips to select |
| `min_duration_ms` / `max_duration_ms` | `25000` / `90000` | Clip length bounds |
| `content_type` | `podcast` | `podcast \| interview \| lecture \| stream \| auto` — adjusts scoring weights and hook list |
| `language` | `auto` | ISO 639-1 or provider auto-detect |
| `keywords` | `[]` | Steers the `query` generator (specified, not yet implemented) |
| `editorial_instructions` | `""` | Free text appended to the judge prompt |
| `platform` | `shorts` | `shorts \| tiktok \| reels \| generic` |
| `allow_multi_segment` | `false` | Enables cut-and-concat multi-segment clips (phase 3) |
| `transcriber` | `groq` | `groq \| faster_whisper` |
| `llm_generator` / `llm_judge` | `gemini-flash` | Model alias, resolved via `clipper/llm/registry.py`; some aliases also send fallback models to the proxy (`X-Fallback-Models`); the gemini aliases end with `llama-3.3-70b` |
| `embedder` | `local` | `local \| api` |
| `render` / `captions` / `reframe` | `false` / `false` / `none` | Spec placeholders, not read; use `render_options` |
| `render_options` | `{style: clean}` | Any `clipper render` setting (`style`, `reframe`, `captions`, `hook_card`, `sfx`, `zoom`, `transitions`, `profanity`, `music_path`, `target_lufs`, ...); cli flags win |
| `ranking_weights` | `{judge: .60, standalone: .15, boundaries: .15, length_fit: .10}` | Composite ranking score weights, must sum to 1 |

## Real-video runs (2026-11-15)

Five public YouTube videos, downloaded to the gitignored `media/` for private evaluation. Judge and generator on `gemini-3-flash-preview` through the free proxy (the default `gemini-3.1-flash-lite` had run out of quota for the day), empty LLM cache per run. Cost uses the code's flat placeholder rate of $0.0005 per 1k tokens, not a real price; the token counts are real. Wall time is mostly waiting out proxy rate limits. Verdicts are an informal read of the transcripts and contact sheets, not a golden-set score.

| Video | Length | Profile | Wall (transcribe) | LLM calls, tokens in/out | Est. cost | Candidates merged → judged → gated → deduped → selected | Verdict |
|---|---|---|---|---|---|---|---|
| SmartLess, Steve Martin & Martin Short | 60.0 min | `podcast` | 110 s + 493 s LLM stages | 41, 78k / 8k | $0.043 | 183 → 40 → 37 → 34 → 5 | 3 of 5 good (autograph-card story, USO photo, cold open); top pick is the episode intro; one starts mid-sentence |
| My First Million, AI app ideas | 38.3 min | `podcast` | 939 s (68 s) | 41, 67k / 9k | $0.038 | 94 → 40 → 35 → 27 → 5 | top 3 usable; one leans on context ("this stuff") |
| Impractical Jokers, Sal compilation | 36.5 min | `comedy` | 328 s (75 s) | 40, 79k / 8k | $0.044 | 132 → 40 → 37 → 21 → 5 | top 3 are complete bits with clean starts |
| Dude Perfect, Overtime 52 | 27.4 min | `family` | 1429 s (53 s) | 40, 72k / 9k | $0.041 | 109 → 40 → 33 → 20 → 5 | top 3 good (magician, Long John Silver reveal, cannon); one starts a word early |
| GTA VI O'Clock ep. 148 | 46.7 min | `gaming-news` | 8139 s (96 s) | 20, 36k / 5k | $0.020 | 96 → 40 → 18 → 17 → 5 | degraded: 21 of 40 judge calls hit the exhausted quota and fell back; top pick good, one starts mid-sentence |

60-minute cost check: 86k tokens for the hour-long episode, $0.043 at the placeholder rate. The $0.50 target allows about $5.80 per million tokens, well above flash-tier list prices, plus about $0.04 per audio hour for transcription. Bugs found on these runs and fixed (429 handling, 3-word atoms, utf-8 transcript, doubled words at chunk boundaries) are in [`DECISIONS.md`](./DECISIONS.md).

## Roadmap

| Status | Phase |
|---|---|
| ✅ (eval set pending) | **Phase 1** — extraction engine, CLI only: probe → transcribe → atomize → generate → prefilter → judge → refine (contiguous) → gate → dedupe → select, plus `inspect`/`cost`/`eval` |
| 🟡 | **Phase 2** — accurate cut + loudness render done (with captions, hook, sfx, reframe pulled forward, see above); real audio features (rms/silence) and the audio-event generator still open |
| 🔲 | **Phase 3** — burned-in captions, multi-segment clips, FastAPI service + Postgres job queue, object storage |
| 🔲 | **Phase 4** — Next.js review UI (approve/reject/adjust by dragging on transcript), center/face reframing, optional diarization |
| 🔲 | **Phase 5** — native-video (g7) generator, per-project knowledge injection, learned prefilter trained on review data, evaluated against the heuristic before it's allowed to replace it |

Each phase ends with a git tag and does not start the next until its "done when" criteria hold ([`clipper-spec.md`](./clipper-spec.md) section 12).

## Status and open work

Open items, the current content focus and good places to start are in [`docs/NEXT.md`](./docs/NEXT.md). The live Twitch companion project (`my-live-stream-auto-clipper`) imports this package, including `clipper/window.py`, so changes to the judge, refine, ranking or render code affect it: run its tests too.

## License

**Source-available, not open source.** Clipper is published under the
[PolyForm Strict License 1.0.0](LICENSE): you may read, run, and learn from the code
for personal, research, or evaluation use.

You may **not** use it commercially, redistribute it, rebrand it, or publish modified
versions without written permission. Copyright (c) 2026 Yassine Krichen. All rights
not granted by the license are reserved.

For commercial licensing or collaboration: krichenyassine22@gmail.com

---

Built by [Yassine Krichen](https://github.com/yassine-krichen)
