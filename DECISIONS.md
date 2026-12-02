# decisions log

one dated line per decision claude code makes that clipper-spec.md did not settle.
reviewed at each phase boundary (spec section 15).

- 2026-09-06: all llm calls (generation, judging, and transcription) route through the
  user's self-hosted freellmapi proxy, a single openai-compatible base_url + api_key,
  instead of separate per-provider keys/sdks as the literal provider aliases in spec
  sections 7 and 9 (`gemini-flash`, `groq-llama`, etc.) assume. `clipper/llm/registry.py`
  (built in a later milestone) resolves model aliases to model-name strings sent to the
  one freellmapi endpoint, not to different providers/base_urls. this also means the
  groq-specific transcriber chunking behavior in section 4.2 will be reimplemented against
  freellmapi's whisper-compatible endpoint rather than the groq sdk.

- 2026-09-06: `Clip.atom_range` (spec section 2.3) is modeled as a `tuple[int, int]` rather
  than `list[int]`, so the "always length 2" constraint is enforced by the type system
  instead of by convention. pydantic serializes tuples to json arrays, so the on-disk shape
  (`"atom_range": [412, 419]`) is unchanged.

- 2026-09-06: content-type scoring weight overrides (spec section 8) are not given exact
  figures, only direction. chose, on top of the default weights
  (hook .22, value .16, emotion .10, curiosity .12, novelty .10, completeness .18, payoff .12):
  - `lecture`: value 0.16 -> 0.20, completeness 0.18 -> 0.22, compensated by lowering
    emotion 0.10 -> 0.06 and curiosity 0.12 -> 0.08 (hook, novelty, payoff unchanged). sums to 1.0.
  - `stream`: emotion 0.10 -> 0.16, completeness 0.18 -> 0.12 (all other dimensions
    unchanged). sums to 1.0.
  `Config.resolved_scoring_weights()` merges the override onto the configured weights and
  re-validates the sum; `Config` also calls it from a `model_validator(mode="after")` at
  construction time, so a bad override fails loud at config-load time, not later
  mid-pipeline when something first calls `resolved_scoring_weights()`.

- 2026-09-06: the example config file (`configs/podcast.yaml`, spec section 5/12) lives in a
  top-level `configs/` directory rather than inside the `clipper/` package, since it's a
  user-facing on-disk artifact passed via `--config`, not importable package code.

- 2026-09-06: `sha256_llm_cache_key` (spec section 7) joins `model`, `prompt_version`, and
  `input` with a NUL (`\x00`) separator before hashing, rather than the spec's literal
  `sha256(model + prompt_version + input)` naive concatenation. naive concatenation lets
  different inputs collide into the same cache key (e.g. `("ab", "c", "x")` and
  `("a", "bc", "x")` both concatenate to `"abcx"`). NUL cannot appear in any of the three
  components in practice, so the join is unambiguous. `clipper/util/hashing.py`.

- 2026-09-06: `stats.json` and `log.jsonl` (`clipper/util/log.py`) are read/written as plain
  `dict`/`list[dict]`, not pydantic models, unlike every other on-disk artifact (spec section
  3's "everything on disk is one of these serialized"). both files are additive, free-form
  key-value bags written incrementally by many independent call sites across every stage
  (spec section 10); `stats.json`'s nested shape mixes heterogeneous value types (ints,
  floats, strings, per-stage sub-dicts) that don't earn a fixed schema at this stage of the
  build. can be revisited if a stricter shape is needed later.

- 2026-09-06: `new_run_id` (spec section 2.3) uses UTC (`datetime.now(UTC)`) rather than
  local time for the run id timestamp, so run ids are stable and comparable regardless of the
  machine's timezone; the spec's example format doesn't specify which. same applies to
  `log.jsonl`'s per-event `ts` field in `clipper/util/log.py`. this was a proactive choice, not
  one enforced by tooling -- `pyproject.toml`'s `[tool.ruff]` section doesn't configure
  `select`/`lint.select`, so ruff runs its default rule set (E4, E7, E9, F), which does not
  include `DTZ005` (flake8-datetimez is opt-in).

- 2026-09-06: `new_run_id` (spec section 2.3) has a known, accepted collision: two runs of the
  same source file within the same wall-clock second produce an identical run_id (timestamp +
  slug), silently reusing the run directory. low-probability for phase 1's manual, one-run-at-a-
  time CLI usage; not worth solving (e.g. with a sub-second timestamp or a suffix counter) at
  this stage.

- 2026-09-06: `format_ms_as_mmss` (spec section 4.11) does not roll minutes over into an
  `hh:mm:ss` format past 59 minutes -- e.g. `3661000` ms renders as `"61:01"`, not
  `"1:01:01"`. the spec's examples are all under an hour, so this is undetermined by the spec;
  kept simple since `mm:ss` is what section 4.11's `selected.md` output calls for.

- 2026-09-06: `run_probe` (`clipper/stages/probe.py`, spec section 4.1) takes `video_path:
  Path` as a third parameter, deviating from the generic `run_<stage>(run_dir: Path, cfg:
  Config) -> None` signature (spec section 4). probe is the pipeline's entry point -- nothing
  upstream has written the source video's location into the run directory yet -- so the path
  has to be supplied directly. every later stage keeps the generic two-arg signature.

- 2026-09-06: added `Config.max_source_duration_ms` (default 4h in ms) for the probe stage's
  configurable upper duration bound (spec section 4.1: "duration > 4h (configurable)"). named
  distinctly from the existing `min_duration_ms`/`max_duration_ms`, which bound individual
  *clip* length (spec section 2.1) -- reusing those names for the *source video's* duration
  bound would have been ambiguous. the 60s lower bound is spec section 4.1's fixed literal, not
  called out as configurable, so it's a plain constant (`clipper/stages/probe.py`'s
  `_MIN_SOURCE_DURATION_MS`) rather than another config field.

- 2026-09-06: `input.json` (spec section 2.2: "probe result + resolved config") is written as a
  plain dict via `json.dump`, not a pydantic model, unlike most on-disk artifacts (spec section
  3). its shape -- `probe` (ffprobe's raw, arbitrarily-shaped json), `sha256`, `config`
  (`cfg.model_dump()`), `source_path`, `duration_ms` -- mostly wraps other tools' free-form
  output rather than data this codebase defines the shape of, so it doesn't earn a fixed
  pydantic schema, following the same precedent as `stats.json`/`log.jsonl` in
  `clipper/util/log.py`.

- 2026-09-06: `MediaProbeError` (`clipper/media/probe.py`) and `AudioExtractionError`
  (`clipper/media/ffmpeg.py`) live next to the subprocess wrappers that raise them, while
  `InvalidSourceError` (rejection based on the probe *result*: no audio stream, duration out of
  bounds) lives in `clipper/stages/probe.py` since it's a stage-level business rule, not a
  media-layer concern -- probing succeeding is orthogonal to the source being acceptable for
  this pipeline.

- 2026-09-06: reject-path tests for `run_probe` (`tests/integration/test_probe_stage.py`)
  generate real, small synthetic media files with ffmpeg's `lavfi` test sources (`sine=...`,
  `color=...`) at test time rather than mocking ffprobe/ffmpeg or committing tiny fixtures --
  per spec section 13's "never mock ffmpeg or ffprobe" rule, this is real subprocess I/O
  against real (if synthetic) media, exercising the actual rejection logic.

- 2026-09-06: milestone m4 (transcribers, spec section 4.2) judgment calls:
  - `chunk_wav` (`clipper/transcribers/groq.py`) uses ffmpeg subprocess calls to cut
    fixed-size, overlapping wav slices to temp files -- consistent with the rest of the
    codebase's approach to audio (`clipper/media/ffmpeg.py`), and avoids a second audio
    i/o dependency (`wave` module would still need separate resampling/format handling
    groq's endpoint expects). chunk `i`'s start offset is `i * (chunk_duration_ms -
    overlap_ms)`, so consecutive chunks overlap by exactly `overlap_ms` regardless of how
    many chunks the source needs; audio no longer than `chunk_duration_ms` skips chunking
    entirely and is transcribed in a single call, per spec ("groq caps request size").
  - `stitch_chunks` matches dropped overlap words purely on `(start_ms, end_ms)` within a
    +/-100ms tolerance (spec is explicit: match on timing, not text) -- a word inside the
    `[chunk_offset_ms, chunk_offset_ms + overlap_ms)` absolute-time zone is dropped only if
    a word already emitted from the previous chunk's tail matches its timing within
    tolerance; words in the zone with no timing match (e.g. the previous chunk's
    transcription genuinely stopped a bit short of the true overlap boundary) are kept, not
    dropped by zone membership alone.
  - `env_prefix`-based `pydantic-settings` config (`Config`) is not extended to own
    `FREELLM_BASE_URL`/`FREELLM_API_KEY`: those are read directly via `os.environ.get` in
    `clipper/transcribers/groq.py`'s `_build_client`, raising a clear `RuntimeError` if
    either is unset. they're infrastructure/secrets for the freellmapi proxy, not run
    configuration a yaml file or `Config.from_yaml` should ever set -- keeping them out of
    `Config` also means `cfg.model_dump()` (written into every run's `input.json`, spec
    section 4.1) never risks including them. `clipper/llm/client.py` (a later milestone)
    should read them the same way for consistency.
  - GroqTranscriber -> FasterWhisperTranscriber fallback (`clipper/stages/transcribe.py`)
    treats an error as "non-retryable" (spec section 4.2's exact fallback trigger) via a
    substring heuristic on the exception message: missing/invalid freellmapi config or
    credentials (`FREELLM_BASE_URL`/`FREELLM_API_KEY`, "authentication", "unauthorized",
    "invalid_api_key", 401/403) or a bad model name (404/"model_not_found"). rate limits,
    timeouts, and 5xx responses are deliberately excluded -- those are transient, and
    silently swapping to a slower, lower-quality local model on a transient failure would
    be a worse outcome than surfacing the error. this is a heuristic over message text, not
    a typed exception hierarchy from the `openai` sdk, since freellmapi's proxying may not
    preserve the sdk's normal exception subclasses faithfully.
  - `faster-whisper` gpu/cpu model selection (`clipper/transcribers/faster_whisper.py`)
    uses `ctranslate2.get_cuda_device_count()`, not `torch.cuda.is_available()` -- torch is
    only a transitive dependency here (via `sentence-transformers`) and its installed cuda
    build has no bearing on what ctranslate2 (faster-whisper's actual inference backend)
    can use. this only reflects driver-level gpu presence, though: on this dev machine,
    `get_cuda_device_count()` reports a gpu, but the cuda runtime it needs
    (`cublas64_12.dll`) isn't loadable, and ctranslate2 only surfaces that as a
    `RuntimeError` on first real inference, not at model-load time. `FasterWhisperTranscriber.transcribe`
    catches that specific failure (message contains `cublas`/`cudnn`/`.dll`/`.so`) and
    retries once on the cpu model (`small`) -- confirmed against a real run against
    `tests/fixtures/sample_3min.mp4`'s audio on this machine.
  - also observed on this dev machine: the `vad_filter=True` spec default (silero vad via
    onnxruntime, bundled in `faster-whisper`) returns zero speech segments for real,
    non-silent, plainly-transcribable audio -- confirmed independently of this codebase by
    calling the vad model directly and inspecting raw speech probabilities (max ~0.33,
    never crossing its 0.5 threshold), and by re-running the same audio through
    `WhisperModel.transcribe` with `vad_filter=False`, which works normally. this looks like
    an onnxruntime/silero-vad-onnx-asset environment incompatibility upstream of this
    codebase (`faster-whisper==1.2.1`'s bundled `silero_vad_v6.onnx`), not a bug in
    `FasterWhisperTranscriber`. rather than silently ship an empty transcript,
    `transcribe()` retries once with `vad_filter=False` whenever the first
    (spec-mandated) attempt returns zero words for non-empty audio -- whisper's decoder
    still skips genuine silence on its own, just without vad's pre-filtering benefit. this
    fallback was exercised and confirmed working end-to-end against the real fixture on
    this machine (`tests/integration/test_faster_whisper_transcriber.py`, marked `slow`).
  - added a `slow` pytest marker (`pyproject.toml`) for
    `tests/integration/test_faster_whisper_transcriber.py`, since it loads a real local
    whisper model (first run downloads it) and runs real cpu inference -- too heavy for a
    fast default test loop. `uv run pytest -m "not slow"` deselects it; the milestone's
    full suite (including this test) was still run and confirmed passing at least once.
  - `chunk_wav`'s multi-chunk-splitting test (`tests/unit/test_chunk_wav.py`) uses a much
    shorter `chunk_duration_ms=30_000` against the real `sample_3min.mp4` fixture (~144s)
    rather than generating a synthetic long wav via ffmpeg `lavfi` -- the real fixture
    already exists, is committed, and is short enough that a 30s chunk size forces several
    real chunks without needing new fixture generation machinery, while still running real,
    unmocked ffmpeg/ffprobe calls per spec section 13.

- 2026-09-06: M4 review follow-up: `FREELLM_BASE_URL`/`FREELLM_API_KEY` (read via
  `os.environ.get` in `clipper/transcribers/groq.py`'s `_build_client`) won't actually be
  populated from a `.env` file until something calls `load_dotenv()` (or equivalent) in the
  CLI entrypoint -- out of scope for M4, and deliberately not added here since `.env`
  loading/CLI wiring belongs to the later CLI-wiring milestone (M15). flagging now so that
  milestone doesn't forget it.

- 2026-09-06: milestone m5 (`clipper/stages/atomize.py`, spec section 4.3) judgment calls:
  - pipeline order and iteration: the spec lists the four rules as
    `split -> merge-short -> split-long -> compute-pauses` without saying
    whether any step needs more than one pass. `split_into_atoms` runs once
    (each word is visited exactly once, unambiguous). `merge_short_atoms`
    runs to a fixed point (`while changed:` around a full left-to-right
    pass): merging two atoms can make the merged atom's new neighbour need
    re-checking (e.g. three consecutive 1-word atoms need two merge passes
    to end up as one atom), so a single pass under-merges in that case.
    **(corrected 2026-09-06, post-review, round 1)** `split_long_atoms` was
    originally believed to be safe as a single pass, on the theory that
    splitting at the single largest internal gap guarantees each resulting
    half can't contain a *larger* gap than the one just used -- but that
    only bounds the gap used for the *next* split, it says nothing about
    whether either half is actually now under `_MAX_ATOM_MS`. a half can
    still be well over 25s and need to be split again on its own internal
    gaps (reproduced with a 4-word atom whose single largest gap splits it
    into a 100ms atom and a 31.1s atom -- still way over the limit).
    `split_long_atoms` now runs each atom through
    `_split_atom_to_fixed_point`, a recursive split that re-checks every
    resulting piece against `_MAX_ATOM_MS` and keeps splitting until every
    piece is under the limit or hits the terminal no-valid-split-point case
    (see below).

    **(corrected 2026-09-06, post-review, round 2 -- later found to be
    itself flawed and superseded, see round 3 below)** round 1's fix
    introduced a separate problem: because `merge_short_atoms` runs
    *before* `split_long_atoms` in the listed order, and `split_long_atoms`
    could itself create a new sub-3-word fragment with no pause protection
    (by splitting at whichever gap happened to be largest, with no regard
    for what it would leave behind), a single top-to-bottom pass of the
    whole pipeline could leave that fragment un-merged forever. the round 2
    fix made `atomize_words` alternate `merge_short_atoms` and
    `split_long_atoms` in a `while` loop at the pipeline level, re-running
    each after the other changed anything, until one full round of both
    produced no change, plus cycle detection (tracking every post-merge
    state already produced; if a merge ever reproduced one, the loop
    stopped and kept the merged, possibly-still-over-25s, form) to handle
    adversarial atoms where split and merge would otherwise oscillate
    forever.

    **(corrected 2026-09-06, post-review, round 3 -- replaces round 2
    entirely)** round 2's alternating-loop/cycle-detection fix was itself a
    worse bug: the last-atom-short backward-merge (see below), when repeated
    across fixed-point rounds, had no bound on how much it could consume.
    concretely: a split-created unprotected fragment would get merged
    backward by `merge_short_atoms`; if the *whole* atom (including
    already-compliant content merged in from far earlier) got reproduced by
    that merge, the round-2 cycle detector would settle on that merged
    state -- meaning an atom could absorb arbitrarily much unrelated,
    already-compliant preceding content into one giant blob, not just
    "slightly over 25s" as originally believed. confirmed repro: a 100-word,
    ~20s benign block immediately followed by an 8-word tail whose single
    largest internal gap sat right before its last word (creating a 1-word
    unprotected fragment if cut there) collapsed into one 25,690ms atom that
    absorbed the entire benign block -- nearly 3x the number of words that
    should ever have been touched by the tail's own split/merge resolution.

    the actual root cause was narrower than round 2's fix addressed:
    `split_long_atoms`'s split-point selection picked the single largest
    gap with no awareness of the word-count/pause-protection rule, so it
    could freely create an unprotected fragment and hand the problem off to
    a *global* merge pass that had no way to know the fragment was scoped
    to just that one split decision. the round 3 fix makes split-point
    selection itself aware of the constraint (`_select_split_index`,
    `_creates_unprotected_short_child`): candidate gaps are tried
    largest-first, and a candidate is skipped -- not accepted and
    patched up later -- if it would leave either resulting child under
    `_MIN_ATOM_WORDS` words *and* the split gap itself is under
    `_PAUSE_SPLIT_MS` (the same exception `merge_short_atoms` already
    grants). `split_long_atoms` therefore never creates a new unprotected
    short fragment in the first place, so there is nothing left for a merge
    pass to clean up, no alternation between `merge_short_atoms` and
    `split_long_atoms` is needed, and the round-2 cycle-detection machinery
    (`seen_merged_states`, `_atoms_signature`, the `atomize_words`-level
    `while` loop) has been removed entirely. `atomize_words` is back to a
    single straight-line pass: `split_into_atoms -> merge_short_atoms ->
    split_long_atoms -> compute_pauses -> _assign_ids`.

    if *every* candidate gap in an atom would create an unprotected short
    fragment (or there's no internal gap at all), `_select_split_index`
    returns `None` and the atom is left as a single, local, well-scoped
    exception to the 25s limit -- over the limit, yes, but strictly because
    that atom's own content structure makes it truly unsplittable without
    violating the word-count rule, never by absorbing any neighbouring
    atom's content. this is a materially different (and much smaller)
    exception than round 2's: it can only ever affect the one atom whose own
    gaps are all disqualified, with a size bounded by whatever content
    `split_into_atoms` originally grouped into that one atom -- it cannot
    grow across merge/split rounds, and no unrelated neighbour is ever
    touched. documented and tested explicitly (round 1's repro -- 5 words,
    total span 25,100ms, every one of its 4 internal gaps under 700ms and
    disqualified on word-count grounds -- now resolves directly via
    `split_long_atoms` alone, no merge/cycle involved:
    `test_atom_where_every_split_point_would_create_an_unprotected_fragment_is_left_unsplit`;
    the round 3 100-word-benign-block-plus-tail repro is
    `test_benign_atom_preceding_an_unsplittable_tail_is_not_absorbed_into_a_giant_merged_atom`,
    both in `tests/unit/test_atomize.py`).

    the last-atom-short backward-merge exception (see below) was
    re-examined given this redesign and kept as-is: it's sound on its own
    merits, independent of this bug -- the round 3 runaway was caused by
    `split_long_atoms` handing merge an unprotected fragment it had no way
    to scope correctly, not by the backward-merge rule itself. with
    split-point selection now guaranteed to never create such a fragment,
    the backward merge only ever fires on fragments `split_into_atoms`
    produced directly from the original transcript, which is exactly the
    case it was designed for.

    order-wise, merge-short still runs *before* split-long (as listed):
    merging first means a long atom created by merging fragments together
    still gets its long-atom check in the same pass; splitting first then
    merging would risk re-fusing a freshly split long atom back together if
    either half were short, which would defeat the point of the split.
    `compute_pauses` and final id assignment always run last, once, since
    they depend on final neighbour relationships.
  - sentence-final punctuation matching (`_ends_sentence`): a word ends a
    sentence if, after stripping trailing closing quote/paren/bracket
    characters (`"'"`)]}`, it ends in `.`, `?`, or `!`. this covers common
    cases like `"Really?"` and `(fine.)` without building real sentence
    boundary detection (e.g. no special-casing of abbreviations like "Mr."
    or decimal numbers like "3.5" -- those will incorrectly end an atom).
    good enough for a deterministic, no-llm first pass; a mis-split here
    only produces a slightly-too-short atom, which `merge_short_atoms` may
    then repair anyway if the fragment is under 3 words.
  - last atom in the transcript is short (`merge_short_atoms`): the spec's
    "merge shorter atoms into the following atom" rule has no following
    atom for the very last one. chose to merge it backward into the
    previous (already-finalized) atom instead of leaving it as an
    under-length trailing atom. **(corrected 2026-09-06, post-review)**
    this backward merge now *does* consult the same `>=700ms` pause
    exception every forward merge respects: if the previous atom is
    separated from the short last atom by a real pause, forcing them
    together would be exactly the kind of unnatural fusion the exception
    exists to prevent, regardless of which direction the merge runs. if the
    pause is `>=700ms`, the short last atom is left as its own trailing
    atom with fewer than 3 words -- that's fine, since the whole point of
    the pause exception (spec bullet 3) is that a short-but-pause-protected
    atom is allowed to stay short. documented and tested explicitly
    (`test_last_atom_short_with_nothing_following_merges_backward` for the
    merge case, `test_last_atom_short_separated_by_large_pause_stays_unmerged`
    for the new pause-protected case).
  - long atom with no internal pause (`split_long_atoms`): if every word in
    an atom is back-to-back (e.g. a single very long word, or a run of
    zero-gap words) there's no internal gap to split at. left as-is rather
    than forcing an arbitrary mid-word or mid-atom cut with no principled
    location -- documented and tested
    (`test_long_atom_with_no_internal_pause_is_left_as_is`).
  - `atoms.json` shape: a plain json array of `Atom` objects (via
    `json.dumps([atom.model_dump() for atom in atoms], indent=2)`), matching
    the spec's `Atom[]` (section 2.2) literally, rather than wrapping in an
    envelope object -- no other stage's output needs an envelope, and there
    is no cross-cutting metadata (page count, provider info, etc.) that
    would justify one here, unlike `transcript.json`'s `Transcript` object
    which already carries `language`/`provider`/`model` alongside its words.

- 2026-09-06: milestone m-llm-layer (`clipper/llm/registry.py`, `cache.py`,
  `client.py`, spec section 7) judgment calls:
  - `registry.py`'s `_MODEL_ALIASES` dict maps each alias
    (`gemini-flash`/`gemini-pro`/`groq-llama`/`claude-sonnet`) to a
    PLACEHOLDER model-name string following each provider's own public
    naming convention (e.g. `"gemini-2.0-flash"`, `"llama-3.3-70b-versatile"`).
    these are not verified against freellmapi's actual model catalog -- there
    is no way to do that without calling the real, live proxy, which the
    test suite must never do (spec section 13). must be checked/adjusted
    against freellmapi's real catalog before any of the four aliases are
    used for a real (non-mocked) call.
  - cache lookup order (spec section 7 doesn't specify): `cache.py`'s
    `get_cached_response` checks the run-local `run_dir/llm_cache/<key>.json`
    first, then the global `~/.clipper/cache/<key>.json`. a global-only hit
    is copied into run-local before returning, so every run directory stays
    self-describing for later inspection/debugging without needing to
    cross-reference the global cache.
  - `client.py`'s cache key input component is `system_prompt + user_prompt`
    -- everything that affects the model's output -- deliberately excluding
    `temperature`, per the spec's literal `sha256(model + prompt_version +
    input)` formula (section 7), which has no temperature term.
  - `_estimate_cost_usd` (`client.py`) is a flat placeholder: `(tokens_in +
    tokens_out) / 1000 * 0.0005`, input and output priced identically. real
    per-model pricing needs calibration against freellmapi's actual
    billing/passthrough behavior once that's knowable -- not guessable from
    this codebase alone.
  - `client.py`'s `_build_client` (an `AsyncOpenAI` client pointed at
    `FREELLM_BASE_URL`/`FREELLM_API_KEY`) is a small, deliberate duplicate of
    `clipper/transcribers/groq.py`'s sync `_build_client`, not factored into
    a shared helper: both are ~6 lines, one sync (groq's transcription sdk
    surface) and one async (spec section 4.7's up to 8 concurrent judge
    calls), and a new shared module for this isn't listed in spec section
    6's repository layout. the duplication is small enough that the extra
    indirection of a shared module wasn't judged worth it; revisit if a
    third call site needs the same construction logic.
  - `complete_structured`'s retry loop treats "up to 3 times" (spec section
    7) as 3 total attempts (not 3 retries after an initial attempt, i.e. 4
    total) -- `_MAX_ATTEMPTS = 3`. `LLMSchemaError` is raised only after all
    3 attempts fail json/schema validation; it is NOT the judge-specific
    "dimensions all 5, standalone_level 2, reason 'judge failed'" fallback
    from spec section 7 -- that fallback is judge-stage business logic and
    belongs in the (later) judge stage, which will catch `LLMSchemaError`
    and apply it. the generic client only raises.
  - each llm call is recorded under `stats.json`'s `llm_calls` section keyed
    by `f"{prompt_version}_{uuid4().hex[:12]}"` rather than by
    `prompt_version` alone -- `record_stat`'s `(section, key)` pair
    overwrites on collision (by design, see the m2 entry below), so a stable
    key per prompt version would silently drop every call after the first
    within the same run. a cache hit still records a `$0`/0-token entry
    (spec section 7's cost accounting should reflect every call that
    "happened", cache hit or not).

- 2026-09-06: M6 review follow-up (`clipper/llm/client.py`, `cache.py`, spec section 7):
  - blocking fix -- `_record_call_stat` was only called once, in
    `complete_structured`'s success branch, using only the LAST attempt's
    token counts. every earlier FAILED attempt in a retry sequence made a
    real, billed api call whose tokens/cost were never recorded, and total
    exhaustion (`LLMSchemaError`) recorded zero stats for any of the (up to
    `_MAX_ATTEMPTS`) real calls made. fixed by moving the stat recording
    inside the retry loop itself: each attempt's `usage` is read and
    `_record_call_stat` called immediately after that attempt's api call
    returns, before the json/schema validation that decides whether to
    retry -- so a stat is recorded for every real call, success or failure,
    with no separate "record on final exhaustion" step needed (each attempt
    already recorded itself as it happened). confirmed via
    `TestCompleteStructuredRetryThenSucceed` (asserts 2 recorded stats: the
    failed attempt + the success) and `TestCompleteStructuredRetryExhausted`
    (asserts 3 recorded stats, all failed) in `tests/unit/test_llm_client.py`.
  - high-severity fix -- `_json_schema_response_format` passed
    `response_model.model_json_schema()` verbatim with `"strict": True`, but
    pydantic's `model_json_schema()` never emits `additionalProperties:
    false` (top-level or under `$defs`) and excludes optional/defaulted
    fields from `required` -- both are hard requirements of
    OpenAI-compatible strict structured-output validation, and the schema
    would very likely have been rejected by the real endpoint the first time
    a response model had a nested submodel or an optional field (exactly
    what M7's `JudgeResult`/generator response models need). fixed with a
    new `_make_strict_schema`/`_strict_schema_node`/`_allow_null_type` schema
    post-processing pass (`clipper/llm/client.py`) that recursively walks
    every object-type node -- including everything under `$defs` -- setting
    `additionalProperties: false` and promoting every property into
    `required`, adding `null` as an allowed type/branch (via a type-array,
    or an `anyOf` wrapper for bare `$ref` nodes) for any property pydantic
    did NOT originally mark required. verified structurally (no live api
    calls, per spec section 13) against a test model with a required string,
    an optional/defaulted int, and a nested submodel
    (`TestMakeStrictSchema` in `tests/unit/test_llm_client.py`).
  - cache concurrency invariant documented in place, not changed:
    `clipper/llm/cache.py` has no lock guarding `get_cached_response`'s
    read-then-write-on-global-hit, which is safe under the current fully
    synchronous file i/o because a given key is only ever written on a
    genuine cache miss (no code path overwrites an existing entry with
    different content) -- added a comment on `get_cached_response`
    explaining this and calling out that wrapping the file i/o in
    `asyncio.to_thread` (to stop it blocking the event loop during
    concurrent judge-stage calls) would invalidate the reasoning and require
    a lock like `record_stat`'s.
  - extracted `clipper/util/atomic_write.py` (`atomic_write_json`,
    `_replace_with_retry`) out of the near-verbatim duplication between
    `clipper/util/log.py`'s `record_stat` and `clipper/llm/cache.py`'s
    former `_atomic_write_json`/`_replace_with_retry` -- both now import and
    call the shared helper. pure refactor: no observable behavior or
    interface changed, confirmed by the full existing `test_log.py`/
    `test_llm_cache.py` suites still passing unmodified.

- 2026-09-06: milestone m7 (`clipper/generators/`, `clipper/stages/generate.py`, spec
  section 4.5) judgment calls:
  - `clipper/generators/base.py`'s interface: no single `Protocol` covers all four
    generators, since three distinct signatures genuinely exist -- g2/g3 (`discourse`/
    `lexical`) are pure `(atoms, cfg) -> list[Candidate]` (`DeterministicGenerator`
    protocol); g1 (`llm_pass`) is `async (atoms, cfg, run_dir) -> list[Candidate]` (needs
    `run_dir` for `complete_structured`'s cache/stats bookkeeping, and is async because
    `complete_structured` is); g4 (`coverage`) is `(atoms, cfg, existing) -> list[Candidate]`,
    since it runs last and depends on g1-g3's combined output. forcing one shared protocol
    across all four would mean every generator carries parameters it ignores.
  - `pre_score` (`Candidate.pre_score`, required field) is set to a flat `0.0` placeholder
    by every generator (via `base.py`'s `build_candidate`), not just `llm_pass` -- the real
    prefilter formula (spec section 4.6) needs post-merge generator membership and
    `features.json`'s `silence_ratio` (phase 2, not built yet), neither of which any single
    generator owns. computing a real `pre_score` is the M8 prefilter stage's job.
  - `discourse` (g2) interprets "every contiguous atom run inside a region" as runs that
    may start and end anywhere within the region, not only region-prefix runs -- otherwise a
    region whose only duration-fitting content starts partway through it would silently
    produce zero candidates. the "longest, shortest-valid, two intermediate" cap-at-4
    selection sorts all valid runs by duration and picks the shortest, the longest, and the
    runs at the 1/3 and 2/3 points of that sorted order as the two intermediates (the spec
    doesn't say which two), de-duplicating if a short list makes any of the four picks
    coincide.
  - `lexical` (g3) does not itself enforce `max_duration_ms` on its min-duration variant, or
    `min_duration_ms` on its max-duration variant -- each variant only respects the bound
    it's named for (`min_duration_window_end`/`max_duration_window_end` in `base.py`); a
    variant that ends up outside the other bound is left to `clipper/stages/generate.py`'s
    normalization (drop-outside-duration-bounds) to filter, rather than duplicating that
    filtering logic inside the generator. hooks.yaml is structured with top-level language
    keys (only `en` populated in phase 1) so other languages can be added as sibling keys
    later without a structural change.
  - `coverage` (g4) walks atoms in order and, for each uncovered atom, emits a
    `min_duration_ms` window starting there and immediately marks every atom inside that
    window as covered before continuing -- this naturally coalesces adjacent uncovered atoms
    into as few candidates as a gap needs (one per `min_duration_ms`-sized chunk), without a
    separate "detect contiguous uncovered runs" pass. a trailing gap too short to ever reach
    `min_duration_ms` (nothing left to extend into) is left uncovered rather than emitting a
    window that normalization would drop anyway.
  - `llm_pass` (g1) estimates token count as `len(text) / 4` (a commonly-cited rough
    approximation for English text) purely to decide whether to trigger the spec's
    45-minute/5-minute-overlap chunking -- not a real tokenizer dependency, and never used for
    cost accounting (that uses the api response's real token counts). chunking splits atoms
    by `start_ms` into time windows, mirroring `clipper/transcribers/groq.py`'s `chunk_wav`
    in spirit; merging chunk proposals is a plain de-duplicating union keyed on
    `(atom_start, atom_end)` since atom ids are already global/absolute (no timing-based
    word-matching needed, unlike `stitch_chunks`'s audio case). proposals referencing an
    unknown atom id or an inverted range are dropped defensively rather than crashing the
    whole generate stage over one hallucinated proposal. the response model
    (`GeneratorProposal`/`GeneratorOutput`) lives in `llm_pass.py`, not `types.py`, per the
    phase-1 plan's decision that llm-response-shape models belong next to their caller.
  - `clipper/stages/generate.py`'s "snap to atom boundaries" step is a validation pass, not a
    geometric snap: every generator already builds candidates directly from atom objects, so
    nothing is ever off-boundary by construction. the step instead re-derives
    `start_ms`/`end_ms` from the atoms `atom_start`/`atom_end` reference and drops the
    candidate if that range doesn't resolve to real, correctly-ordered atoms -- catching a
    bug in one generator rather than performing a real snap operation no generator should
    ever need.

- 2026-09-06: `record_stat` (`clipper/util/log.py`) guards its read-modify-write of
  `stats.json` with an in-process `threading.Lock`, keyed by the file's resolved absolute path
  (a small dict of locks, itself guarded by a meta-lock for safe creation), rather than a
  cross-process file lock (e.g. a `filelock`/`portalocker` dependency). `clipper run` is one
  process per invocation, and the concurrency the spec calls for (section 7: up to 8 concurrent
  judge-stage llm calls, each recording stats) comes from asyncio tasks within that process, not
  separate OS processes -- so an in-process lock fully closes the lost-update race without
  taking on a new dependency or cross-process lock-file lifecycle to manage. the write itself is
  made atomic (write to a temp file in `stats.json`'s directory, then `os.replace()`) so a crash
  mid-write can't leave `stats.json` truncated or corrupted.

- 2026-09-06: M7 review fix -- `llm_pass.py` (g1) now catches `LLMSchemaError` (raised by
  `complete_structured`, M6, once its own retries are exhausted) and `openai.OpenAIError` (the
  SDK's common base for connection errors, timeouts, rate limits, and api status errors) around
  each chunk's call, rather than letting either propagate. per spec section 1 ("invalid llm
  output never crashes a run"), a bad/unreachable response from g1's llm call must degrade
  gracefully, not take down the whole `generate` stage -- g2-g4 are fully deterministic and have
  nothing to do with g1's llm call failing. `OpenAIError` is caught for the same reason as
  `LLMSchemaError`: a network blip is exactly as recoverable, from this generator's point of
  view, as a schema failure. on catch, the failing chunk contributes zero candidates (logged via
  `append_event("generate", "llm_pass_failed", ...)`) while any OTHER chunks that succeeded still
  contribute their candidates -- the more resilient choice, since one bad chunk out of several
  says nothing about the others. this is a different failure-handling responsibility than the
  future judge stage's: judge has a judge-specific fallback (dimensions=5, standalone_level=2,
  "judge failed") to apply on the same exception; `llm_pass` has no such fallback, so its
  contribution is simply omitted.

- 2026-09-06: milestone m8 (`clipper/stages/prefilter.py`, `clipper/util/silence.py`, spec
  section 4.6) judgment calls:
  - output artifact: spec section 2.2's run directory layout lists `candidates.json` ->
    (implicitly, prefilter) -> `judged.json`, with no intermediate filename named for the
    prefilter stage itself, unlike every other stage boundary in that section. rather than
    invent an unlisted `prefiltered.json`, `run_prefilter` treats prefilter as refining
    `candidates.json` in place: it reads `candidates.json`, computes `pre_score` for every
    candidate, drops the ones outside `judge_cap` (except always-kept `llm_pass` candidates),
    and overwrites `candidates.json` with the reduced set. this matches the spec's own naming
    literally (no new artifact appears between `candidates.json` and `judged.json`) and mirrors
    `generate.py`'s own precedent of writing `candidates.json` once, at the end of its stage.
    counter-argument acknowledged: spec section 2.2 doesn't just name the file, it describes it
    as the "raw pool with generator provenance" -- overwriting it with the post-prefilter subset
    arguably contradicts that description more directly than it satisfies the "no intermediate
    artifact" argument in favor. this decision prioritizes the latter (literal artifact-naming
    match, consistency with `generate.py`'s single-write precedent) over the former, and accepts
    that `candidates.json` on disk stops matching its own spec-given "raw pool" description once
    prefilter has run. the tradeoff: `candidates.json` is not a stable historical record of every
    candidate ever proposed post-prefilter -- that population is recoverable only via
    `log.jsonl`'s `prefiltered` event's `before`/`after`/`dropped` counts, and per-generator counts
    already recorded by `generate.py`'s own stats, not from any file on disk. revisit specifically
    when `clipper inspect` (spec section 5, out of scope for this milestone) is built: it's the
    concrete future consumer that would actually need the full pre-prefilter pool on disk, and is
    the point at which this tension between "raw pool" and "refined in place" stops being
    theoretical.
  - added `Config.judge_cap: int = 40` (spec: "keep top judge_cap (default 40)") -- did not
    exist on `Config` before this milestone.
  - `duration_fit` is implemented as a symmetric tent function over
    `[cfg.min_duration_ms, cfg.max_duration_ms]`: `1 - abs(duration_ms - mid) / half_range`,
    clamped to `[0, 1]`, where `mid`/`half_range` are the range's midpoint and half-width. spec's
    "1 at the middle of the range, 0 at the edges" description maps onto this unambiguously; the
    only real judgment call is confirming it's a tent (peaking at the middle), not a min=0/max=1
    linear ramp -- the spec's own wording rules the ramp reading out.
  - `silence_ratio` (spec's own section 4.6 note flags this as a real gap: the formula is phase-1
    in-scope but real audio-energy silence detection is `features.json`, phase 2, not built yet)
    is approximated as a TIMING-ONLY PROXY from data already available in `atoms.json`: for the
    atoms spanned by a candidate (`atom_start`..`atom_end` inclusive), sum the internal
    inter-atom pause gaps (`Atom.pause_before_ms` for every spanned atom except the first --
    summing `pause_before_ms` for all-but-the-first counts each internal gap exactly once, since
    atom `i`'s `pause_after_ms` and atom `i+1`'s `pause_before_ms` describe the same gap and
    summing both would double count it) and divide by the span's total duration. pauses before
    the first spanned atom or after the last are deliberately excluded -- they lead into/out of
    the span, not within it. implemented as a standalone, reusable helper
    (`clipper/util/silence.py`'s `compute_timing_silence_ratio`) rather than a private
    `prefilter.py` function, specifically so the future M10 `refine.py` `silence` penalty (spec
    section 4.9, which needs the same proxy) can import it directly instead of duplicating the
    logic.
  - `lexical_hit` is interpreted as a binary signal reusing information already on the candidate:
    `1.0` if `"lexical"` is in `candidate.generators` (this candidate was proposed BY the lexical
    hook-matching generator), else `0.0`. an alternative reading -- re-scanning the candidate's
    spanned atom text against `hooks.yaml`'s patterns independently of which generator actually
    proposed it -- was rejected as unnecessary duplication of `clipper/generators/lexical.py`'s
    own pattern-matching logic for a signal the `generators` list already carries after M7's
    identical-range merge unions generator provenance.
  - cap enforcement (`_select_top_and_llm_pass`): sorts all candidates by `pre_score` descending,
    takes the top `judge_cap`, then appends any `llm_pass` candidate that fell outside that cutoff
    (spec: "always keep every llm_pass candidate even if that exceeds the cap") -- the returned
    list can therefore exceed `judge_cap` in size. `run_prefilter` logs this via a
    `cap_exceeded_by_llm_pass` boolean on the `prefiltered` event, alongside `before`/`after`/
    `dropped` counts, and records `stats.json`'s `candidates.after_prefilter` key (matching the
    naming spec section 10's own stats.json example uses).

- 2026-09-06: M7 review fix -- `clipper/stages/generate.py`'s pipeline now runs g4 (`coverage`)
  against g1-g3's output AFTER it has passed `_snap_to_atom_boundaries` and
  `_within_duration_bounds` filtering (new `_validate_and_filter` helper), not before. previously
  coverage ran against the RAW g1-g3 output, so an atom range could be considered "covered" by a
  candidate that then gets dropped by the duration-bounds filter that runs after coverage --
  leaving that atom range with zero surviving candidates in the final `candidates.json`, exactly
  the gap g4 exists to close ("every part of the video is at least considered"). `llm_pass`'s raw
  proposals have no duration-bound enforcement at all, and `lexical`'s variants only enforce one
  bound each, so this wasn't a theoretical edge case. coverage's own output is now run through
  the same `_validate_and_filter` helper afterward, for the same defensive reasons the rest of
  the pipeline is validated. also: `_merge_identical_ranges`'s "first-seen-wins" behavior (which
  candidate's `id`/`generator_hint`/`pre_score` survive a merge) is incidental to the list
  concatenation order callers happen to pass in (`llm_pass`, then `discourse`, then `lexical`,
  then `coverage`) -- it was never a deliberate generator-priority policy, just how dict
  insertion order works out. documented in code near the merge logic so a future reader doesn't
  mistake it for intentional prioritization.

- 2026-09-06: milestone m9 (`clipper/stages/judge.py`, `clipper/prompts/judge_v1.md`, spec
  section 4.7, section 8) judgment calls:
  - **score-at-judge-time cross-milestone contract.** spec section 8's formula subtracts
    `penalties.boundary`/`penalties.silence` (computed in M10, refine boundaries) and
    `penalties.redundancy` (computed in M13, dedupe) -- none of which exist yet at the judge
    stage. `JudgedCandidate.score` is a required `float`, though, so SOME value has to be written
    now. resolution: `compute_score` (in `judge.py`, per the phase-1 plan's earlier decision to
    colocate it there rather than a shared scoring module) treats all three penalties as `0.0` at
    this stage -- this is a genuinely correct application of the formula given the information
    available now, not a stand-in approximation. **this is a contract M10 and M13 must honor**:
    `RefinedCandidate.score` (M10, once boundary/silence penalties are known) and the dedupe
    loser's score (M13, once redundancy is known) must RECOMPUTE `score` from the same formula
    with the real penalty values, not treat the judge-stage `score` as final. `RefinedCandidate`
    extending `JudgedCandidate` and inheriting (then overwriting) `score` is consistent with this.
  - **`standalone_level == 3` short-circuits `compute_score` to exactly `0.0`.** spec section 8's
    adjustment table maps `standalone_level == 3` to "reject", not a number -- the actual hard
    reject is enforced later, in the gate stage (M11, spec section 4.9). since a
    `standalone_level == 3` candidate's score is meaningless (it gets gated out regardless of the
    number), inventing an undefined numeric substitute for "reject" would be worse than just
    special-casing the return to `0.0` before the base formula is even evaluated. tested
    explicitly with dimensions that would otherwise produce the maximum possible score, to prove
    the short-circuit -- not just that the formula happens to land low.
  - **fallback `JudgeResult` (spec section 7, deferred by M6 to this milestone) on
    `LLMSchemaError` -- and also on `openai.OpenAIError`.** the spec only names
    `LLMSchemaError`'s retries-exhausted case, but `openai.OpenAIError` (connection errors,
    timeouts, rate limits, api status errors) is caught alongside it for the same reason
    `clipper/generators/llm_pass.py` (M7) already does: with up to 8 concurrent judge calls in
    flight (spec section 4.7), a single candidate's transient network error must not propagate
    and take down every other candidate's judge call -- that's exactly as "never crash" (spec
    section 1) as a schema failure. fields the spec's fallback description doesn't specify a
    value for:
    - `title` (required on `JudgeResult`): the candidate's own `generator_hint` if it has one
      (still grounded in something real about the candidate, not invented), else the literal
      placeholder `"(judge failed)"`.
    - `suggested_atom_start`/`suggested_atom_end`: the candidate's own `atom_start`/`atom_end` --
      i.e. the fallback recommends no boundary adjustment.
    - `missing_context`: `None`.
    fallback's `standalone_level` is `2`, not `3` -- normal (non-short-circuited) score
    computation applies to a fallback result, since dimensions=5 uniformly already produces a
    predictably low-but-not-zero score without needing the reject short-circuit.
  - **judge llm response model is NOT `clipper.types.JudgeResult` directly.** `complete_structured`
    is called with a new `JudgeLLMResponse` (defined in `judge.py`, same "llm-response-shape
    models live next to the calling code" precedent as `clipper/generators/llm_pass.py`'s
    `GeneratorProposal`/`GeneratorOutput`) that has every `JudgeResult` field EXCEPT
    `candidate_id`. asking the judge llm to invent/echo back a `candidate_id` it has no way to
    know serves no purpose and adds a spurious failure mode; `_judge_one` sets `candidate_id`
    itself from the `Candidate` being judged after a successful call. `JudgeLLMResponse` reuses
    `clipper.types`'s `_validate_dimensions`/`_validate_standalone_level` (module-private, but the
    single source of truth `types.py`'s own docstring calls out for `JUDGE_DIMENSIONS`) so an
    out-of-range dimension score or standalone_level fails schema validation on THIS model --
    which `complete_structured` retries against -- rather than only surfacing once the final
    `JudgeResult` is constructed from an already "successful" call.
  - **`keyword_bonus` formula**: `5 * matched_keywords / len(keywords)`, `0.0` if
    `cfg.keywords` is empty. spec section 8 only gives the max (5); this reuses the phase-1
    plan's own earlier-reasoned interpretation rather than inventing a new one. "matched" means a
    configured keyword appears as a case-insensitive substring of the candidate's concatenated
    atom text (`atom_start`..`atom_end` inclusive) -- consistent with how `lexical_hit` and other
    text-membership checks are done elsewhere in this codebase.
  - **context-window boundary-atom inclusion rule.** both `collect_previous_context` (atoms up to
    60s before) and `collect_following_context` (atoms up to 30s after) measure an atom's distance
    from the candidate's boundary atom (`candidate_start_ms - atom.start_ms` looking backward,
    `atom.end_ms - candidate_end_ms` looking forward) and INCLUDE the atom if that distance is
    `<= window_ms` -- i.e. an atom landing exactly at the limit is kept; the first (and, since
    atoms are chronologically ordered and ids are contiguous, therefore every subsequent) atom
    whose distance exceeds the window is excluded and the walk stops there. tested explicitly at
    the exact boundary and one millisecond past it in both directions.

- 2026-10-04: milestones m10-m14, cli and eval (finishing phase 1) judgment calls:
  - **refine**: the judge's suggested range is clamped to at most 2 atoms outside the candidate
    (spec 4.7 says so but the model is not trusted); an inverted suggestion falls back to the
    candidate's own range. duration fitting loops with an iteration cap because a grow step can
    overshoot and the next shrink step undo it. "dependent word" openers are so/because/and/but/
    or/then plus the phrase "that's why"; a bare "that's" is excluded so "that's a great story"
    is not penalised. `RefinedCandidate.score` is recomputed with the real boundary/silence
    penalties through `compute_score(..., penalties=)` (the contract from the m9 entry).
  - **gate/dedupe rejects** are written to `rejected.json` as `{candidate_id, stage, reason}`
    (gate writes it, dedupe replaces only its own entries). no such file is in spec 2.2; it is
    what lets `clipper inspect` show every fate. `gated.json` and `deduped.json` are likewise
    new intermediate files. `deduped.json` carries the embeddings select needs.
  - **dedupe** visits candidates best score first in both passes. a semantic loser's score is
    recomputed with `redundancy = 25 * cosine` (same weight as select's diversity term) and
    reported in the reject reason only; the loser is not kept.
  - **select** proximity is measured as the gap between intervals (0 if they overlap), 1.0 up to
    120s, linear to 0.0 at 600s.
  - **inspect** can only list candidates that reached the judge: prefilter overwrites
    `candidates.json` in place (m8), so earlier-pruned candidates are counted in stats but not
    listed. same reason `eval`'s `recall_pool` is measured on the judged pool, which is a
    stricter bar than the spec's pre-judge pool.
  - **judge response schema**: `dimensions` is a named-field `JudgeDimensions` model, not
    `dict[str, int]`. a dict has no `properties`, strict structured output collapses it to `{}`,
    and the first live run had every judge call fail validation and fall back to the flat 38.0
    score. unit-tested on the generated schema.
  - **registry**: aliases re-pointed after live calls (gemini-flash -> gemini-3.1-flash-lite,
    gemini-pro -> gemini-3-flash-preview, groq-llama -> llama-3.3-70b-fp8-fast). the proxy's
    `/models` list is unreliable (listed models that 404 or rate-limit). `claude-sonnet` 404s and
    is left as is. these are not stable; see the registry docstring.
  - **word timings from segments**: the proxy returned `segments` but no `words` for groq
    whisper, which yielded an empty transcript and a silent zero-clip run. when `words` is empty,
    word times are interpolated inside each segment by character share (`_words_from_segments`).
    cut edges are then segment-precise at best, not word-precise. the transcribe stage now
    raises on a transcript with no words instead of continuing.
  - **llm client** now closes its AsyncOpenAI client after each call; unclosed, every run ended
    with an "event loop is closed" traceback from `asyncio.run` teardown.
  - **cli**: `.env` is loaded from the working directory (python-dotenv, already a transitive
    dependency of pydantic-settings). `clipper stage` reuses the config saved in `input.json`
    unless `--config` is given. `render` is not registered (phase 2). `clipper eval` skips
    transcription and runs atomize..select from a cached `transcript.json`.
  - **first live run** (sample_3min.mp4, mostly crowd noise, 77 words): 1 clip selected, llm cost
    about $0.001. some judge calls still fell back (flat 38.0 scores) because of upstream
    flakiness, which the stage handles as designed.

- 2026-11-15: **owner override: render, transformation and an interface are now in scope.** the
  owner explicitly overrode the spec's "rendering/captions/reframing out of scope until phase
  2-4" rule and asked for the transformation step (sound effects, transitions, subtitle text),
  a clear interface showing every option with recommended and default values, the ability to
  stop at the clipping step or run through to publishing, and a ranking that says which clips
  to pick. phase-1 discovery behavior is unchanged; everything new is in `clipper/render/` and
  `clipper/ui/`, wired into `cli.py` with one `register()` call. judgment calls:
  - **interface = cli wizard + static html report, not a web app.** `clipper go <video|url|run>`
    asks each question with the recommended value pre-filled (rich prompts; rich already ships
    with typer, so no new dependency) and every question has a flag; `--no-input` takes the
    recommended value for anything unset, so the same command scripts. `report.html` per run is
    self-contained (inline css/js, no server, no network): ranked rows with a video preview
    (rendered clip if present, else the source with a `#t=start,end` fragment), score bars,
    flags, and checkboxes that build a copyable `clipper render ... --clip ids` command. a web
    app would need a server and a build step for what is a pick-from-a-list task.
  - **stages for `--until`**: `discover` (stop at selected.json), `pick` (rank + report, no
    transformation; the recommended default), `render`, `publish`.
  - **composite ranking score** (`clipper/ui/ranking.py`, weights `Config.ranking_weights`):
    `0.60*judge score + 0.15*standalone ((3-level)/3*100) + 0.15*boundaries (50 per clean edge)
    + 0.10*length_fit (100 inside the recommended length)`. presentation only: select still
    uses the spec section 8 score, so eval numbers do not move. the pool ranked is
    `deduped.json` (everything that survived gate + dedupe), so runners-up get ids `alt_NN` and
    can be rendered. risk flags: starts/ends mid-sentence (dependent opener or no terminal
    punctuation and no 500ms pause), needs earlier context (level >= 2) / small context gap
    (level 1), trap-like (hook >= 7 with payoff or completeness <= 4), judge fallback (flat
    5s), longer/shorter than the recommended length, overlaps a better-ranked clip.
  - **recommended values**: clip length 25-60 s for shorts/tiktok/reels (90 s for generic);
    clip count about one per 6 minutes of source, 3-8, at most 3 under 10 minutes, and never
    more than the clips scoring 55+ once a run exists. cost estimate uses the llm client's own
    placeholder price, so it matches `clipper cost`, and says so.
  - **captions via libass, not drawtext**: drawtext is unusable here (no fontconfig config).
    the ass file and a copy of the font sit in a temp dir and ffmpeg runs with that dir as cwd,
    so the `ass=` filter needs no windows path escaping. font: segoe ui bold (clean) / segoe ui
    black (punchy), falling back to arial bold or dejavu. karaoke = one event per word with the
    active word in a warm yellow (#ffd54a, not pure yellow), 3 words per line max, breaks at
    punctuation and 350 ms pauses, lone trailing words merged. safe zones: margins 150 left and
    right (symmetric so text stays centred), caption baseline 190 px under a letterboxed
    picture or 470 px from the bottom for full-bleed. a word's display time is capped at
    1.2 s because segment-interpolated timings (see the 2026-10-04 entry) can stretch one word
    across a long noisy stretch.
  - **hook card**: the judge title (there is no separate hook field), all words kept (up to 14,
    then an ellipsis), balanced over up to 3 lines, shown for 1.6 s with a fade. first version
    used per-line opaque boxes; they overlapped unevenly and looked cheap, replaced by the same
    outline + shadow treatment as captions.
  - **reframe**: blur fill by default (blurred at 1/5 size, darkened 8%), center crop with
    `--reframe crop`, no face tracking. sources at or narrower than 0.7 w/h are treated as
    vertical and cover-cropped. baked-in letterbox bars (common on movie-channel uploads) are
    detected with cropdetect over a few seconds of the clip and cropped first, otherwise blur
    fill shows black bands.
  - **motion**: a slow 3-4% push across the clip plus a quick push (3.5% clean, 6% punchy) on
    emphasis words, done with `scale` `eval=frame` + `crop` before the text is drawn so
    captions never move. emphasis = words at least 3 db louder than the clip's median word,
    not a stopword, spaced at least 12 s (clean) / 6 s (punchy) apart, clear of the hook.
    multi-segment clips get a 250 ms crossfade (`xfade`/`acrossfade`) plus a push and a whoosh
    at each cut. phase-1 select never produces multi-segment clips yet, so this path is only
    exercised by tests and a synthetic demo.
  - **sound effects** are synthesized in numpy with a fixed seed (whoosh = filtered noise with
    a brightness sweep, pop = falling sine, riser = rising tone + noise, censor beep = 1 khz);
    no audio assets are bundled or downloaded. levels are relative to the clip's speech rms,
    and a peak envelope follower on the speech ducks the effect bus by 6 db while someone
    talks. measured on a gta6 clip: the opening whoosh sits about 9 db under the speech rms
    around it, a cut whoosh about 19 db under. pops (punchy only) started at -9 db and
    measured as no change at all in a 10 ms rms window, i.e. inaudible; raised to +6 db they
    add 0.5-0.9 db over loud speech and 4-6 db in pauses (jokers clip_05). the owner should
    still listen once: nothing here could be listened to. optional music bed only from a file the user passes (`--music`).
  - **loudness**: a static gain to -14 lufs followed by a look-ahead limiter (`alimiter`) run
    at 4x oversampling with its ceiling 0.4 db under the -1.5 dbtp target (at 48 khz it only
    saw sample peaks, true peak overshot to +0.2 dbtp, and the safety re-encode then dropped
    the clip to -15.9 lufs).
    limiting takes some loudness off peaky speech, so the gain is corrected on the measured
    result, up to three audio-only passes. loudnorm was tried first: its single-pass and
    linear two-pass modes both fall back to a dynamic mode when peaks are high, which landed
    1-3 lu short (-15.0, -16.8) on real clips. output is re-measured with ebur128; if aac pushed
    true peak above -1.0 dbtp the audio is re-encoded with the overshoot taken off.
  - **publish** does not reimplement uploading. it writes the repurposer's `metadata.json`
    shape and runs its legacy single-video cli (`repurpose.py --input clip.mp4 --mode
    same-format ...`) as a subprocess. the publishing hub (`publish --handoff`) was not used:
    its shorts targets re-run the repurposer's own clip selector, which would cut an already
    finished 45 s short down to a 30 s window. dry run = no `--upload` (the repurposer then
    only writes per-platform files and request json). `--live` adds `--upload --once`; the
    repurposer still sends nothing without `--yes`, which clipper only passes when the user
    gave `--live --yes`. youtube consent (`task auth-youtube` in the repurposer) is the
    owner's step. the repurposer path is found next to this repo or via
    `CLIPPER_REPURPOSER_DIR`.
  - spec 4.12's `--vertical`/`--captions` render flags became `--style` plus per-element
    toggles (`--captions/--no-captions`, `--hook`, `--sfx`, `--zoom`, `--transitions`,
    `--profanity off|mask|bleep`, `--reframe blur|crop`); vertical is always on. the old
    `render`/`captions`/`reframe` config keys stay as phase placeholders and are not read;
    `render_options:` in a config yaml is.
  - loudness target -14 lufs (platform norm for shorts) instead of spec 4.12's -16.

- 2026-11-15: **first runs on real long videos** (five public youtube videos, 27-60 min,
  downloaded at 480p to the gitignored `media/` for private evaluation only). goal: does
  discovery hold up past the 3-minute fixture, and close the open 60-minute cost check.
  - videos and profiles: smartless "steve martin & martin short" (60.0 min, `podcast`), my
    first million "building easy ai apps is a bad idea" (38.3 min, `podcast`), gta vi o'clock
    ep. 148 "the big unanswered questions" (46.7 min, new `configs/gaming-news.yaml`),
    impractical jokers "sal's funniest challenges for 36 minutes" (36.5 min, new
    `configs/comedy.yaml`), dude perfect "overtime 52: pirate edition" (27.4 min, new
    `configs/family.yaml`). no gta 6 gameplay exists before the 2026-11-19 release, so the gta
    pick is a talk show.
  - profiles are config yaml, not `clipper/profiles/` (spec section 9 names that folder, but a
    profile here is only content_type + editorial_instructions, which the existing config
    already carries into both prompts). comedy and family use `content_type: stream` for its
    emotion-up / completeness-down weights; gaming news keeps the podcast weights. no new
    content_type literal, no prompt file changes.
  - **bug: 429 fell through to the judge fallback.** the free proxy puts a model on a cooldown
    of several minutes once its keys are spent ("soonest reset ~10m", about 20 judge calls in).
    the client raised, the judge used the flat 38.0 fallback, and the gate (score < 40) dropped
    them: 22 of 40 gta candidates vanished silently. `complete_structured` now waits out a
    `RateLimitError` up to 4 times, using the proxy's absolute `retryAtMs` hint (top level or
    under `error`) or 30/60/120/240 s, capped at 11 min, logging a `rate_limited` event each
    time. if the quota is gone for the day the call still fails after the budget and the
    fallback applies, which is the right outcome for a dead upstream.
  - **bug: 3-word atoms.** with word times interpolated from segments (the proxy drops
    `words`, see the 2026-10-04 entry) every gap is 0, so `split_long_atoms`'s "largest gap"
    is a tie and the stable sort took the first valid index each time: a long unpunctuated run
    was peeled into 3-word atoms (1264 of 1473 atoms on the gta video, and a selected clip
    starting "is the existential"). equal gaps now break toward the atom's temporal middle;
    the same transcript gives 307 atoms, median 6.1 s. real word timings rarely tie, so this
    only changes the degenerate case.
  - **bug: cp1252 transcript.** `transcript.json` and `selected.json` were written with the
    platform default encoding and read back as utf-8; one accented word in the dude perfect
    transcript crashed atomize. both writes now pass `encoding="utf-8"` (the other stage files
    go through `json.dumps`, which escapes non-ascii).
  - **bug: doubled words at every 10-minute chunk boundary** ("secretly secretly break break
    through through"), in every run. stitching only dropped overlap-zone words whose start and
    end matched within 100 ms; interpolated times from two chunks drift by hundreds of ms. an
    overlap-zone word is now also a duplicate when it overlaps in time a word already emitted.
    still timing-only, as spec 4.2 asks.
  - **the free proxy, not the pipeline, sets wall time.** pipeline compute is a few minutes per
    hour of audio (transcribe 53-110 s, every other non-llm stage under 30 s together); the rest is
    rate-limit waiting. `gemini-3.1-flash-lite` ran out for the day after roughly 300 calls
    (429 with no reset hint; a clean 60-min run then took 26 min and still fell back on 22 of
    40 judges). `gemini-2.5-flash-lite` and `gemini-2.5-flash` were 404 or 429 on the proxy the
    same afternoon. the final pass below therefore ran on the `gemini-pro` alias
    (`gemini-3-flash-preview`), the only model that passed the judge schema at the time,
    through scratch copies of the configs with the two llm keys switched; the committed
    configs keep `gemini-flash`. each final run used an empty llm cache so cost is not hidden
    by cache hits.
    the preview model's quota ran out too during the last video (gta): 87 rate-limit waits,
    2h16m wall, and 21 of 40 judge calls still fell back, so that run is degraded and is
    marked so in the readme table.
  - **60-minute cost check.** the 60.0-min episode used 41 llm calls, 78,257 tokens in and
    8,146 out. the code's flat placeholder rate gives $0.043. that rate is not a real price
    (the proxy is free and its upstream billing is unknown), but the token count is real: at
    $0.50 the budget allows about $5.80 per million tokens, well above any flash-tier list
    price. transcription adds about $0.04 per audio hour (spec figure, not measured). verdict:
    under $0.50, with the tokens, not the dollar figure, as the evidence.
  - **clip quality (informal, not a golden set).** read every top-3 transcript with its
    neighbouring atoms, watched contact sheets of the cuts. most top clips are real, self-
    contained moments with a hook in the first line: steve martin's "you met me" autograph card,
    the jokers waiter asking an old couple whether they can still chew, the stranger who plays
    car salesman on the phone, the dude perfect cannon on the pirate ship. failures seen:
    starts one sentence early ("twins? ladies and gentlemen..."), a smartless clip that starts
    mid-sentence inside a lowercase, unpunctuated stretch of the transcript (groq through the
    proxy sometimes returns whole segments without punctuation, so no atom edge lands on a
    sentence start), an episode intro picked as the top smartless clip, and clips that end on
    reaction rather than a closing line. no tier-1 annotations exist, so misses are not
    measured.
  - still open: the golden set (hit@5, recall_pool, trap_rate need human annotations;
    spec 11.1). the per-run numbers are in the readme status table.


- **2026-11-16: focus and live-clipper plan (owner direction).** priority content is prank and
  stranger-interaction comedy (Impractical Jokers first; NicolasCold, Bonsov and Family Friendly
  once the owner confirms the links). podcasts stay supported but get no more tuning. a live
  Twitch auto-clipper for GTA 6 launch is designed but not built; see docs/NEXT.md.

- **2026-11-18: window mode (`clipper/window.py`) for the live clipper.** my-live-stream-auto-clipper
  cuts a ~60 s window around a chat/audio spike and needs one judged, boundary-refined clip from
  it. the full pipeline cannot take that input (probe rejects sources under 60 s, and generate /
  prefilter / select exist to search a long pool), so window mode runs extract audio -> groq ->
  atomize -> one judge call on the atoms around the spike -> refine -> ranking composite, reusing
  `_judge_one`, `refine_candidate` and `score_components` unchanged. it imports the groq
  transcriber directly rather than `stages/transcribe.py`, so a window never loads faster-whisper.

- **2026-11-18: proxy fallback header and a configurable transcription model.** freellmapi now
  treats a concrete model id as a strict pin and accepts `X-Fallback-Models` for siblings
  (freellmapi docs/en/CAPACITY.md). `complete_structured` takes `fallback_models`; when the caller
  passes none it uses the alias's default from `registry.py`, so every judge call on the new
  `gemma-31b` alias (gemma-4-31b-it, 1000 requests/day per key) falls back to gpt-oss-120b, then
  llama-3.3-70b, without a config change. aliases without defaults send no header and stay
  pinned, as before. `GroqTranscriber(model=...)` lets the live clipper send `whisper-1`, which
  the proxy routes over every configured whisper deployment (checked live: it answered from groq
  whisper-large-v3-turbo); the default stays the pinned groq id.

- **2026-12-02: review feedback from a second developer.** `.gitignore`: `media/` matched
  `clipper/media/` as well as the top-level download folder, so any new file in that package was
  silently ignored (the three tracked files were unaffected). Now `/media/` and `/runs/`.
  Gemini was reported flaky on the proxy and groq's llama the reliable one, so `gemini-flash` gets
  `llama-3.3-70b` as a fallback (it was a strict pin) and `llama-3.3-70b` is appended to the
  `gemini-3-flash` list. Not measured: a fallback model answers the same prompt, and the judge
  falls back to a flat score if its JSON does not validate, so a worse answer degrades quality
  rather than breaking a run. Also noted: `clipper go` stops at `pick` by default, so a first run
  produces no rendered clips unless `--until render` is passed.

- **2026-12-02: `clipper go` renders by default.** `--until` now defaults to `render` (was
  `pick`), so a first run, guided or `--no-input`, ends with the top `--clips` rendered as 9:16
  mp4s in `runs/<id>/clips/` plus the report, which links them. The reviewer's point was that a
  first run showed only plain cuts; the reason `pick` was the default (look before spending render
  time) still holds as an option, so `--until pick` and `--until discover` are unchanged. Render
  costs no llm calls, only local ffmpeg time (about 1.5x the clip length plus 15 s per clip,
  the estimate in `recommend.py`). The five-video table in the README was re-checked against the
  `stats.json` of each run (calls, tokens, cost, candidate counts): unchanged and still correct;
  this change does not touch discovery.
  Also: ruff 0.16 formats python blocks inside markdown, and `ruff format --check .` failed on
  the spec's hand-aligned schema sketch; `clipper-spec.md` is now excluded in `pyproject.toml`
  rather than re-wrapped.

- **2026-12-02: `--reframe top`, a reaction layout.** For commentary clips (the live clipper's
  `commentary --layout reaction`) the picture goes full width into the upper half (top at
  y=400, under a band for the hook line), captions sit inside the picture's bottom edge, and the
  rest of the 9:16 frame is plain dark (#101010, about 900 px for 16:9) where a facecam or a
  reaction can be put later. No face tracking and no compositing of a second video: that stays
  in the user's editor. A vertical source has nothing to put on top of and is cover-cropped as
  before. Tested by rendering the fixture and reading a frame: the lower area is flat.
