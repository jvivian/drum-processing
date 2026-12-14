# drumprep

[![CI](https://github.com/jvivian/drum-processing/actions/workflows/ci.yml/badge.svg)](https://github.com/jvivian/drum-processing/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

One CLI call to convert DJI clips + REAPER stems into a folder of
upload-ready, synced, mixed, normalized, black-and-white take clips

![CLI](docs/drumprep-cli-2.0.png)


## Pipeline

```
ingest   discover + ffprobe every clip and stem → drumprep.json
sync     onset-envelope GCC-PHAT: per-clip offset + clock drift, by window agreement [review]
mix      pan/gain the stems → sum → two-pass EBU R128 to −14 LUFS / −1 dBTP
takes    auditok activity detection on the MIDI stem → take boundaries         [review]
render   one ffmpeg pass per take: trim, drift-correct, grayscale, mux studio audio
```

## Install

```bash
conda create -n drumprep -c conda-forge python=3.12 ffmpeg numpy scipy
conda activate drumprep
pip install -e .
```

`ffmpeg` must be the conda-forge build (NVENC-enabled). NVENC is detected at runtime and
falls back to `libx264 -crf 18` automatically (e.g. under WSL2 without GPU passthrough).

## Usage

```bash
drumprep run   /path/to/session       # walk the whole pipeline
drumprep run   /path/to/session --yes # unattended (no review screens)

# or run one stage at a time (each reads/writes the same manifest):
drumprep ingest /path/to/session
drumprep sync   /path/to/session
drumprep mix    /path/to/session
drumprep takes  /path/to/session
drumprep render /path/to/session
drumprep status /path/to/session      # show the manifest
drumprep clean  /path/to/session      # delete disposable work/ intermediates
```

`run` also takes `--from/--to` to walk a sub-range (`--from takes` re-detects and
re-renders while reusing the existing sync and mix) and `--rm` to drop `work/` afterwards.
`run` and `render` take `--stems` to also write per-take stem WAVs (off by default).

A session directory just needs the DJI originals (`*.MP4`, HEVC preferred over any
`-converted` copies) and the REAPER stem WAVs (`*-STL.wav`, `*-STR.wav`, `*Addictive
Drums*.wav`). Sources are never modified; output lands in `out/`.

## Configuration

Drop an optional `drumprep.toml` in the session dir to override defaults (mix balance,
loudness targets, take-detection thresholds, sync tolerances, output encoding):

```toml
[mix]
target_lufs = -14.0
target_true_peak = -1.0

[[mix.stem]]
match = "STL"
pan = -0.5

[[mix.stem]]
match = "Addictive Drums"
gain_db = -2.5      # relative balance only — absolute level comes from normalization

[takes]
max_silence_s = 20.0
min_take_s = 20.0
```

## Methods

### Aligning camera clips to the studio audio

Every clip has to be placed on the REAPER timeline before anything can be cut. The
camera's built-in mic and the studio stems capture the same drums, so cross-correlation
is the obvious tool — but the obvious version of it does not work here.

**Why raw GCC-PHAT fails.** GCC-PHAT cross-correlates two signals with phase-transform
weighting (`R /= |R|`), which whitens the cross-spectrum and makes the result largely
insensitive to frequency-response differences. That is normally exactly right for a tinny
action-cam mic versus close-mic'd studio tracks. In practice it sat at the noise floor:
camera audio against the summed stems scored a confidence (correlation peak ÷ median) of
about **13**, while a positive control — a 60 s slice of the reference correlated against
the reference itself — scored **1528**. The two recordings share no fine waveform
structure: the stems are close-mic'd and partly sample-triggered, the camera hears a room.

**What works: onset envelopes.** What the recordings *do* share is *when* the hits happen.
So drumprep correlates **onset-strength envelopes** rather than waveforms:

1. Decode both sides to mono 16 kHz.
2. Compute a half-wave-rectified **spectral flux** envelope — per STFT frame, the sum of
   positive changes in magnitude across bins — at an 80-sample hop, i.e. a **200 Hz
   envelope (5 ms bins)**. For a 60-minute reference this runs in chunks so a full STFT
   magnitude matrix is never materialized.
3. Run GCC-PHAT on the envelopes, with parabolic interpolation around the peak for
   sub-bin precision.

On real sessions this lifts confidence from ~13 to well clear of the noise floor on true
matches. Confidence (peak ÷ median) is taken over valid lags only — the zero-padded part
of the FFT used to dilute the median, so the same windows scored 18 or 37 depending on how
close the reference length sat to a power of two. Scores in manifests written before
this change are on that older, inflated scale.

**Accepting a clip on agreement, not on a score.** A single global correlation isn't
enough, because a clip can contain stretches that aren't in the audio at all (the camera
rolls while REAPER is stopped). So each clip is cut into windows — 60 s every 30 s; 30 s
every 15 s under 3 minutes; half the clip every quarter under a minute — and each window
is correlated against the whole reference. A window's offset is attributed to its
**centre**, which is where it measures under drift (attributing it to its start biased
every offset by about −6 ms; re-syncing an older session shifts its offsets by roughly
+6 ms for that reason).

No window is accepted or rejected on its own score. Correct windows routinely score
18–25 and a fixed floor of 27 used to discard them, turning correctly located clips into
"no match". Instead drumprep looks for windows that **agree**: two windows agree if their
offsets differ by at most 50 ms plus 300 ppm of the time between them. The largest
agreeing group is refined by fitting a line and keeping windows within 25 ms of it, and
windows whose offset is physically impossible (`-clip_duration ≤ offset ≤ audio_duration`)
never take part. On real sessions 60–94% of windows land in that group (3 of 5 to 58 of 62). In negative
controls (clips against the wrong session or a time-reversed reference) two windows
occasionally agree by chance; three essentially never do.

Each clip gets a status, and **only `ok` clips are cut and rendered**:

- **ok** — at least three agreeing windows, two of them non-overlapping, and a line fit
  within 10 ms RMS (and, if drift was fitted, under ±300 ppm).
- **review** (`low_confidence`) — a weaker candidate: two agreeing windows with a
  distinctive peak (peak ≥ 1.5× the best rival more than 0.5 s away), any clip under
  60 s (never accepted automatically), or, under 3 minutes, a distinctive whole-clip
  correlation.
- **no match** — everything else. The best-guess offset is still recorded.

The review screen shows every clip's candidate offset and how many windows agree on it
(`agree 37/43`). From there you can preview an A/B clip (camera left, studio right),
**accept the candidate** (a no-match guess asks for confirmation), **nudge** it, **set an
absolute offset**, **skip** the clip, or **re-estimate** it. Accepted, nudged and set
offsets are marked manual; they and skips survive a re-run of `sync`, and re-estimate
clears them. Leaving review, or running with `--yes`, prints which clips are left out.

**Drift.** The agreeing windows are least-squares fit to

```
offset(t) = a + b·t
```

where `a` is the offset at clip time 0 and `b` the clock-rate error. Drift is only fitted
from windows spanning at least 120 s; a second pass then re-correlates each agreeing
window within ±1 s of the line on a drift-corrected envelope, which tightens the fit (kept
only if at least 80% of the agreeing windows survive, it fits no worse, and it stays within
25 ms of the first line). The camera's drift is very stable — **−186 to −190 ppm** on every
long clip — while a slope fitted over a few minutes is not. So clips whose agreeing windows
span under 10 minutes take the session's median drift from the long clips, pivoted about
their own windows' centre so their offset there is unchanged: always if they had no drift
fit of their own, otherwise only when their own slope is within three standard errors of
the session's (a clip that clearly measures something else keeps it). These show `prior`
next to the drift.

A session with no clip long enough to supply that median gets no prior, and a clip matched
only over a short stretch then gets **zero** drift — about 0.2 s of error per 20 minutes
away from where it was matched. If that applies, set the camera's drift yourself:

```toml
[sync]
drift_prior_ppm = -188.0   # e.g. the median of another session's long clips
```

Measured on real sessions: residuals of **0.8–3.1 ms**. `scripts/bench_sync.py <session>…`
re-runs sync on real sessions without writing anything, with a reversed-reference
negative control per clip.

### Clock drift, and why the video is retimed instead of the audio

−190 ppm is about 0.68 s per hour — some 170 ms across a 15-minute take, already past the
ITU-R BT.1359 lip-sync threshold and very visible on drums, where the stick hit and the
transient have to coincide. Since `offset(t) = a + b·t`, the studio time matching camera
time `t` is

```
audio_time(t) = a + (1 + b)·t
```

The correction is applied to the **video**, never the audio: the render scales
presentation timestamps by `(1 + b)` (`setpts=(PTS-STARTPTS)*(1+b)`) while the studio mix
plays untouched from `a + (1+b)·clip_in`. At these ratios that duplicates or drops a
handful of frames across an hour — imperceptible — and the good signal is never resampled.

### Why clips are matched by correlation, not timestamps

DJI filenames encode a wall-clock start time, which looks like a free shortcut. It isn't:
the REAPER render is a **compacted** timeline. On one session the audio advanced only
~20 s across a 16-minute gap in the camera's wall clock, because recording was stopped and
restarted between takes. Filename timestamps therefore can't locate a clip in the render,
and every clip is placed by correlation alone.

The stems need no alignment of their own — rendered over identical project bounds they are
sample-locked, so they're simply summed at t = 0.

### Finding takes on the MIDI stem

Take boundaries come from activity detection (`auditok`), but *which signal* it runs on
decides everything. The room mics hear the backing music all session, so on the summed mix
a long idle stretch still looks "active" and takes come out far too long. The **Addictive
Drums stem only carries signal when the kit is actually struck**, making it a clean "am I
playing?" gate; drumprep detects on it and falls back to the mix only when no such stem
exists. On one session this took the same audio from 7 takes to 17.

The split threshold is the interesting parameter. Backing tracks contain drumless sections
up to ~20 s and real breaks run longer, so `max_silence_s` defaults to **20 s** — long
enough that a drumless bridge keeps a take whole, short enough that putting the sticks down
starts a new one. `auditok` is used rather than ffmpeg's `silencedetect` precisely because
`max_silence` gives that hysteresis; `silencedetect` is sample-instantaneous and fragments
a pause the moment one sample crosses the threshold. A pre-roll and a 3 s post-roll are
added back so the room mics' cymbal decay isn't clipped after the last MIDI note.

Detected regions live on the audio timeline and are mapped back through each clip's offset
and drift to whichever clip was filming at the time.

### Loudness: normalize the sum, never the stems

Per-stem gain in the config is **relative balance only**. Absolute level comes from a
single EBU R128 pass over the *summed* mix, targeting −14 LUFS / −1 dBTP.

Normalizing stems individually is the tempting mistake, and it doesn't merely get the
number wrong — it destroys the mix: forcing a quiet room mic up to the same loudness as a
close kit mic is a remix, not a normalization, and the sum lands several dB hot anyway. The
pass is also deliberately **two-pass** — one-pass `loudnorm` is a *dynamic* normalizer whose
time-varying gain audibly pumps on drum transients, while two-pass measures first and then
applies a single linear gain. `pyloudnorm` only measures and reports the result; ffmpeg
does the render, so there's a true-peak limiter in the path.

Stems are resampled to 48 kHz to match the video, removing a resample at every join.

### Render

One ffmpeg invocation per take, decoding and encoding exactly once:

- **The source is the HEVC original**, not a `-converted` copy — one lossy generation
  instead of two.
- **Streams are mapped explicitly** (`0:v:0` plus the master mix). DJI files carry extra
  data streams and a rotated MJPEG thumbnail that a bare `0:v` would happily pick up, and
  the camera's own audio is simply never mapped — so "mute the camera track" stops being a
  step.
- Grayscale is `hue=s=0` (zeroing chroma in YUV, essentially free); a `rec709_luma`
  weighting is also available, since the two give visibly different greys on a coloured kit.
- Output is forced to **CFR** — DJI clips are sometimes VFR, which combined with `setpts`
  retiming would reintroduce drift.
- **NVENC is probed at runtime**, not merely looked up: under WSL2 ffmpeg lists
  `h264_nvenc` but fails to initialize it, so drumprep runs a tiny null-encode and falls
  back to `libx264 -crf 18` when that fails.
- With `--stems` (or `output.sidecars = true`), per-take stem WAVs are written beside each
  MP4, so any take can be remixed in a DAW with everything already aligned at 00:00. Off by
  default — the MP4 already carries the finished mix.

### Manifest-driven stages

Every stage is a pure function over one `drumprep.json` in the session directory: read the
manifest, do the work, write the results back. Nothing recomputes what an earlier stage
recorded, so any stage re-runs independently, the pipeline is resumable, and sources are
only ever read.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check drum_processing/ tests/
```

## License

MIT — see [LICENSE](LICENSE). © John Vivian.
