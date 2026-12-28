use super::*;
use crate::audio::whisper::{
  audio::vad::EnergyVad,
  constants::WINDOW_SAMPLES,
  result::{TranscriptionResult, TranscriptionSegment},
};

#[test]
fn seek_clips_from_timestamps() {
  assert_eq!(prepare_seek_clips(&[], 1000).unwrap(), vec![(0, 1000)]);
  assert_eq!(
    prepare_seek_clips(&[1.0, 2.0], 100_000).unwrap(),
    vec![(16_000, 32_000)]
  );
  assert_eq!(
    prepare_seek_clips(&[1.0], 100_000).unwrap(),
    vec![(16_000, 100_000)]
  );
  assert_eq!(
    prepare_seek_clips(&[0.0, 1.0, 2.0, 3.0], 100_000).unwrap(),
    vec![(0, 16_000), (32_000, 48_000)]
  );
}

#[test]
fn seek_clips_reject_negative_and_non_finite_timestamps() {
  use crate::audio::whisper::error::AudioError;
  // A usize cast would saturate -0.5 to sample 0 and silently transcribe
  // from the start; Swift's signed indices make the loop guard skip such
  // clips instead. Loud rejection is the documented divergence.
  assert!(matches!(
    prepare_seek_clips(&[-0.5, 1.0], 100_000),
    Err(AudioError::InvalidClipRange(_))
  ));
  assert!(matches!(
    prepare_seek_clips(&[f32::NAN], 100_000),
    Err(AudioError::InvalidClipRange(_))
  ));
}

#[test]
fn short_audio_yields_single_chunk() {
  let vad = EnergyVad::new();
  let samples = vec![0.1f32; 100_000];
  let chunks = VadChunker::new().chunk_all(&vad, &samples, WINDOW_SAMPLES, &[(0, samples.len())]);
  assert_eq!(chunks.len(), 1);
  assert_eq!(chunks[0].seek_offset(), 0);
  assert_eq!(chunks[0].samples_slice().len(), 100_000);
}

#[test]
fn long_audio_splits_at_silence_midpoint() {
  // 35 s: speech 0-20 s, silence 20-25 s, speech 25-35 s -> split inside
  // the silence.
  let mut samples = vec![0.5f32; 20 * 16_000];
  samples.extend(vec![0.0f32; 5 * 16_000]);
  samples.extend(vec![0.5f32; 10 * 16_000]);
  let vad = EnergyVad::new();
  let chunks = VadChunker::new().chunk_all(&vad, &samples, WINDOW_SAMPLES, &[(0, samples.len())]);
  assert_eq!(chunks.len(), 2);
  let split = chunks[1].seek_offset();
  assert!(
    (20 * 16_000..25 * 16_000).contains(&split),
    "split at {split} not inside the silence"
  );
  assert_eq!(
    chunks
      .iter()
      .map(|c| c.samples_slice().len())
      .sum::<usize>(),
    samples.len()
  );
}

#[test]
fn tiny_clip_inside_window_padding_produces_no_chunks() {
  // Ports the Swift loop guard `startIndex < seekClipEnd - windowPadding`:
  // a clip shorter than the padding yields nothing (and must not
  // underflow), matching Swift's signed arithmetic.
  let vad = EnergyVad::new();
  let samples = vec![0.5f32; 600_000];
  let chunks = VadChunker::new().chunk_all(&vad, &samples, WINDOW_SAMPLES, &[(0, 1_000)]);
  assert!(chunks.is_empty());
}

#[test]
fn trailing_silence_yields_wholly_silent_chunks() {
  // REACHABILITY PIN for coremlit issue #14's blank-audio drop (review
  // C1). It is tempting to argue that a wholly-silent chunk "cannot
  // normally arise, because VAD splits AT silence boundaries" — and to
  // conclude from that that a chunk emptied by the drop is a curiosity
  // rather than a bug. That premise is FALSE, and this test exists to
  // keep it falsified:
  //
  // `chunk_all` is a CONTIGUOUS chunker. `start = end` marches across the
  // whole clip and nothing is ever skipped; the VAD only chooses WHERE to
  // cut (the middle of the longest silence in the window's second half),
  // never WHAT to omit. Over an all-silent window
  // `find_longest_silence` spans the entire second half, so the cut lands
  // near `start + 0.75 * max_len` and the chunk BEFORE it is pure
  // silence — which a real model decodes to nothing but `[BLANK_AUDIO]`,
  // which `drop_blank_audio` then removes, leaving the chunk's result
  // with empty text.
  //
  // 40 s of speech followed by 60 s of silence, 30 s windows.
  let mut samples = vec![0.5f32; 40 * 16_000];
  samples.extend(vec![0.0f32; 60 * 16_000]);
  let vad = EnergyVad::new();
  let chunks = VadChunker::new().chunk_all(&vad, &samples, WINDOW_SAMPLES, &[(0, samples.len())]);

  let silent = chunks
    .iter()
    .filter(|chunk| {
      vad
        .voice_activity(chunk.samples_slice())
        .iter()
        .all(|active| !active)
    })
    .count();
  assert!(
    silent >= 1,
    "a contiguous chunker over trailing silence MUST emit at least one \
     wholly-silent chunk; got {silent} of {} chunks with lengths {:?}",
    chunks.len(),
    chunks
      .iter()
      .map(|c| c.samples_slice().len())
      .collect::<Vec<_>>()
  );
  // Nothing is dropped on the floor either — the chunks tile the clip.
  assert_eq!(
    chunks
      .iter()
      .map(|c| c.samples_slice().len())
      .sum::<usize>(),
    samples.len()
  );
}

#[test]
fn apply_seek_offsets_shifts_segments_and_words() {
  use crate::audio::whisper::result::WordTiming;
  let mut segment = TranscriptionSegment::new();
  segment.set_seek(100).set_start(1.0).set_end(2.0);
  segment.set_words(vec![WordTiming::new("hi", vec![1], 1.0, 1.5, 0.9)]);
  let mut segments = vec![segment];
  apply_seek_offsets(&mut segments, 32_000); // 2.0 s at 16 kHz
  assert_eq!(segments[0].seek(), 32_100);
  assert_eq!(segments[0].start(), 3.0);
  assert_eq!(segments[0].end(), 4.0);
  assert_eq!(segments[0].words_slice()[0].start(), 3.0);
  assert_eq!(segments[0].words_slice()[0].end(), 3.5);
}

#[test]
fn apply_result_seek_offset_stamps_seek_time_and_shifts_nested_times() {
  use crate::audio::whisper::result::WordTiming;
  let mut segment = TranscriptionSegment::new();
  segment.set_start(1.0).set_end(2.0);
  segment.set_words(vec![WordTiming::new("hi", vec![1], 1.0, 1.5, 0.9)]);
  let mut result = TranscriptionResult::new(
    "hi",
    vec![segment],
    "en",
    crate::audio::whisper::result::TranscriptionTimings::new(),
  );
  apply_result_seek_offset(&mut result, 32_000);
  assert_eq!(result.seek_time(), Some(2.0));
  let segment = &result.segments_slice()[0];
  assert_eq!(segment.start(), 3.0);
  assert_eq!(segment.words_slice()[0].end(), 3.5);
}

#[test]
fn apply_result_seek_offset_reanchors_a_short_window_without_collapsing_it() {
  // coremlit issue #107, codex round 2. `segment::window_span` guarantees a
  // window that held audio reports `end > start`, and BOTH the lump segment
  // and the language observation for that window are timed through it -- but
  // re-anchoring the chunk added the offset to each endpoint on its own, and
  // the two additions round independently. A chunk starting at 32_768_000
  // samples (2048 s) has an f32 ulp of 2.44e-4 s, above a one-sample duration
  // of 6.25e-5 s, so every endpoint absorbs onto 2048.0 and a probe that saw
  // audio reached the merged result as zero-width evidence.
  //
  // The audio a VAD run would need to reach that offset is 131 MB of f32, so
  // this drives the offset utility the finding names directly, through the
  // public constructors, with the spans a real short final window produces.
  //
  // Mutation proof: give `segment::shift_span` the per-endpoint body
  // `(start + offset_seconds, end + offset_seconds)` and both the observation
  // and the segment come back as `2048.0 .. 2048.0`.
  use crate::audio::whisper::{
    result::TranscriptionTimings,
    segment::window_span,
    transcribe::{LanguageDetection, LanguageObservation},
  };

  let (local_start, local_end) = window_span(0, 1);
  assert!(local_end > local_start, "the local span is valid going in");
  let mut segment = TranscriptionSegment::new();
  segment.set_start(local_start).set_end(local_end);
  let mut result = TranscriptionResult::new("hi", vec![segment], "es", TranscriptionTimings::new())
    .with_language_observations(vec![LanguageObservation::new(
      local_start,
      local_end,
      LanguageDetection::new("es", vec![("es".to_string(), 0.9)]),
    )]);

  apply_result_seek_offset(&mut result, 32_768_000);

  let observation = &result.language_observations_slice()[0];
  let segment = &result.segments_slice()[0];
  assert_eq!(observation.start(), 2048.0, "the chunk begins at 2048 s");
  assert!(
    observation.end() > observation.start(),
    "a kept probe cannot become zero-width evidence: {} .. {}",
    observation.start(),
    observation.end()
  );
  assert_eq!(
    observation.end(),
    observation.start().next_up(),
    "one ulp above the shifted start, not on it"
  );
  // The point of the shared helper: the observation and the segment describing
  // the SAME window stay equal by construction on the far side of the shift,
  // exactly as `window_span` keeps them equal on the near side.
  assert_eq!(
    (observation.start(), observation.end()),
    (segment.start(), segment.end()),
    "one re-anchoring contract, not two"
  );
}

#[test]
fn apply_seek_offsets_leaves_a_zero_length_segment_zero_length() {
  // The nudge is for a span that HAD an extent. A zero-length segment reaches
  // the shift on the VAD path before `TranscribeTask::run`'s `:217-218` filter
  // drops it, and inventing an extent for it here would hide it from that
  // filter.
  let mut segment = TranscriptionSegment::new();
  segment.set_start(0.0).set_end(0.0);
  let mut segments = vec![segment];
  apply_seek_offsets(&mut segments, 32_768_000);
  assert_eq!(
    (segments[0].start(), segments[0].end()),
    (2048.0, 2048.0),
    "no extent going in, no spurious extent coming out"
  );
}

fn assert_chunk_ranges_match_chunk_all<V: VoiceActivityDetector + ?Sized>(
  chunker: VadChunker,
  vad: &V,
  samples: &[f32],
  max_len: usize,
  clip_ranges: &[(usize, usize)],
) -> Vec<(usize, usize)> {
  let ranges = chunker.chunk_ranges(vad, samples, max_len, clip_ranges);
  let chunks = chunker.chunk_all(vad, samples, max_len, clip_ranges);
  assert_eq!(ranges.len(), chunks.len());
  for (&(start, end), chunk) in ranges.iter().zip(&chunks) {
    assert!(
      start <= end && end <= samples.len(),
      "range ({start}, {end}) out of bounds for len {}",
      samples.len()
    );
    assert_eq!(start, chunk.seek_offset());
    assert_eq!(end - start, chunk.samples_slice().len());
    assert_eq!(&samples[start..end], chunk.samples_slice());
  }
  ranges
}

#[test]
fn chunk_ranges_matches_chunk_all_on_short_and_empty_inputs() {
  let vad = EnergyVad::new();
  let chunker = VadChunker::new();

  let empty_ranges = assert_chunk_ranges_match_chunk_all(chunker, &vad, &[], WINDOW_SAMPLES, &[]);
  assert_eq!(empty_ranges, vec![(0, 0)]);

  let short = vec![0.1f32; 100_000];
  let short_ranges =
    assert_chunk_ranges_match_chunk_all(chunker, &vad, &short, WINDOW_SAMPLES, &[(0, short.len())]);
  assert_eq!(short_ranges, vec![(0, 100_000)]);
}

#[test]
fn chunk_ranges_matches_chunk_all_on_multi_chunk_inputs() {
  let vad = EnergyVad::new();
  let chunker = VadChunker::new();

  let mut samples = vec![0.5f32; 20 * 16_000];
  samples.extend(vec![0.0f32; 5 * 16_000]);
  samples.extend(vec![0.5f32; 10 * 16_000]);
  let ranges = assert_chunk_ranges_match_chunk_all(
    chunker,
    &vad,
    &samples,
    WINDOW_SAMPLES,
    &[(0, samples.len())],
  );
  assert_eq!(ranges.len(), 2);
  assert_eq!(ranges[0].0, 0);
  assert_eq!(ranges[0].1, ranges[1].0);
  assert_eq!(ranges[1].1, samples.len());

  let mut trailing_silence = vec![0.5f32; 40 * 16_000];
  trailing_silence.extend(vec![0.0f32; 60 * 16_000]);
  let trailing_ranges = assert_chunk_ranges_match_chunk_all(
    chunker,
    &vad,
    &trailing_silence,
    WINDOW_SAMPLES,
    &[(0, trailing_silence.len())],
  );
  assert_eq!(
    trailing_ranges
      .iter()
      .map(|&(start, end)| end - start)
      .sum::<usize>(),
    trailing_silence.len()
  );
}

#[test]
fn chunk_ranges_matches_chunk_all_on_short_and_out_of_bounds_clips() {
  let vad = EnergyVad::new();
  let chunker = VadChunker::new();
  let samples = vec![0.5f32; 600_000];

  // Short clip (< window_padding) yields no ranges and never underflows.
  let tiny =
    assert_chunk_ranges_match_chunk_all(chunker, &vad, &samples, WINDOW_SAMPLES, &[(0, 1_000)]);
  assert!(tiny.is_empty());

  // Clip ending past `samples.len()` is clamped to `samples.len()`.
  let clamped = assert_chunk_ranges_match_chunk_all(
    chunker,
    &vad,
    &samples,
    WINDOW_SAMPLES,
    &[(500_000, 900_000)],
  );
  assert_eq!(clamped, vec![(500_000, 600_000)]);

  // Long out-of-bounds clip whose `start + max_len < clip_end` still clamps cleanly.
  let long_oob = assert_chunk_ranges_match_chunk_all(
    chunker,
    &vad,
    &samples,
    WINDOW_SAMPLES,
    &[(500_000, 2_000_000)],
  );
  assert_eq!(long_oob, vec![(500_000, 600_000)]);

  // Clips starting at or beyond `samples.len()` yield nothing.
  let past_end = assert_chunk_ranges_match_chunk_all(
    chunker,
    &vad,
    &samples,
    WINDOW_SAMPLES,
    &[(600_000, 900_000), (700_000, 900_000)],
  );
  assert!(past_end.is_empty());
}

#[test]
fn chunk_ranges_and_chunk_all_handle_extreme_clip_endpoints_and_padding() {
  let vad = EnergyVad::new();
  let chunker = VadChunker::new();
  let samples = vec![0.5f32; 48_000];
  let max_len = 32_000;
  let high_bit = 1usize << (usize::BITS - 1);

  for endpoint in [high_bit, usize::MAX] {
    let ranges =
      assert_chunk_ranges_match_chunk_all(chunker, &vad, &samples, max_len, &[(0, endpoint)]);
    assert!(
      !ranges.is_empty(),
      "extreme endpoint {endpoint} must cover the available samples"
    );
    assert_eq!(ranges[0].0, 0);
    assert_eq!(ranges.last().unwrap().1, samples.len());
    assert_eq!(
      ranges
        .iter()
        .map(|&(start, end)| end - start)
        .sum::<usize>(),
      samples.len()
    );
  }

  let max_padding = VadChunker::new().with_window_padding(usize::MAX);
  let empty = assert_chunk_ranges_match_chunk_all(
    max_padding,
    &vad,
    &samples,
    max_len,
    &[(0, samples.len()), (0, high_bit), (0, usize::MAX)],
  );
  assert!(empty.is_empty());
}

#[test]
fn chunk_ranges_and_chunk_all_constrain_oversized_and_malformed_vad_splits() {
  struct OversizedOffsetVad;
  impl VoiceActivityDetector for OversizedOffsetVad {
    fn voice_activity(&self, samples: &[f32]) -> Vec<bool> {
      vec![false; samples.len().div_ceil(self.frame_length_samples()).max(1)]
    }

    fn frame_length_samples(&self) -> usize {
      1_600
    }

    fn frame_to_sample(&self, _frame: usize) -> usize {
      usize::MAX
    }
  }

  let samples = vec![0.5f32; 960_000];
  let chunker = VadChunker::new();
  let ranges = assert_chunk_ranges_match_chunk_all(
    chunker,
    &OversizedOffsetVad,
    &samples,
    480_000,
    &[(0, 560_000)],
  );
  assert_eq!(ranges, vec![(0, 480_000), (480_000, 560_000)]);

  struct MalformedSilenceVad(Option<(usize, usize)>);
  impl VoiceActivityDetector for MalformedSilenceVad {
    fn voice_activity(&self, _samples: &[f32]) -> Vec<bool> {
      vec![false; 4]
    }

    fn frame_length_samples(&self) -> usize {
      1_600
    }

    fn find_longest_silence(&self, _frames: &[bool]) -> Option<(usize, usize)> {
      self.0
    }
  }

  for malformed in [Some((10, 2)), Some((3, 3)), Some((0, 100))] {
    let ranges = assert_chunk_ranges_match_chunk_all(
      chunker,
      &MalformedSilenceVad(malformed),
      &samples,
      480_000,
      &[(0, 560_000)],
    );
    assert_eq!(ranges, vec![(0, 480_000), (480_000, 560_000)]);
  }

  // Non-advancing split on a 1-sample window falls back to `end` rather than stalling.
  let tiny = vec![0.0f32; 4];
  let unit_ranges = assert_chunk_ranges_match_chunk_all(
    VadChunker::new().with_window_padding(0),
    &EnergyVad::new(),
    &tiny,
    1,
    &[(0, tiny.len())],
  );
  assert_eq!(unit_ranges, vec![(0, 1), (1, 2), (2, 3), (3, 4)]);
}
