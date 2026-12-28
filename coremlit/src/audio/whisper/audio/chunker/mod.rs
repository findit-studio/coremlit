//! VAD-based chunking of long audio into windows the encoder can take.
//!
//! Ports `WhisperKit/Core/Audio/AudioChunker.swift` (`VADAudioChunker`) and
//! `DecodingOptions.prepareSeekClips`
//! (`Utilities/Extensions+Internal.swift:112-130`).

use crate::audio::whisper::{
  audio::vad::VoiceActivityDetector,
  constants::SAMPLE_RATE,
  error::{AudioError, InvalidClipRange},
  result::{TranscriptionResult, TranscriptionSegment},
  segment::shift_span,
};

#[cfg(test)]
mod tests;

/// Default samples to stop early before a clip's end, preventing
/// end-of-clip hallucinations (`AudioChunker.swift:47`, 1 s at 16 kHz).
pub const DEFAULT_WINDOW_PADDING: usize = 16_000;

/// One chunk of a longer input: its samples and where they began.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioChunk {
  seek_offset: usize,
  samples: Vec<f32>,
}

impl AudioChunk {
  /// Builds a chunk from its absolute start sample and samples.
  pub fn new(seek_offset: usize, samples: impl Into<Vec<f32>>) -> Self {
    Self {
      seek_offset,
      samples: samples.into(),
    }
  }

  /// Absolute sample index this chunk starts at in the original input.
  #[inline(always)]
  pub const fn seek_offset(&self) -> usize {
    self.seek_offset
  }

  /// The chunk's samples.
  #[inline(always)]
  pub const fn samples_slice(&self) -> &[f32] {
    self.samples.as_slice()
  }
}

/// The sample a clip timestamp actually lands on — the ONE rounding
/// [`prepare_seek_clips`] applies to a `clip_timestamps` entry, named so that a
/// caller which COMPUTES a clip time can ask where it will land instead of
/// assuming its own seconds-domain arithmetic survives the trip.
///
/// It exists for `crate::audio::whisper::stream::agreement`'s watermark, which
/// is read in BOTH coordinate systems: `LocalAgreement::watermark_filtered`
/// compares it against word starts in seconds, and
/// `LocalAgreement::decoding_options_for_next` hands the same value to
/// `clip_timestamps`, where this rounding decides which audio the next stride
/// re-reads. A seconds-domain step too small to change this value moves the
/// filter and not the clip (#94, codex round 7 on PR #95, finding 2), so the
/// engine asks this function rather than inventing a second rounding of its own.
///
/// `as usize` saturates: a negative or non-finite input lands on `0`, which
/// [`prepare_seek_clips`] rejects before ever calling this.
#[inline]
pub(crate) fn clip_seek_sample(seconds: f32) -> usize {
  (seconds * SAMPLE_RATE as f32).round() as usize
}

/// Turns `clip_timestamps` seconds into `(start, end)` sample ranges.
///
/// Ports `DecodingOptions.prepareSeekClips`
/// (`Extensions+Internal.swift:112-130`): empty input becomes one
/// full-range clip; an odd final timestamp runs to `content_frames`; pairs
/// are consumed in order. Ordering and upper bounds are NOT validated,
/// like Swift.
///
/// # Errors
/// [`AudioError::InvalidClipRange`] for a negative or non-finite
/// timestamp. This is a deliberate, documented divergence: Swift keeps the
/// signed sample index and lets the chunk loop's bounds guard silently
/// skip such clips, but a `usize` cast would saturate `-0.5` to `0` and
/// silently transcribe from the start instead — rejecting loudly is the
/// only faithful-or-better option.
pub fn prepare_seek_clips(
  clip_timestamps: &[f32],
  content_frames: usize,
) -> Result<Vec<(usize, usize)>, AudioError> {
  if let Some(&bad) = clip_timestamps.iter().find(|t| !t.is_finite() || **t < 0.0) {
    return Err(AudioError::InvalidClipRange(InvalidClipRange::new(
      bad, bad,
    )));
  }
  let mut seek_points: Vec<usize> = clip_timestamps
    .iter()
    .map(|&seconds| clip_seek_sample(seconds))
    .collect();
  if seek_points.is_empty() {
    seek_points.push(0);
  }
  if seek_points.len() % 2 == 1 {
    seek_points.push(content_frames);
  }
  Ok(
    seek_points
      .chunks(2)
      .map(|pair| (pair[0], pair[1]))
      .collect(),
  )
}

/// Shifts segments (seek, times, and word times) by an absolute chunk
/// offset, re-anchoring per-chunk results into the original timeline.
///
/// Ports `TranscriptionUtilities.updateSegmentTimings`
/// (`TranscriptionUtilities.swift:55-69`) applied per segment as the
/// chunker's `updateSeekOffsetsForResults` does (`AudioChunker.swift:14-39`).
/// Re-anchors a whole per-chunk result: stamps [`TranscriptionResult`]'s
/// `seek_time`, shifts every segment and word, and shifts every
/// [`TranscriptionResult::language_observations_slice`] span.
///
/// Ports the result-level half of `updateSeekOffsetsForResults`
/// (`AudioChunker.swift:14-39`, `seekTime` assignment at `:29`);
/// [`apply_seek_offsets`] is its per-segment core.
///
/// **Rust-only addition, no Swift counterpart:** the language-observation
/// shift (coremlit issue #107). Those spans are stated in the same time base as
/// the segments beside them, so re-anchoring one and not the other would leave a
/// merged VAD transcript holding chunk-relative probe spans against absolute
/// segment times — the exact confusion this function exists to prevent. Swift
/// has nothing to shift here because it never carries the observations at all.
///
/// # One re-anchoring contract
///
/// Observations and segments both shift through
/// [`crate::audio::whisper::segment`]'s `shift_span`, the far-side counterpart
/// of the `window_span` that timed them: it preserves that helper's
/// nonempty-window guarantee across the shift, so a short final window's probe
/// and its segment still agree — and still have an extent — after a chunk
/// offset large enough for the two endpoint additions to round onto each other.
/// Adding the offset to each endpoint independently gave that guarantee back at
/// the door: a valid local `0.0 .. 1/16000` shifted by 32_768_000 samples
/// reached the merged result as `2048.0 .. 2048.0`.
pub fn apply_result_seek_offset(result: &mut TranscriptionResult, seek_offset: usize) {
  let seek_seconds = seek_offset as f32 / crate::audio::whisper::constants::SAMPLE_RATE as f32;
  result.set_seek_time(seek_seconds);
  apply_seek_offsets(result.segments_slice_mut(), seek_offset);
  for observation in result.language_observations_slice_mut() {
    let (start, end) = shift_span(observation.start(), observation.end(), seek_seconds);
    observation.set_start(start).set_end(end);
  }
}

/// Shifts segments (seek, times, and word times) by an absolute chunk
/// offset — the per-segment core of [`apply_result_seek_offset`].
///
/// Ports `TranscriptionUtilities.updateSegmentTimings`
/// (`TranscriptionUtilities.swift:55-69`). The segment span re-anchors through
/// [`crate::audio::whisper::segment`]'s `shift_span` — see
/// [`apply_result_seek_offset`]'s own doc for the contract, and the body for
/// why the word spans do not.
pub fn apply_seek_offsets(segments: &mut [TranscriptionSegment], seek_offset: usize) {
  let seek_seconds = seek_offset as f32 / SAMPLE_RATE as f32;
  for segment in segments {
    segment.set_seek(segment.seek() + seek_offset);
    let (start, end) = shift_span(segment.start(), segment.end(), seek_seconds);
    segment.set_start(start).set_end(end);
    // The WORDS keep the plain addition. Their spans carry a guarantee ACROSS
    // the list -- `find_alignment`'s `w[i].end() <= w[i + 1].start() + 1e-4`
    // (see `stream::agreement`'s module doc) -- and the nudge is per span, so
    // applying it here would break that ordering in exactly the regime it
    // fires in: two adjacent sub-ulp words both absorb onto the same shifted
    // instant, and nudging each end alone puts `w[i].end()` one ulp (2.44e-4 s
    // at 2048 s) ABOVE `w[i + 1].start()`, past the 1e-4 tolerance. The plain
    // shift collapses them instead, which is degenerate but still ordered.
    for word in segment.words_slice_mut() {
      word.set_start(word.start() + seek_seconds);
      word.set_end(word.end() + seek_seconds);
    }
  }
}

/// VAD-driven chunker: splits overlong stretches at the middle of the
/// longest silence in each candidate window's second half.
///
/// Ports `VADAudioChunker` (`AudioChunker.swift:43-108`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadChunker {
  window_padding: usize,
}

impl Default for VadChunker {
  fn default() -> Self {
    Self::new()
  }
}

impl VadChunker {
  /// A chunker with the default 1 s window padding.
  #[inline(always)]
  pub const fn new() -> Self {
    Self {
      window_padding: DEFAULT_WINDOW_PADDING,
    }
  }

  /// The early-stop padding in samples.
  #[inline(always)]
  pub const fn window_padding(&self) -> usize {
    self.window_padding
  }

  /// Sets the early-stop padding.
  #[inline(always)]
  pub const fn set_window_padding(&mut self, samples: usize) -> &mut Self {
    self.window_padding = samples;
    self
  }

  /// Consuming form of [`Self::set_window_padding`].
  #[must_use]
  #[inline(always)]
  pub const fn with_window_padding(mut self, samples: usize) -> Self {
    self.window_padding = samples;
    self
  }

  /// Splits `samples` into `(start, end)` sample ranges of at most `max_len`,
  /// breaking at silence midpoints within the given seek clips, without
  /// copying any audio samples.
  ///
  /// Computes the exact same boundaries as [`Self::chunk_all`], with every
  /// returned `(start, end)` clamped to `samples.len()` so
  /// `&samples[start..end]` is always in bounds. Input no longer than
  /// `max_len` returns `vec![(0, samples.len())]` regardless of clips;
  /// otherwise each clip is walked window by window, and a clip shorter than
  /// the window padding yields nothing (Swift's signed
  /// `startIndex < seekClipEnd - windowPadding` loop guard).
  pub fn chunk_ranges<V>(
    &self,
    vad: &V,
    samples: &[f32],
    max_len: usize,
    clip_ranges: &[(usize, usize)],
  ) -> Vec<(usize, usize)>
  where
    V: VoiceActivityDetector + ?Sized,
  {
    if samples.len() <= max_len {
      return vec![(0, samples.len())];
    }
    let mut ranges = Vec::new();
    for &(clip_start, clip_end) in clip_ranges {
      let mut start = clip_start;
      // Saturating subtraction avoids underflow when a clip is shorter than
      // the padding and avoids signed-cast overflow/wrapping on large
      // `usize` endpoints or paddings.
      while start < clip_end.saturating_sub(self.window_padding) {
        if start >= samples.len() {
          break;
        }
        let mut end = clip_end;
        let window_end = start.saturating_add(max_len);
        if window_end < end {
          end = self.split_on_middle_of_longest_silence(
            vad,
            samples,
            start,
            samples.len().min(window_end),
          );
        }
        if end <= start {
          break;
        }
        ranges.push((start, end.min(samples.len())));
        start = end;
      }
    }
    ranges
  }

  /// Splits `samples` into chunks of at most `max_len`, breaking at
  /// silence midpoints within the given seek clips.
  ///
  /// Ports `VADAudioChunker.chunkAll` (`AudioChunker.swift:66-108`): input
  /// no longer than `max_len` returns whole as one chunk regardless of
  /// clips; otherwise each clip is walked window by window, and a clip
  /// shorter than the window padding yields nothing (Swift's signed
  /// `startIndex < seekClipEnd - windowPadding` loop guard).
  ///
  /// Allocates an owned [`AudioChunk`] per range; callers that already hold
  /// `samples` can call [`Self::chunk_ranges`] to borrow `&samples[start..end]`
  /// directly without copying.
  pub fn chunk_all<V>(
    &self,
    vad: &V,
    samples: &[f32],
    max_len: usize,
    clip_ranges: &[(usize, usize)],
  ) -> Vec<AudioChunk>
  where
    V: VoiceActivityDetector + ?Sized,
  {
    self
      .chunk_ranges(vad, samples, max_len, clip_ranges)
      .into_iter()
      .map(|(start, end)| AudioChunk::new(start, &samples[start..end]))
      .collect()
  }

  /// Ports `splitOnMiddleOfLongestSilence` (`AudioChunker.swift:54-65`):
  /// only the window's second half is searched, aiming for the longest
  /// possible chunk; without silence the full window is kept.
  fn split_on_middle_of_longest_silence<V>(
    &self,
    vad: &V,
    samples: &[f32],
    start: usize,
    end: usize,
  ) -> usize
  where
    V: VoiceActivityDetector + ?Sized,
  {
    if end <= start {
      return end;
    }
    let mid = start + (end - start) / 2;
    let activity = vad.voice_activity(&samples[mid..end]);
    match vad.find_longest_silence(&activity) {
      Some((silence_start, silence_end))
        if silence_start < silence_end && silence_end <= activity.len() =>
      {
        let silence_mid = silence_start + (silence_end - silence_start) / 2;
        let split = mid
          .saturating_add(vad.frame_to_sample(silence_mid))
          .min(end);
        if split > start { split } else { end }
      }
      _ => end,
    }
  }
}
