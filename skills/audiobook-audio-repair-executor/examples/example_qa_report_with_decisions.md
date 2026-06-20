# Chapter 05 QA Report — with user decisions

This is an example of what the parser expects. The reviewer skill emits the
fields above the blank line in each issue block; the user (you) writes the
fields below `Decision:`.

## Issue ch05_missing_003

Type: missing text
Confidence: high
Expected text: "The road had not forgiven them. It had only waited."
Observed transcript: "...the kobold who wanted wings. By the time they reached..."
Approximate timestamp: 734.22
Original chunk ID: chapter_05_chunk_018
Original chunk file: audio/chunks/chapter_05/chapter_05.part-018.mp3

Decision: regenerate
Repair text: Use the missing text exactly as shown.
Patch strategy: insert
Notes: place before the line beginning "The road narrowed..."


## Issue ch05_truncated_004

Type: clipped_ending
Confidence: medium
Expected text: "and from somewhere beyond the ledger, she heard a horn."
Observed transcript: "and from somewhere beyond the ledger,"
Approximate timestamp: 1198.4

Decision: regenerate
Repair text: " she heard a horn."
Patch strategy: append
Notes: the very last second of audio was cut off mid-word


## Issue ch05_mispronunciation_007

Type: bad_pronunciation
Confidence: high
Expected text: "the village of Saerloon"
Observed transcript: "the village of Sayer-loon"
Range start: 412.18
Range end: 414.22

Decision: replace
Repair text: "the village of Saerloon"
Patch strategy: replace
Notes: pronunciation should be "Sair-LOON", not "SAYer-loon"


## Issue ch05_hallucinated_009

Type: hallucinated_wording
Confidence: medium
Expected text: "He heard her laugh, and that was enough."
Observed transcript: "He heard her laugh, and that was enough for him to carry."
Range start: 1502.0
Range end: 1505.3

Decision: ignore
Reason: acceptable paraphrase — the TTS added "for him to carry" which is
        consistent with the surrounding narrative voice. Not worth a repair.


## Issue ch05_silence_011

Type: silence_gap
Confidence: low
Approximate timestamp: 880.0
Notes from reviewer: ~4s of silence in the middle of a paragraph; could
                     either be a TTS pause artifact or missing text.

Decision: needs_review
Reason: can't tell from the transcript alone whether something is missing
        here; I'll listen to it before deciding.


## Issue ch05_chunk_023_corrupt

Type: corrupted_audio
Confidence: high
Original chunk ID: chapter_05_chunk_023
Original chunk file: audio/chunks/chapter_05/chapter_05.part-023.mp3

Decision: regenerate
Repair text: Use the expected text
Patch strategy: rebuild_from_chunks
Notes: chunk 023 is corrupted; regenerate just that chunk and reassemble


## Issue ch05_manual_repair_015

Type: missing_text
Confidence: high
Expected text: "Volo's voice cracked. 'I told you,' he said. 'I told all of you.'"
Approximate timestamp: 1822.5

Decision: manual
Repair audio: ch05_manual_repair_015.wav
Patch strategy: insert
Notes: I recorded this one myself because the TTS keeps mispronouncing Volo.
       File is in --manual-audio-dir.
