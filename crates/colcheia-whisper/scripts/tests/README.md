# Host tests for the measurement scripts

`coverage_vectors.json` holds three utterances, each with its transcript, a
decode of it and the figures the coverage rule gives for the pair. The tests
under this directory read it as input to the coverage rule.

The transcripts come from the LibriSpeech `test-clean` corpus
(openslr.org/12), licence CC BY 4.0; the recordings and texts underneath are
LibriVox's, in the public domain. The utterances are `1221-135767-0000`,
`4507-16021-0047` and `4077-13754-0012`. The `decoded` field is this engine's
own decode of the utterance, greedy with timestamps off; `expected` holds the
coverage rule's figures for the pair.

`baseline_ready_decode.json` and `baseline_ready_encoder.json` are the
baseline service's two ready records, captured by the CPU-only ready probe
(`scripts/ready_probe.py`) against the real library. They are labelled
CPU-captured: `cuda_available` reads false on the processor and true on the
device, and the runner reads neither it nor any device-dependent field — the
host tests feed them to the runner's contract checks as they are.

