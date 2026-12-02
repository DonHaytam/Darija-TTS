# Split Strategy

- Strategy: speaker-disjoint for DODa (7 speakers), utterance-level for dvoice (no speaker IDs).
- Fixed seed not needed (splits inherited from metadata split assignment).
- Counts: train 2467 / validation 1440 / test 838 (total 4745).
- No sample overlap across splits (verified by sample_id).
- No speaker overlap for DODa (doda_f3/f4/m1 train; doda_m2/m3 val; doda_f1/f2 test).
- dvoice (148) has no speaker ID → not speaker-disjoint; documented as unknown-speaker subset.
- No audio duplicate across splits (verified by file hash).