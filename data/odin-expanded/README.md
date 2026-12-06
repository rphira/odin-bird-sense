# Expanded ODIN audio dataset

The expansion adds 34 Xeno-canto recordings from 34 recordists absent from the original corpus. It uses 25 sources for training and nine for validation, three per species in validation. The 476 WAVs include a clean excerpt, speech mixes, environmental mixes, combined mixes, combined mixes with the recorded tap, and an interference-only control per source. Original downloads and source licenses are listed in sources.json. Manifest entries store the parent, split, source offset, condition, levels, source identifiers and a checksum.

Clean excerpts are up to nine seconds, selected by RMS. Species labels come from the recording catalogs. Individual calls and incidental birds in controls have not been independently annotated. The expansion assigns different speech speakers and environmental recordings to its train and validation splits. The model comparison also reuses the original training dataset, which used some of those same interference stems. The recorded tap is shared throughout. Validation bird recordings and recordists are held out.

Rebuild using build_expanded_dataset.py. The expanded classifier experiment uses train_expanded_classifier.py. It compares original BirdNET, the previous linear classifier, a linear classifier trained on the expanded data, and a 256-by-64 hidden-layer neural classifier with frozen BirdNET embeddings.
