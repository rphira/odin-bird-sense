# ODIN bird audio dataset

This local development dataset contains 15 downloaded Xeno-canto recordings, five each of Great Tit, Eurasian Wren and Great Spotted Woodpecker. The 394 unique training and validation examples total about 41 minutes of audio, including repeated variants. Every example WAV is mono PCM16 at 48 kHz.

- `originals/` contains the unmodified downloads. `full-wav/` contains full-length WAV conversions. `originals.json` records sources, licenses, checksums and assigned splits.
- `audio/train/` and `audio/validation/` contain clean excerpts, interference-only controls and augmented excerpts. `manifest.json` provides file labels, checksums, splits and recipes.
- `stems/` contains the speech excerpts, field noise and recorded tap used to construct the augmentations. `recipes/` preserves the input manifests and tap provenance.

The train split contains 12 original bird recordings, four per species. The validation split contains three originals, one per species. Each source and its variants stay together. The same recordist stays in one split. The same speech, environment or tap stems can occur in both splits. The bird sources were used in previous ODIN benchmarks, so validation measures development performance on held-out bird sources within this corpus. Reserve fresh bird recordings, interference stems and C270 sessions for the final evaluation.

Target labels come from source recordings. Call boundaries in the excerpts have not been independently reviewed, and nominal bird-free controls have not been checked by ear for incidental birds. Review candidate examples before training. Check per-source license terms before redistribution. Several recordings use a noncommercial license. No model was trained as part of this dataset build.
