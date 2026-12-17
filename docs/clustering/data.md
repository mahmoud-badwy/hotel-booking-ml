# `src/clustering/data.py`

`load_h2` reads the configured H2 file and verifies 79,330 rows and the original 31-column schema. It strips padded strings, converts literal `NULL` and blank strings to missing values, and retains exact duplicates because identical anonymized rows may be separate bookings. It does not use the supervised data loader or its split.

`make_features` enforces an explicit allowlist: lead time, weekday/weekend nights, adult/child/baby counts, meal, market segment, customer type and reserved room. It derives `TotalNights` and removes its two components from the model matrix to avoid double weighting. It checks numeric inputs for missing entire fields, nonfinite values, negatives and fractional counts. It combines `Meal=Undefined` with `SC`. It never accesses cancellation, reservation status or ADR.

`audit` reports source dtypes, missingness and cardinalities, plus duplicate and unusual-row counts. These are descriptive checks; no row is removed. The [original dataset article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) defines the source fields and describes the snapshot nature of the published data.
