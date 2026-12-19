# Independent classification leakage review

Historical leakage review. Current P1 decisions are in [feature_audit.csv](../outputs/classification/rework/feature_audit.csv) and [classification_report_section.md](classification_report_section.md).

Reviewed 2026-12-12. Read the complete 13-page specification; page 13 contains only its running title. This review concerns classification. It does not certify teammates' regression or clustering.

## Source and prediction point

The [original dataset article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/), Data section and Methods/Table 1, describes change-log values relative to the day before arrival, where available. It defines LeadTime as arrival minus PMS entry date and repeated-guest status through a profile created before the booking. It identifies ADR as transaction-derived and deposit status as payment-derived. Its caution after Table 7 covers later attribute changes and nationality information. These facts support caution, not a complete timestamp guarantee.

The PDF section 8 (pages 5-6) asks for eventual IsCanceled prediction and permits a justified lifecycle prediction point. It does not require restriction to bookings surviving until the day before arrival. The candidate's statement that late restriction is necessary is too strong. A broad creation-time model can instead use far fewer inputs. The agreed correction uses reconstructed booking entry year/month/day-of-week and IsRepeatedGuest for every deduplicated H2 booking, including same-day and zero-party snapshot records. At inference, the operator supplies the actual booking entry date and repeated-guest flag.

Reconstruction uses arrival date minus LeadTime. This is a direct algebraic consequence of the published definition. Its row-level consistency cannot be independently checked without the original entry timestamp or PMS change logs. The documentation must state that assumption. This approach removes reliance on mutable party, room, price, payment and request snapshots. It is intentionally weak: useful prospective performance is not promised. Grouping CV by reconstructed entry date keeps each day's entries together; it does not identify customers or prove group-booking independence. Randomized date-group CV is retrospective, not a chronological forecasting evaluation.

## Every source feature

The following decisions apply to the corrected general model. All field names preserve the supplied H2 labels. The three derived calendar features are additional engineered columns; source fields are not renamed.

| Original source field | Corrected decision | Review reason |
|---|---|---|
| IsCanceled | Target only | Never an input. Includes source-coded no-shows. |
| LeadTime | Date reconstruction only | Recover entry date; do not use mutable interval directly. |
| ArrivalDateYear | Date reconstruction only | Recover entry date; current arrival plan excluded. |
| ArrivalDateMonth | Date reconstruction only | Recover entry date; current arrival plan excluded. |
| ArrivalDateWeekNumber | Excluded | Redundant current arrival plan. |
| ArrivalDateDayOfMonth | Date reconstruction only | Recover entry date; current arrival plan excluded. |
| StaysInWeekendNights | Excluded | Mutable plan snapshot. |
| StaysInWeekNights | Excluded | Mutable plan snapshot. |
| Adults | Excluded | Mutable party snapshot; no population filtering. |
| Children | Excluded | Mutable party snapshot; no population filtering. |
| Babies | Excluded | Mutable party snapshot; no population filtering. |
| Meal | Excluded | Mutable plan snapshot. |
| Country | Excluded | Initial availability uncertain. |
| MarketSegment | Excluded | Initial assignment not established. |
| DistributionChannel | Excluded | Creation-time value not recoverable. |
| IsRepeatedGuest | Included | Pre-existing customer-profile indicator. |
| PreviousCancellations | Excluded | Historical outcome observation times unavailable. |
| PreviousBookingsNotCanceled | Excluded | Historical outcome observation times unavailable. |
| ReservedRoomType | Excluded | Reserved plan can change. |
| AssignedRoomType | Excluded | Later allocation. |
| BookingChanges | Excluded | Lifecycle event count. |
| DepositType | Excluded | Payment timing uncertain. |
| Agent | Excluded | Creation-time identity not recoverable. |
| Company | Excluded | Creation-time payer association uncertain. |
| DaysInWaitingList | Excluded | Confirmation may follow creation. |
| CustomerType | Excluded | Creation-time association uncertain. |
| ADR | Excluded | Future transactions; also excluded from filtering. |
| RequiredCarParkingSpaces | Excluded | Request snapshot can change. |
| TotalOfSpecialRequests | Excluded | Request snapshot can change. |
| ReservationStatus | Excluded | Direct final-outcome information. |
| ReservationStatusDate | Excluded | Future final-event timing. |

Calendar inputs reflect information available on the booking's entry day. Calendar patterns can capture historical selection, seasonality and distribution changes; they do not establish a causal effect. Future calendar periods may differ. Exact entries/guest identities are absent, so no procedure can prove customer-level separation from these files.

## Independent historical reconstruction

I read the candidate data/cohort functions, shared loader/split, original classification feature/cleaning code and version 02 experiment code. I reproduced these counts from the uploaded H2 with bundled pandas, not from historical result CSVs:

| Check | Independently observed |
|---|---:|
| Raw H2 records | 79,330 |
| Raw source fields | 31 |
| Exact duplicates after whitespace normalization | 25,902 |
| Deduplicated rows | 53,428 |
| Deduplicated noncanceled/canceled labels | 37,379 / 16,049 |
| Saved shared development/holdout sizes | 42,742 / 10,686 |
| Old ADR outside [0,1000], development/holdout | 1 / 0 |
| Old zero-party snapshot exclusions, development/holdout | 122 / 32 |
| Late eligible development/holdout before purge | 28,495 / 7,121 |
| Late positive development/holdout before purge | 804 / 192 |
| Candidate development purge based on heldout feature equality | 1,863 |
| Late development after purge | 26,632 |
| Late development positives after purge | 743 |
| Eligible late rows in both partitions before purge | 35,616 |
| Eligible late positives in both partitions | 996 |

All deduplicated canceled status dates are on or before arrival. Therefore the candidate late task is specifically arrival-day cancellation/no-show prediction, not a broad future-cancellation task. No noncanceled status date predates arrival. The candidate's calendar boundary excludes cancellations on or before the preceding day; date-only data cannot resolve intraday ordering. LeadTime>=1 excludes arrival-day bookings. The active-booking inference guard only checks positive lead time and party size; it does not establish that a booking is still active or that inference occurs at the stated cutoff.

These checks establish what the candidate does. They do not establish that its narrowed population meets the team's intended scope. The corrected broad model avoids needing retrospective outcome-based eligibility or a still-active-booking claim.

## Split and test integrity

The candidate purges development rows by equality with heldout selected feature vectors. Even without heldout labels, this makes training membership depend on heldout inputs. It reduces exact-vector overlap but is not a pristine separation protocol. The corrected approach retains the shared saved partition, fixes feature/protocol decisions before evaluation and reports heldout overlap as a diagnostic without removing records. Related observations can still cross that historical partition.

Exact duplicate removal is an explicit team policy, not proof that the anonymized rows are accidental duplicate bookings. Different real bookings may have identical released attributes. The analysis reports its deduplicated-population scope. Grouping keeps exact entry dates together. Different dates can map to identical year/month/weekday and repeat features across folds.

Earlier archived results already inspect this holdout, and its labels are present in the handover. The candidate also reports its scores. Changing features, reshuffling, regenerating artifacts or independently recomputing metrics does not make the data fresh. A new run can verify arithmetic, saved-model behavior, code/results consistency and protocol compliance from the freeze onward. It cannot independently verify prospective generalization. Fresh untouched observations, ideally with original entry timestamps and customer/group identifiers, are required to resolve that blocker. Do not mark a final independent-test requirement PASS on the strength of the reused holdout.


## Checks on the reviewed model

The 53,428 rows have 15,301 canceled statuses, 748 no-shows and 37,379 check-outs. Entry dates span 2014-10-17 to 2017-08-30. Zero final statuses precede reconstructed entry. For 2,400 rows the dates are equal and order within the day is unknown. Assume prediction upon entry before any outcome. The repeat flag also assumes the preexisting profile is already linked. Validate both assumptions with the PMS before live use. Sampling by arrival window truncates possible lead times near the boundaries. Calendar effects may reflect this sampling.

The input contains only the date and flag. Deterministic extraction runs per row. Each fold learns scaling, category levels, PCA or supervised LDA and model weights on training rows. All grids use the same five validation partitions. The selected artifact and its settings are written before historical scoring. No historical row is used for fitting. Decisions for this run were fixed in protocol.json before scoring. This cannot audit every earlier decision.

The original shared random split is reproducible. Of 10,686 historical rows, 10,678 share the four coarse model features with development. This is expected for low-cardinality inputs. Another check finds 103 rows matching an entire development snapshot after removing IsCanceled, ReservationStatus and ReservationStatusDate. These are potential related records. Neither comparison controls training membership. The absence of a guest ID blocks verification of independent guests. For prospective testing reserve later, newly collected bookings before development, freeze settings and score once after outcomes mature.
