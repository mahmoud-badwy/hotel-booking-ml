
---

## Task A - Regression (ADR): variable roles

Prediction point: **a new booking has just been created**; only booking-form information may be used.

### Role of every H2 variable in the regression task

| Variable | Role in Task A | Reason |
|---|---|---|
| `ADR` | **Target** | Average Daily Rate |
| `IsCanceled` | Excluded | Outcome, unknown at booking time |
| `LeadTime` | Feature (log1p) | Known at booking; strong price signal |
| `ArrivalDateYear` | Input only (used to compute weekday) | Price trend 2015-2017; trees cannot extrapolate. Model feature only with `include_year` (ablation) |
| `ArrivalDateMonth` | Feature (categorical) | Seasonality |
| `ArrivalDateWeekNumber` | Excluded | Redundant with month and day |
| `ArrivalDateDayOfMonth` | Feature | Calendar information |
| `StaysInWeekendNights` | Feature | Known at booking |
| `StaysInWeekNights` | Feature | Known at booking |
| `Adults` | Feature | Known at booking |
| `Children` | Feature | Known at booking (4 missing values, median-imputed) |
| `Babies` | Feature | Known at booking |
| `Meal` | Feature (categorical) | Part of the booked package |
| `Country` | Feature (categorical, rare values grouped) | Known at booking; 166 values |
| `MarketSegment` | Feature (categorical) | Strong price signal |
| `DistributionChannel` | Feature (categorical) | Known at booking |
| `IsRepeatedGuest` | Feature | Known at booking |
| `PreviousCancellations` | Feature (log1p) | Customer history, known at booking |
| `PreviousBookingsNotCanceled` | Feature (log1p) | Customer history, known at booking |
| `ReservedRoomType` | Feature (categorical) | The room the customer chose |
| `AssignedRoomType` | **Excluded (leakage)** | Assigned at check-in, not known at booking |
| `BookingChanges` | **Excluded (leakage)** | Accumulates until check-in or cancellation |
| `DepositType` | Feature (categorical) | Known at booking |
| `Agent` | Feature (categorical ID, rare values grouped) + `has_agent` | `"NULL"` means no agent |
| `Company` | Only `has_company` flag | 95.3% `"NULL"`; the ID itself is not used |
| `DaysInWaitingList` | Excluded by default (ablation `include_waiting_list`) | Known only after confirmation |
| `CustomerType` | Feature (categorical) | Known at booking |
| `RequiredCarParkingSpaces` | **Excluded (leakage)** | Stay-time record |
| `TotalOfSpecialRequests` | Excluded by default (ablation `include_special_requests`) | May be filled after the booking |
| `ReservationStatus` | **Excluded (leakage)** | Final outcome of the booking |
| `ReservationStatusDate` | **Excluded (leakage)** | Date of the final status; equals arrival + nights for check-outs |

### Engineered features (row-wise, no fitting)

| Feature | Definition |
|---|---|
| `total_nights` | `StaysInWeekendNights + StaysInWeekNights` |
| `total_guests` | `Adults + Children + Babies` |
| `has_children` | 1 if `Children + Babies > 0` |
| `has_agent` | 1 if `Agent` is not missing |
| `has_company` | 1 if `Company` is not missing |
| `is_domestic` | 1 if `Country == "PRT"` |
| `arrival_weekday` | Weekday name of the arrival date (built from year, month, day) |

### Data quality issues handled in the regression pipeline

| Issue | Handling |
|---|---|
| Text columns padded with spaces (`"BB       "`) | Stripped in the loader |
| `Agent` / `Company` store missing values as the string `"NULL"` | Converted to NaN; categories become `"Unknown"`; `has_agent` / `has_company` flags |
| 25,902 exact duplicate rows (79,330 -> 53,428 unique rows) | Dropped when `data.drop_duplicates: true` (team decision pending confirmation) |
| `ADR <= 0` (mostly complimentary stays) | Rows dropped for regression (847 in the dev set) |
| One extreme `ADR` of 5,400 | Rows with `ADR > 1000` dropped (1 in the dev set) |
| Right-skewed numeric columns | `log1p` on `LeadTime`, `total_nights`, previous-booking counts |
