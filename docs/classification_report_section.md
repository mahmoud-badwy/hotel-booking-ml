# Classification report section: H2 IsCanceled

## Prediction point, data, and assumption

Prediction is made when a booking enters the PMS. P1 uses 18 booking-request and prior-history fields. We assume recorded mutable fields match their initial values. The source paper says many values were captured about one day before arrival; this CSV cannot prove entry-time values. A prospective PMS snapshot is needed.

H2 has 79,330 rows and 31 source columns. The team deduplicated 25,902 exact rows, then saved a stratified seed-42 split: 42,742 development and 10,686 historical holdout rows. There are no exact duplicates within development or crossing development to holdout. Identical rows may still represent genuine separate bookings. Cancellation rate changes from 41.73% to 30.04% after deduplication. The holdout was inspected in earlier work, so it is not an untouched independent test.

## All 31 source columns

| Column | Meaning | Decision | Reason | Category |
|---|---|---|---|---|
| IsCanceled | Final cancellation target | excluded | This is the answer | target |
| LeadTime | Days from booking entry to arrival | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateYear | Arrival year | excluded | Historical arrival year is unsuitable for future-year requests | generalization concern |
| ArrivalDateMonth | Arrival month | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateWeekNumber | Arrival week | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ArrivalDateDayOfMonth | Arrival day | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| StaysInWeekendNights | Weekend nights requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| StaysInWeekNights | Weekday nights requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Adults | Adult guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Children | Child guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Babies | Infant guests | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Meal | Meal package | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Country | Country of origin | P3 only | Nationality may be corrected at check-in | not available at prediction point |
| MarketSegment | Market segment | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| DistributionChannel | Booking channel | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| IsRepeatedGuest | Repeat guest flag | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| PreviousCancellations | Earlier canceled bookings | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| PreviousBookingsNotCanceled | Earlier uncanceled bookings | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ReservedRoomType | Room type requested | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| AssignedRoomType | Room type ultimately assigned | excluded | Recorded value may include later booking activity | indirect leakage |
| BookingChanges | Later booking amendments | excluded | Recorded value may include later booking activity | indirect leakage |
| DepositType | Deposit status derived from transactions | P2 only | Paper derives deposit from transactions up to arrival/cancellation | indirect leakage |
| Agent | Travel agency ID | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| Company | Company ID | excluded | NULL/not applicable in 94.8% of deduplicated records | missingness |
| DaysInWaitingList | Time spent awaiting confirmation | excluded | Recorded value may include later booking activity | indirect leakage |
| CustomerType | Customer type | P1 | Assumed initial request or known history; recorded value may have changed | eligible at prediction point (under documented assumptions) |
| ADR | Average daily rate | excluded | Recorded value may include later booking activity | indirect leakage |
| RequiredCarParkingSpaces | Parking requests | excluded | Recorded value may include later booking activity | indirect leakage |
| TotalOfSpecialRequests | Special requests | excluded | Recorded value may include later booking activity | indirect leakage |
| ReservationStatus | Final reservation state | excluded | Final outcome or its date | direct leakage |
| ReservationStatusDate | Date final state set | excluded | Final outcome or its date | direct leakage |

P2 adds DepositType only for sensitivity. The paper calculates it from payments up to arrival or cancellation. P3 adds Country only for sensitivity. The paper says nationality may be corrected at check-in. Neither is deployed. Company is NULL/not applicable in 95.35% of raw H2 and 94.79% after deduplication. The paper says NULL can mean not applicable.

Original data paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/ . PDF Sections 4, 6, 8 and 16 define the task and leakage review.

## Preprocessing and methods

The stateless cleaner strips text, formats Agent IDs, and selects the policy columns. A pipeline learns numeric medians and StandardScaler values and categorical Unknown imputation and one-hot categories inside each training fold. Median handles missing numbers. Scaling helps LR, PCA and LDA. One-hot avoids a false order between categories. Unknown categories are ignored at prediction. No feature is engineered.

The user owns Decision Tree (DT), Random Forest (RF), DT PCA and the shared workflow. The teammate owns Logistic Regression (LR). The LR rows here are same-protocol reference measurements, not the teammate's saved numbers or the user's model contribution. See outputs/classification/lr_protocol_note.md. Each family has an untuned baseline and a tuned setting. F1 balances missed cancellations and false alarms better than accuracy alone. Five shuffled stratified folds with seed 42 are shared by every configuration. Search uses F1. LR and reduced configurations use GridSearchCV; DT and RF use RandomizedSearchCV with 30 and 15 trials. Searches refit on the full development data. CV on the chosen settings is optimistic because the same folds selected them.

## Search spaces and best settings

{
  "LR_tuned": {
    "method": "grid",
    "space": {
      "model__C": [
        0.01,
        0.1,
        1,
        10,
        100
      ],
      "model__class_weight": [
        null,
        "balanced"
      ]
    },
    "candidates": 10,
    "scoring": "f1"
  },
  "DT_tuned": {
    "method": "random",
    "space": {
      "model__max_depth": [
        3,
        5,
        8,
        12,
        16,
        20,
        null
      ],
      "model__min_samples_leaf": [
        1,
        5,
        10,
        20,
        50
      ],
      "model__min_samples_split": [
        2,
        10,
        20
      ],
      "model__criterion": [
        "gini",
        "entropy"
      ],
      "model__class_weight": [
        null,
        "balanced"
      ]
    },
    "candidates": 30,
    "scoring": "f1"
  },
  "RF_tuned": {
    "method": "random",
    "space": {
      "model__n_estimators": [
        100,
        200
      ],
      "model__max_depth": [
        10,
        20,
        30,
        null
      ],
      "model__min_samples_leaf": [
        1,
        2,
        5,
        10
      ],
      "model__max_features": [
        "sqrt",
        0.3
      ],
      "model__class_weight": [
        null,
        "balanced"
      ]
    },
    "candidates": 15,
    "scoring": "f1"
  },
  "LR_PCA": {
    "method": "grid",
    "space": {
      "model__C": [
        0.1,
        1,
        10
      ],
      "reduction__n_components": [
        0.9,
        0.95,
        0.99
      ]
    },
    "candidates": 9,
    "scoring": "f1"
  },
  "DT_PCA": {
    "method": "grid",
    "space": {
      "model__max_depth": [
        8,
        5,
        10
      ],
      "model__min_samples_leaf": [
        1,
        20
      ],
      "reduction__n_components": [
        0.95,
        0.99
      ]
    },
    "candidates": 12,
    "scoring": "f1"
  },
  "LR_LDA": {
    "method": "grid",
    "space": {
      "model__C": [
        0.1,
        0.01,
        1,
        10,
        100
      ]
    },
    "candidates": 5,
    "scoring": "f1"
  }
}

{
  "LR_tuned": {
    "model__C": 0.1,
    "model__class_weight": "balanced"
  },
  "DT_tuned": {
    "model__min_samples_split": 20,
    "model__min_samples_leaf": 1,
    "model__max_depth": 8,
    "model__criterion": "entropy",
    "model__class_weight": "balanced"
  },
  "RF_tuned": {
    "model__n_estimators": 200,
    "model__min_samples_leaf": 1,
    "model__max_features": "sqrt",
    "model__max_depth": 20,
    "model__class_weight": "balanced"
  },
  "LR_PCA": {
    "model__C": 10,
    "reduction__n_components": 0.99
  },
  "DT_PCA": {
    "model__max_depth": 8,
    "model__min_samples_leaf": 20,
    "reduction__n_components": 0.99
  },
  "LR_LDA": {
    "model__C": 0.1
  }
}

## Nine measured configurations

| Configuration | Ownership | CV F1 | CV std | Historical F1 | Precision | Recall | ROC-AUC | PR-AUC | Components |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR_baseline | LR reference run - teammate owns LR | 0.3655 | 0.0072 | 0.3610 | 0.6377 | 0.2517 | 0.7395 | 0.5507 | 260 |
| DT_baseline | user owns DT/RF | 0.4932 | 0.0048 | 0.4976 | 0.4989 | 0.4963 | 0.6428 | 0.4042 | 260 |
| RF_baseline | user owns DT/RF | 0.5040 | 0.0038 | 0.4981 | 0.5807 | 0.4361 | 0.7617 | 0.5757 | 260 |
| LR_tuned | LR reference run - teammate owns LR | 0.5745 | 0.0012 | 0.5675 | 0.4533 | 0.7586 | 0.7377 | 0.5450 | 260 |
| DT_tuned | user owns DT/RF | 0.5846 | 0.0026 | 0.5804 | 0.4821 | 0.7290 | 0.7477 | 0.5309 | 260 |
| RF_tuned | user owns DT/RF | 0.5992 | 0.0020 | 0.5950 | 0.4972 | 0.7408 | 0.7755 | 0.6002 | 260 |
| LR_PCA | LR reference run - teammate owns LR | 0.5678 | 0.0019 | 0.5624 | 0.4491 | 0.7520 | 0.7310 | 0.5381 | 45 |
| DT_PCA | user owns DT/RF | 0.5625 | 0.0028 | 0.5537 | 0.4626 | 0.6894 | 0.7217 | 0.5271 | 45 |
| LR_LDA | LR reference run - teammate owns LR | 0.5673 | 0.0031 | 0.5613 | 0.4545 | 0.7336 | 0.7312 | 0.5323 | 1 |

The full final_results.csv gives all six metrics, CV means and standard deviations, accuracy, confusion counts, settings, preprocessing, representation, tune time and fit time. Every classifier uses its default 0.5 threshold. The holdout did not select the features, settings, threshold or model.

## PCA and LDA

PCA acts on the imputed, scaled, one-hot matrix. PCA is refitted inside each CV fold. The full-development variance curve is descriptive. Binary LDA allows only classes minus one = one component. LR and DT are compared before and after PCA; LR is also compared with LDA.

| Variance target | Components |
|---:|---:|
| 90% | 18 |
| 95% | 26 |
| 99% | 45 |

The chosen reduction counts and variance are in final_results.csv. Lower reduced scores are retained.

## Feature-policy sensitivity on development only

| Policy | CV F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| P1 | 0.5992 | 0.5015 | 0.7441 | 0.7718 | 0.5992 |
| P2 | 0.6023 | 0.5030 | 0.7505 | 0.7771 | 0.6147 |
| P3 | 0.6404 | 0.5130 | 0.8523 | 0.8308 | 0.6712 |

RF settings found on P1 stay fixed for P2 and P3. The P1 result is reused. P2 and P3 are never evaluated on the holdout. P2 and P3 score higher in CV (0.6023 and 0.6404 versus 0.5992), but DepositType and Country timing is unverified. Higher F1 does not establish booking-entry availability.

## Selection and leakage audit

RF_tuned has the highest development CV mean F1 (0.5992). Exact ties use lower CV F1 standard deviation. Its saved full pipeline is loaded for inference, without retraining.

Direct leakage: IsCanceled, ReservationStatus and ReservationStatusDate reveal the final outcome. Indirect leakage: AssignedRoomType, BookingChanges, DaysInWaitingList, ADR, deposit payments, parking and request totals may contain later activity. Country may change at check-in. P1 stay, guest, meal, channel and room fields are assumed to reflect the initial request; this remains unproved. Previous booking counts concern earlier bookings. Agent identifies the booking agency. LeadTime and planned arrival date are known at entry. Imputation, scaling, one-hot, PCA/LDA and search are fit within development folds. The holdout is read only after model selection.

## Limits

The historical holdout was inspected before this work. Deduplication changes class balance. Mutable fields may have changed after creation. CV after search is optimistic. The dataset spans 2015-2017 and may not represent future bookings. Independent entry-time data would be needed to verify deployment performance.
