import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.loader import load_raw, load_clean_data
from src.data.split import get_splits
from src.classification.train import output_folder
from src.features.classification_features import P1, POLICIES, EXCLUDED
from src.utils.config import load_config

def run():
    config = load_config()
    raw = load_raw(config)
    clean = load_clean_data(config)
    dev_index, test_index = get_splits(config, clean)
    dev, test = clean.iloc[dev_index], clean.iloc[test_index]
    folder = output_folder()
    overlap = pd.merge(test, dev.drop_duplicates(), how="inner", on=list(clean.columns))
    report = [
        f"Raw shape: {raw.shape}",
        f"Clean shape: {clean.shape}",
        f"Full exact duplicates: {raw.duplicated().sum()}",
        f"Development exact duplicates: {dev.duplicated().sum()}",
        f"Test rows exactly matching development: {len(overlap)}",
        f"Raw cancellation rate: {raw.IsCanceled.mean():.6f}",
        f"Clean cancellation rate: {clean.IsCanceled.mean():.6f}",
        f"Development rows: {len(dev)}; test rows: {len(test)}",
        f"Development cancellation rate: {dev.IsCanceled.mean():.6f}; test: {test.IsCanceled.mean():.6f}",
        f"Company NULL/not-applicable rate in raw H2: {raw.Company.astype(str).str.strip().eq('NULL').mean():.6f}",
        f"Company NULL/not-applicable rate after dedup: {clean.Company.isna().mean():.6f}",
        "Identical rows may represent genuine separate bookings; the team's shared deduplication and split are preserved.",
    ]
    report.append("All 31 source columns: dtype, missing or NULL, unique values, range")
    for name in raw.columns:
        values = clean[name]
        missing = int(values.isna().sum())
        low = values.min() if pd.api.types.is_numeric_dtype(values) else ""
        high = values.max() if pd.api.types.is_numeric_dtype(values) else ""
        report.append(f"{name}: dtype={values.dtype}, missing_or_NULL={missing}, unique={values.nunique(dropna=True)}, min={low}, max={high}")
    for name in P1 + ["DepositType", "Country", "Company"]:
        values = dev[name]
        report.append(f"{name}: missing={values.isna().sum()}, categories={values.nunique(dropna=True) if values.dtype == object else 'numeric'}, min={values.min() if pd.api.types.is_numeric_dtype(values) else ''}, max={values.max() if pd.api.types.is_numeric_dtype(values) else ''}")
    for name in ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled"]:
        values = pd.to_numeric(dev[name], errors="coerce")
        report.append(f"{name} skew={values.skew():.3f}, q1={values.quantile(.25):.2f}, q3={values.quantile(.75):.2f}, max={values.max()}, negative={(values < 0).sum()}")
    (folder / "classification_data_checks.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    decisions = []
    meanings = {
        "IsCanceled":"Final cancellation target","LeadTime":"Days from booking entry to arrival",
        "ArrivalDateYear":"Arrival year","ArrivalDateMonth":"Arrival month",
        "ArrivalDateWeekNumber":"Arrival week","ArrivalDateDayOfMonth":"Arrival day",
        "StaysInWeekendNights":"Weekend nights requested","StaysInWeekNights":"Weekday nights requested",
        "Adults":"Adult guests","Children":"Child guests","Babies":"Infant guests",
        "Meal":"Meal package","Country":"Country of origin","MarketSegment":"Market segment",
        "DistributionChannel":"Booking channel","IsRepeatedGuest":"Repeat guest flag",
        "PreviousCancellations":"Earlier canceled bookings","PreviousBookingsNotCanceled":"Earlier uncanceled bookings",
        "ReservedRoomType":"Room type requested","AssignedRoomType":"Room type ultimately assigned",
        "BookingChanges":"Later booking amendments","DepositType":"Deposit status derived from transactions",
        "Agent":"Travel agency ID","Company":"Company ID","DaysInWaitingList":"Time spent awaiting confirmation",
        "CustomerType":"Customer type","ADR":"Average daily rate","RequiredCarParkingSpaces":"Parking requests",
        "TotalOfSpecialRequests":"Special requests","ReservationStatus":"Final reservation state",
        "ReservationStatusDate":"Date final state set",
    }
    for name in raw.columns:
        if name in P1:
            decision, category, reason = "P1", "eligible at prediction point (under documented assumptions)", "Assumed initial request or known history; recorded value may have changed"
        elif name == "DepositType":
            decision, category, reason = "P2 only", "indirect leakage", "Paper derives deposit from transactions up to arrival/cancellation"
        elif name == "Country":
            decision, category, reason = "P3 only", "not available at prediction point", "Nationality may be corrected at check-in"
        elif name == "IsCanceled":
            decision, category, reason = "excluded", "target", "This is the answer"
        elif name in ("ReservationStatus", "ReservationStatusDate"):
            decision, category, reason = "excluded", "direct leakage", "Final outcome or its date"
        elif name in ("AssignedRoomType", "BookingChanges", "DaysInWaitingList", "ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"):
            decision, category, reason = "excluded", "indirect leakage", "Recorded value may include later booking activity"
        elif name == "Company":
            decision, category, reason = "excluded", "missingness", f"NULL/not applicable in {clean.Company.isna().mean():.1%} of deduplicated records"
        else:
            decision, category, reason = "excluded", "generalization concern", "Historical arrival year is unsuitable for future-year requests"
        decisions.append({"column":name,"meaning":meanings[name],"decision":decision,"reason":reason,"category":category})
    pd.DataFrame(decisions).to_csv(folder / "feature_audit.csv", index=False)
    evidence = []
    for name in ["BookingChanges", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "DepositType"]:
        for value, group in dev.groupby(name, dropna=False):
            evidence.append({"feature":name,"value":value,"count":len(group),"cancel_rate":group.IsCanceled.mean()})
    for name, values in [("DaysInWaitingList>0", dev.DaysInWaitingList > 0), ("AssignedRoomType==ReservedRoomType", dev.AssignedRoomType == dev.ReservedRoomType)]:
        for value in [False, True]:
            group = dev[values == value]
            evidence.append({"feature":name,"value":value,"count":len(group),"cancel_rate":group.IsCanceled.mean()})
    pd.DataFrame(evidence).to_csv(folder / "excluded_feature_evidence.csv", index=False)
    plots = [
        (dev.IsCanceled.value_counts().sort_index(), "target_balance.png", "Bookings"),
        (dev.LeadTime, "lead_time_histogram.png", "Lead time"),
    ]
    dev.IsCanceled.value_counts().sort_index().plot.bar(); plt.savefig(folder/"target_balance.png"); plt.close()
    dev.LeadTime.plot.hist(bins=40); plt.savefig(folder/"lead_time_histogram.png"); plt.close()
    for name in ["MarketSegment", "DistributionChannel", "CustomerType", "ArrivalDateMonth"]:
        dev.groupby(name).IsCanceled.mean().sort_values().plot.bar()
        plt.ylabel("Cancellation rate"); plt.tight_layout(); plt.savefig(folder / ("cancellation_by_" + name + ".png")); plt.close()
    return report
if __name__ == "__main__":
    print("\n".join(run()))


