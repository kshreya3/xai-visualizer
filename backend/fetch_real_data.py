"""One-off script: fetch the real UCI Statlog German Credit dataset and
write it to data/german_credit.csv in the schema data.py expects.
Run once, then delete cache/bundle.pkl and restart the app to retrain on it.
"""
import os
import urllib.request

import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

CHECKING_STATUS = {"A11": "<0", "A12": "0<=X<200", "A13": ">=200", "A14": "no_checking"}
CREDIT_HISTORY = {
    "A30": "no_credits", "A31": "all_paid", "A32": "existing_paid",
    "A33": "delayed_previously", "A34": "critical_other_existing",
}
PURPOSE = {
    "A40": "new_car", "A41": "used_car", "A42": "furniture_equipment",
    "A43": "radio_tv", "A44": "domestic_appliance", "A45": "repairs",
    "A46": "education", "A47": "vacation", "A48": "retraining",
    "A49": "business", "A410": "other",
}
SAVINGS_STATUS = {"A61": "<100", "A62": "100<=X<500", "A63": "500<=X<1000", "A64": ">=1000", "A65": "no_savings"}
EMPLOYMENT = {"A71": "unemployed", "A72": "<1", "A73": "1<=X<4", "A74": "4<=X<7", "A75": ">=7"}
PERSONAL_STATUS = {
    "A91": "male_div_sep", "A92": "female_div_dep_mar",
    "A93": "male_single", "A94": "male_married_widowed", "A95": "female_single",
}
OTHER_PARTIES = {"A101": "none", "A102": "co_applicant", "A103": "guarantor"}
PROPERTY_MAGNITUDE = {"A121": "real_estate", "A122": "life_insurance", "A123": "car", "A124": "no_property"}
OTHER_PAYMENT_PLANS = {"A141": "bank", "A142": "stores", "A143": "none"}
HOUSING = {"A151": "rent", "A152": "own", "A153": "for_free"}
JOB = {
    "A171": "unemployed_nonres", "A172": "unskilled",
    "A173": "skilled", "A174": "high_qualif_self_emp_mgmt",
}
OWN_TELEPHONE = {"A191": "none", "A192": "yes"}
FOREIGN_WORKER = {"A201": "yes", "A202": "no"}

COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status", "other_parties",
    "residence_since", "property_magnitude", "age", "other_payment_plans", "housing",
    "existing_credits", "job", "num_dependents", "own_telephone", "foreign_worker", "class",
]

MAPS = {
    "checking_status": CHECKING_STATUS, "credit_history": CREDIT_HISTORY, "purpose": PURPOSE,
    "savings_status": SAVINGS_STATUS, "employment": EMPLOYMENT, "personal_status": PERSONAL_STATUS,
    "other_parties": OTHER_PARTIES, "property_magnitude": PROPERTY_MAGNITUDE,
    "other_payment_plans": OTHER_PAYMENT_PLANS, "housing": HOUSING, "job": JOB,
    "own_telephone": OWN_TELEPHONE, "foreign_worker": FOREIGN_WORKER,
}

NUMERIC = ["duration_months", "credit_amount", "installment_rate", "residence_since", "age", "existing_credits", "num_dependents"]


def main():
    raw = urllib.request.urlopen(URL, timeout=15).read().decode("utf-8")
    rows = [line.split() for line in raw.strip().splitlines()]
    df = pd.DataFrame(rows, columns=COLUMNS)

    for col, mapping in MAPS.items():
        df[col] = df[col].map(mapping)
        assert df[col].isna().sum() == 0, f"unmapped code in {col}"

    for col in NUMERIC:
        df[col] = df[col].astype(int)

    df["risk"] = df["class"].map({"1": "good", "2": "bad"})
    assert df["risk"].isna().sum() == 0
    df = df.drop(columns=["class"])

    out_path = "data/german_credit.csv"
    os.makedirs("data", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"wrote {len(df)} rows to {out_path}")
    print(df["risk"].value_counts())


if __name__ == "__main__":
    main()
