// Applicant profile card: all 20 attributes of the selected instance in
// readable form. Value wording follows the UCI Statlog (German Credit)
// attribute documentation; amounts are in Deutsche Marks (DM).
const ProfileLabels = {
  checking_status: {
    label: "Checking account",
    values: {
      "<0": "< 0 DM (overdrawn)",
      "0<=X<200": "0 to < 200 DM",
      ">=200": "≥ 200 DM (or salary paid in for ≥ 1 year)",
      no_checking: "No checking account",
    },
  },
  duration_months: { label: "Loan duration", fmt: (v) => `${Math.round(v)} months` },
  credit_history: {
    label: "Credit history",
    values: {
      no_credits: "No credits taken / all credits paid back duly",
      all_paid: "All credits at this bank paid back duly",
      existing_paid: "Existing credits paid back duly so far",
      delayed_previously: "Delays in paying off in the past",
      critical_other_existing: "Critical account / other credits elsewhere",
    },
  },
  purpose: {
    label: "Loan purpose",
    values: {
      new_car: "New car", used_car: "Used car", furniture_equipment: "Furniture / equipment",
      radio_tv: "Radio / television", domestic_appliance: "Domestic appliance", repairs: "Repairs",
      education: "Education", retraining: "Retraining", business: "Business", other: "Other",
    },
  },
  credit_amount: { label: "Credit amount", fmt: (v) => `${Math.round(v).toLocaleString("en-US")} DM` },
  savings_status: {
    label: "Savings",
    values: {
      "<100": "< 100 DM",
      "100<=X<500": "100 to < 500 DM",
      "500<=X<1000": "500 to < 1,000 DM",
      ">=1000": "≥ 1,000 DM",
      no_savings: "Unknown / no savings account",
    },
  },
  employment: {
    label: "Employed since",
    values: {
      unemployed: "Unemployed", "<1": "< 1 year", "1<=X<4": "1 to < 4 years",
      "4<=X<7": "4 to < 7 years", ">=7": "≥ 7 years",
    },
  },
  installment_rate: { label: "Installment rate", fmt: (v) => `${Math.round(v)} (% of disposable income, scale 1 to 4)` },
  personal_status: {
    label: "Personal status and sex",
    values: {
      male_div_sep: "Male, divorced / separated",
      female_div_dep_mar: "Female, divorced / separated / married",
      male_single: "Male, single",
      male_married_widowed: "Male, married / widowed",
      female_single: "Female, single",
    },
  },
  other_parties: {
    label: "Other debtors / guarantors",
    values: { none: "None", co_applicant: "Co-applicant", guarantor: "Guarantor" },
  },
  residence_since: { label: "Present residence since", fmt: (v) => `${Math.round(v)} (scale 1 to 4)` },
  property_magnitude: {
    label: "Property",
    values: {
      real_estate: "Real estate",
      life_insurance: "Building society savings / life insurance",
      car: "Car or other",
      no_property: "Unknown / no property",
    },
  },
  age: { label: "Age", fmt: (v) => `${Math.round(v)} years` },
  other_payment_plans: {
    label: "Other installment plans",
    values: { bank: "Bank", stores: "Stores", none: "None" },
  },
  housing: { label: "Housing", values: { rent: "Rent", own: "Own", for_free: "For free" } },
  existing_credits: { label: "Existing credits at this bank", fmt: (v) => `${Math.round(v)}` },
  job: {
    label: "Job",
    values: {
      unemployed_nonres: "Unemployed / unskilled, non-resident",
      unskilled: "Unskilled, resident",
      skilled: "Skilled employee / official",
      high_qualif_self_emp_mgmt: "Management / self-employed / highly qualified",
    },
  },
  num_dependents: { label: "People liable to provide maintenance for", fmt: (v) => `${Math.round(v)}` },
  own_telephone: { label: "Telephone", values: { none: "None", yes: "Yes, registered in own name" } },
  foreign_worker: { label: "Foreign worker", values: { yes: "Yes", no: "No" } },
};

// display order: the attributes a loan officer reads first, then the rest
const PROFILE_ORDER = [
  "checking_status", "savings_status", "credit_history", "credit_amount", "duration_months",
  "purpose", "installment_rate", "employment", "age", "personal_status", "job", "housing",
  "property_magnitude", "other_parties", "other_payment_plans", "existing_credits",
  "residence_since", "num_dependents", "own_telephone", "foreign_worker",
];

const ProfileCard = {
  formatValue(feat, v) {
    const spec = ProfileLabels[feat];
    if (!spec) return String(v);
    if (spec.fmt) return spec.fmt(v);
    return (spec.values && spec.values[v]) || String(v);
  },

  async render(container, instanceId, summary) {
    const el = d3.select(container);
    el.html(`<div class="profile-loading">Loading applicant #${instanceId}...</div>`);
    const row = await Api.instance(instanceId);
    const head = summary
      ? `<div class="profile-head">Applicant #${instanceId}
           <span>actual: <b class="pred-${summary.actual}">${summary.actual}</b></span>
           <span>model predicted: <b class="pred-${summary.predicted}">${summary.predicted}</b></span></div>`
      : `<div class="profile-head">Applicant #${instanceId}</div>`;
    const rows = PROFILE_ORDER.filter((f) => f in row).map((f) =>
      `<tr><th>${ProfileLabels[f] ? ProfileLabels[f].label : f}</th><td>${this.formatValue(f, row[f])}</td></tr>`
    ).join("");
    el.html(`${head}<table class="profile-table">${rows}</table>
      <div class="profile-note">Risk label from the German Credit dataset (good / bad credit risk). Amounts in Deutsche Marks (DM).</div>`);
  },
};
