"""Interactive clinical input form for single-patient 30-day readmission scoring."""

from __future__ import annotations

from typing import Any

import streamlit as st

AGE_BINS = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]

DISCHARGE_OPTIONS: dict[str, int] = {
    "Home (Routine) [1]": 1,
    "Home with Home Health Service [6]": 6,
    "Skilled Nursing Facility (SNF) [3]": 3,
    "Rehabilitation Facility [22]": 22,
    "Short-Term Hospital Transfer [2]": 2,
    "Long-Term Care Hospital [23]": 23,
    "Left Against Medical Advice (AMA) [7]": 7,
    "ICF [4]": 4,
    "Other Inpatient Facility [5]": 5,
}

ADMISSION_OPTIONS: dict[str, int] = {
    "Emergency [1]": 1,
    "Urgent [2]": 2,
    "Elective [3]": 3,
    "Trauma Center [7]": 7,
    "Other / Not Mapped [5]": 5,
}

ICD9_PRESETS: dict[str, str] = {
    "Heart Failure / Circulatory (428)": "428",
    "Diabetes w/ Complications (250.8)": "250.8",
    "COPD / Respiratory (486)": "486",
    "Kidney / Genitourinary (584)": "584",
    "Hypertension (401)": "401",
    "Digestive (577)": "577",
    "Injury / Fracture (820)": "820",
    "Neoplasm (162)": "162",
    "Other (780)": "780",
}

PRESETS: dict[str, dict[str, Any]] = {
    "High-Risk Profile": {
        "age": "[70-80)",
        "gender": "Male",
        "race": "Caucasian",
        "admission_type_label": "Emergency [1]",
        "discharge_label": "Skilled Nursing Facility (SNF) [3]",
        "time_in_hospital": 8,
        "number_inpatient": 4,
        "number_emergency": 2,
        "number_outpatient": 1,
        "num_medications": 22,
        "num_lab_procedures": 68,
        "num_procedures": 2,
        "number_diagnoses": 9,
        "diag_1_label": "Heart Failure / Circulatory (428)",
        "diag_2_label": "Diabetes w/ Complications (250.8)",
        "diag_3_label": "Kidney / Genitourinary (584)",
        "A1Cresult": ">8",
        "max_glu_serum": ">300",
        "insulin": "Up",
        "metformin": "No",
        "change": "Ch",
        "diabetesMed": "Yes",
        "payer_code": "MC",
        "medical_specialty": "InternalMedicine",
    },
    "Moderate-Risk Profile": {
        "age": "[60-70)",
        "gender": "Female",
        "race": "AfricanAmerican",
        "admission_type_label": "Emergency [1]",
        "discharge_label": "Home with Home Health Service [6]",
        "time_in_hospital": 5,
        "number_inpatient": 1,
        "number_emergency": 1,
        "number_outpatient": 0,
        "num_medications": 15,
        "num_lab_procedures": 46,
        "num_procedures": 1,
        "number_diagnoses": 7,
        "diag_1_label": "COPD / Respiratory (486)",
        "diag_2_label": "Diabetes w/ Complications (250.8)",
        "diag_3_label": "Hypertension (401)",
        "A1Cresult": ">7",
        "max_glu_serum": "None",
        "insulin": "Steady",
        "metformin": "Steady",
        "change": "No",
        "diabetesMed": "Yes",
        "payer_code": "MC",
        "medical_specialty": "Unknown",
    },
    "Low-Risk Profile": {
        "age": "[40-50)",
        "gender": "Female",
        "race": "Caucasian",
        "admission_type_label": "Elective [3]",
        "discharge_label": "Home (Routine) [1]",
        "time_in_hospital": 2,
        "number_inpatient": 0,
        "number_emergency": 0,
        "number_outpatient": 0,
        "num_medications": 8,
        "num_lab_procedures": 25,
        "num_procedures": 1,
        "number_diagnoses": 4,
        "diag_1_label": "Digestive (577)",
        "diag_2_label": "Diabetes w/ Complications (250.8)",
        "diag_3_label": "Hypertension (401)",
        "A1Cresult": "Norm",
        "max_glu_serum": "None",
        "insulin": "No",
        "metformin": "Steady",
        "change": "No",
        "diabetesMed": "Yes",
        "payer_code": "BC",
        "medical_specialty": "Surgery-General",
    },
}


def render_patient_form(seed_encounter: dict[str, Any] | None = None, key_prefix: str = "whatif") -> dict[str, Any]:
    """Render structured clinical inputs with 1-click presets and optional patient seeding."""
    state_key = f"{key_prefix}_preset"
    if state_key not in st.session_state:
        st.session_state[state_key] = dict(PRESETS["Moderate-Risk Profile"])

    st.caption("Quick-load a profile, import the currently selected patient, or adjust fields below:")
    n_btns = 4 if seed_encounter is not None else 3
    bcols = st.columns(n_btns)
    for col, (label, values) in zip(bcols[:3], PRESETS.items()):
        if col.button(label, key=f"{key_prefix}_btn_{label}", width="stretch"):
            st.session_state[state_key] = dict(values)
    if seed_encounter is not None and bcols[3].button("Load Selected Patient", key=f"{key_prefix}_btn_seed", width="stretch"):
        disp_rev = {v: k for k, v in DISCHARGE_OPTIONS.items()}
        adm_rev = {v: k for k, v in ADMISSION_OPTIONS.items()}
        icd_rev = {v: k for k, v in ICD9_PRESETS.items()}
        seeded = dict(PRESETS["Moderate-Risk Profile"])
        for k in ("age", "gender", "race", "payer_code", "medical_specialty", "A1Cresult", "max_glu_serum", "insulin", "metformin", "change", "diabetesMed"):
            if k in seed_encounter and seed_encounter[k] is not None:
                val = str(seed_encounter[k])
                if k in ("A1Cresult", "max_glu_serum") and val == "Not measured":
                    val = "None"
                seeded[k] = val
        for k in ("time_in_hospital", "number_inpatient", "number_emergency", "number_outpatient", "num_medications", "num_lab_procedures", "num_procedures", "number_diagnoses"):
            if k in seed_encounter and seed_encounter[k] is not None:
                seeded[k] = int(seed_encounter[k])
        seeded["discharge_label"] = disp_rev.get(int(seed_encounter.get("discharge_disposition_id", 1)), "Home (Routine) [1]")
        seeded["admission_type_label"] = adm_rev.get(int(seed_encounter.get("admission_type_id", 1)), "Emergency [1]")
        for dk in ("diag_1", "diag_2", "diag_3"):
            seeded[f"{dk}_label"] = icd_rev.get(str(seed_encounter.get(dk, "428")), "Other (780)")
        st.session_state[state_key] = seeded

    p = st.session_state[state_key]

    def _safe_idx(options: list[str], value: Any, fallback: int = 0) -> int:
        return options.index(value) if value in options else fallback

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Demographics & Admission")
        age = st.selectbox("Age Bin", AGE_BINS, index=_safe_idx(AGE_BINS, p["age"]), key=f"{key_prefix}_age")
        gender = st.selectbox("Gender", ["Female", "Male"], index=0 if p["gender"] == "Female" else 1, key=f"{key_prefix}_gender")
        race_opts = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"]
        race = st.selectbox("Race", race_opts, index=_safe_idx(race_opts, p["race"]), key=f"{key_prefix}_race")
        adm_keys = list(ADMISSION_OPTIONS.keys())
        adm_label = st.selectbox("Admission Type", adm_keys, index=_safe_idx(adm_keys, p["admission_type_label"]), key=f"{key_prefix}_adm")
        disp_keys = list(DISCHARGE_OPTIONS.keys())
        disp_label = st.selectbox("Discharge Disposition", disp_keys, index=_safe_idx(disp_keys, p["discharge_label"]), key=f"{key_prefix}_disp")
        payer_opts = ["MC", "BC", "MD", "HM", "SP", "UN", "CP", "OG", "Unknown"]
        payer_code = st.selectbox("Payer Code", payer_opts, index=_safe_idx(payer_opts, p["payer_code"], len(payer_opts) - 1), key=f"{key_prefix}_payer")
        spec_opts = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General", "Nephrology", "Unknown"]
        medical_specialty = st.selectbox("Admitting Specialty", spec_opts, index=_safe_idx(spec_opts, p["medical_specialty"], len(spec_opts) - 1), key=f"{key_prefix}_spec")

    with c2:
        st.markdown("##### Prior Utilization & Stay Complexity")
        number_inpatient = st.slider("Prior Inpatient Visits (past 12 mo)", 0, 15, min(15, int(p["number_inpatient"])), key=f"{key_prefix}_inp")
        number_emergency = st.slider("Prior ED Visits (past 12 mo)", 0, 15, min(15, int(p["number_emergency"])), key=f"{key_prefix}_ed")
        number_outpatient = st.slider("Prior Outpatient Visits (past 12 mo)", 0, 15, min(15, int(p["number_outpatient"])), key=f"{key_prefix}_out")
        time_in_hospital = st.slider("Length of Stay (days)", 1, 14, max(1, min(14, int(p["time_in_hospital"]))), key=f"{key_prefix}_los")
        num_medications = st.slider("Number of Medications", 1, 50, max(1, min(50, int(p["num_medications"]))), key=f"{key_prefix}_nmed")
        num_lab_procedures = st.slider("Lab Procedures Count", 1, 120, max(1, min(120, int(p["num_lab_procedures"]))), key=f"{key_prefix}_nlab")
        num_procedures = st.slider("Non-Lab Procedures Count", 0, 6, max(0, min(6, int(p["num_procedures"]))), key=f"{key_prefix}_nproc")
        number_diagnoses = st.slider("Total Diagnoses Recorded", 1, 16, max(1, min(16, int(p["number_diagnoses"]))), key=f"{key_prefix}_ndx")

    st.markdown("##### Diagnoses, Labs & Diabetes Regimen")
    d1, d2, d3 = st.columns(3)
    d_keys = list(ICD9_PRESETS.keys())
    diag_1_label = d1.selectbox("Primary Diagnosis", d_keys, index=_safe_idx(d_keys, p["diag_1_label"]), key=f"{key_prefix}_d1")
    diag_2_label = d2.selectbox("Secondary Diagnosis", d_keys, index=_safe_idx(d_keys, p["diag_2_label"]), key=f"{key_prefix}_d2")
    diag_3_label = d3.selectbox("Tertiary Diagnosis", d_keys, index=_safe_idx(d_keys, p["diag_3_label"]), key=f"{key_prefix}_d3")

    l1, l2, l3, l4 = st.columns(4)
    a1c_opts = ["None", "Norm", ">7", ">8"]
    glu_opts = ["None", "Norm", ">200", ">300"]
    med_opts = ["No", "Steady", "Up", "Down"]
    a1c = l1.selectbox("HbA1c Result", a1c_opts, index=_safe_idx(a1c_opts, p["A1Cresult"]), key=f"{key_prefix}_a1c")
    glu = l2.selectbox("Max Glucose Serum", glu_opts, index=_safe_idx(glu_opts, p["max_glu_serum"]), key=f"{key_prefix}_glu")
    insulin = l3.selectbox("Insulin", med_opts, index=_safe_idx(med_opts, p["insulin"]), key=f"{key_prefix}_ins")
    metformin = l4.selectbox("Metformin", med_opts, index=_safe_idx(med_opts, p["metformin"]), key=f"{key_prefix}_met")

    change_flag = "Ch" if (insulin in ("Up", "Down") or metformin in ("Up", "Down") or p["change"] == "Ch") else "No"
    diab_med = "Yes" if (insulin != "No" or metformin != "No") else "No"

    return {
        "age": age,
        "gender": gender,
        "race": race,
        "admission_type_id": ADMISSION_OPTIONS[adm_label],
        "discharge_disposition_id": DISCHARGE_OPTIONS[disp_label],
        "admission_source_id": 7 if ADMISSION_OPTIONS[adm_label] == 1 else 1,
        "payer_code": payer_code,
        "medical_specialty": medical_specialty,
        "number_inpatient": number_inpatient,
        "number_emergency": number_emergency,
        "number_outpatient": number_outpatient,
        "time_in_hospital": time_in_hospital,
        "num_medications": num_medications,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "number_diagnoses": number_diagnoses,
        "diag_1": ICD9_PRESETS[diag_1_label],
        "diag_2": ICD9_PRESETS[diag_2_label],
        "diag_3": ICD9_PRESETS[diag_3_label],
        "A1Cresult": a1c,
        "max_glu_serum": glu,
        "insulin": insulin,
        "metformin": metformin,
        "change": change_flag,
        "diabetesMed": diab_med,
    }
