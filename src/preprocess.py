"""Data cleaning and preprocessing for VaxTrack-ML.

Cleans two real-world Ethiopian childhood immunization datasets:
1. 2019 EDHS Zero-Dose Study (Zero_Dose_EDHS_2019.dta)
2. 2022 Jimma Zone Childhood Vaccination Study (Radio_vaccine_Data_13Jul2022.csv)
"""

from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def clean_edhs_2019(raw_path: Path, out_path: Path) -> pd.DataFrame:
    """Clean 2019 EDHS Zero-Dose dataset and save processed CSV."""
    df = pd.read_stata(raw_path, convert_categoricals=True)
    initial_rows = len(df)

    # 1. Remove exact duplicate rows if any
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Construct binary target: 1 = Unvaccinated (Zero-Dose / Missed DPT1), 0 = Vaccinated
    df["missed_dpt1"] = (df["dpt1"].astype(str) == "Unvaccinated").astype(int)

    # 3. Clean ANC_visits: convert text categories to numeric
    anc_map = {"no antenatal visits": 0.0, "don't know": np.nan}
    anc_series = df["ANC_visits"].astype(str).replace(anc_map)
    df["ANC_visits_num"] = pd.to_numeric(anc_series, errors="coerce")

    # 4. Drop identifiers, survey weights, constant columns, 100%-null columns, and leakage columns
    drop_cols = [
        "C_line", "Cluster_line", "HH_line", "Mom_line",  # IDs
        "v005", "wgt", "v023",                            # Survey weights / stratum
        "_est_m0", "_est_m1", "_est_m2", "_est_m3",       # Stata model estimation flags
        "b5", "agegroup",                                 # Constant columns
        "husband_employment", "husband_employment_newcat",# 100% missing (998/998 nulls)
        "h3", "has_card", "has_card_newcat",              # Target leakage (card/DPT1 source)
        "dpt1",                                           # Replaced by binary target
        "ANC_visits",                                     # Replaced by ANC_visits_num
        # Drop redundant pre-binned *_cat / *_newcat duplicates where continuous/fine exists
        "mother_age_cat", "maternal_age_cat", "region_newcat",
        "Maternal_education_newcat", "mother_religion_newcat",
        "mother_marital_status_newcat", "birth_order_cat",
        "place_delivery_newcat", "HH_size_cat", "contraceptive_use_cat",
        "birth_last_3yrs_newcat", "num_under5_newcat", "PN_Service_newcat",
        "WI_urban_rural", "ANC_visits_cat",
    ]
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    # Convert categorical columns to clean strings
    for col in df_clean.select_dtypes(include=["category"]).columns:
        df_clean[col] = df_clean[col].astype(str)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(
        f"[EDHS 2019] {initial_rows} -> {len(df_clean)} rows, "
        f"{df_clean.shape[1]} cols | Target missed_dpt1=1: {df_clean['missed_dpt1'].sum()} "
        f"({df_clean['missed_dpt1'].mean():.1%})"
    )
    return df_clean


def clean_jimma_2022(raw_path: Path, out_path: Path) -> pd.DataFrame:
    """Clean 2022 Jimma Zone Childhood Vaccination CSV and save processed CSV."""
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    # 1. Remove duplicates
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Drop children lost to follow-up (outcome unknown; 22 rows) as in the source trial
    df = df[df["Lose_toFollowup"].isna()].reset_index(drop=True)

    # 3. Construct target: incomplete_penta3 (1 = did NOT receive Penta-3, 0 = received Penta-3)
    #    Penta3_604 holds a card date, or the code "44" (card marked, date missing); both mean
    #    the dose was received. Blank = not received. Recall (608f == 3) also counts as received.
    #    This reproduces the published trial counts (control 211/324, intervention 282/314).
    has_p3_card = df["Penta3_604"].notna()
    has_p3_recall = df["how_many_penta_number608f"] == 3.0
    completed_p3 = has_p3_card | has_p3_recall
    df["incomplete_penta3"] = (~completed_p3).astype(int)

    # 4. Fix Excel-corrupted Grade_Level210 values (e.g., '4-Jan' -> 'Grade 1-4')
    grade_fix = {
        "4-Jan": "Grade 1-4",
        "8-May": "Grade 5-8",
        "10-Sep": "Grade 9-10",
        "7": "Grade 5-8",
        "8": "Grade 5-8",
    }
    df["Grade_Level_clean"] = (
        df["Grade_Level210"]
        .replace(grade_fix)
        .fillna("No formal education / Missing")
    )

    # 5. Standardize inconsistent categorical labels
    df["Resident_clean"] = df["Resident103"].str.strip().str.title()
    df["Sex_clean"] = df["Sexof_child202"].replace({"boy": "Male", "girl": "Female"})
    df["Religion_clean"] = df["Religion211"].replace(
        {"protestant": "Protestant", "Chatolic": "Catholic"}
    )

    # 6. Clean sentinel values (99 = Unknown/Missing, '22' typo in kerosene lamp)
    for col in ["Diarrhea_701", "Difficulty_breathing704"]:
        df[col] = df[col].replace({"99": np.nan})
    df["DoYou_Own_Kerosine_Lamp"] = df["DoYou_Own_Kerosine_Lamp"].replace({"22": np.nan})
    df["Listen_radio221"] = df["Listen_radio221"].replace({"3": "Sometimes", "4": "Rarely/No"})

    # 7. Select pre-visit / demographic / access / socioeconomic features (no post-hoc vaccine leakage)
    feature_cols = [
        "group", "Resident_clean", "Sex_clean", "Age_child_inDays203",
        "BirthOrder206", "Age_mother207", "Grade_Level_clean", "Religion_clean",
        "Marital_status212", "Walk_NearImmunizationsite216",
        "DoYou_Own_Electricity217", "DoYou_Own_Radio", "DoYou_Own_TV",
        "DoYou_Own_Mobile", "DoYou_Own_Motorcycle", "DoYou_Own_Livestock_herds218",
        "DoYou_Own_FarmLand219", "Frequencyof_ANCVisits_406", "Place_delivery_407",
        "Listen_radio221", "Listen_radion_drama302",
        "Diarrhea_701", "Fever_702", "Cough_703", "Difficulty_breathing704",
        "incomplete_penta3",
    ]
    df_clean = df[feature_cols].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(
        f"[Jimma 2022] {initial_rows} -> {len(df_clean)} rows, "
        f"{df_clean.shape[1]} cols | Target incomplete_penta3=1: "
        f"{df_clean['incomplete_penta3'].sum()} ({df_clean['incomplete_penta3'].mean():.1%})"
    )
    return df_clean


if __name__ == "__main__":
    clean_edhs_2019(
        RAW_DIR / "Zero_Dose_EDHS_2019.dta",
        PROCESSED_DIR / "edhs_2019_cleaned.csv",
    )
    clean_jimma_2022(
        RAW_DIR / "Radio_vaccine_Data_13Jul2022.csv",
        PROCESSED_DIR / "jimma_2022_cleaned.csv",
    )
