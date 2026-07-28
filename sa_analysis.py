"""
sa_analysis.py
--------------
Quantitative and qualitative analysis of the results obtained 
from the Sentiment Analysis experiment on CSW Italian-dialect texts.

Computed metrics:
  1. Accuracy e F1-macro  (global + per dialect, for every condition)
  2. Prediction Divergence Rate  (global + per dialect)
  3. Correctness Shift  (global + per dialect)
  4. Distribution of the predictions per class and condition


Output: 
    Excel file with a sheet for every type of analysis + sheet with error summary (INVALID / ERROR).

Use:
    python sa_analysis.py

Requirements:
    pip install pandas openpyxl scikit-learn
"""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Configuration 

INPUT_FILE  = "sa_experimental_results.xlsx"
OUTPUT_FILE = "SA_ANALYSIS_RESULTS.xlsx"

COL_ID     = "id"
COL_GOLD   = "SA"
COL_REGION = "region"

# The 4 experimental conditions
CONDITIONS = [
    ("pred_full_zs", "Full / Zero-shot"),
    ("pred_full_fs", "Full / Few-shot"),
    ("pred_ita_zs",  "Italian-only / Zero-shot"),
    ("pred_ita_fs",  "Italian-only / Few-shot"),
]

# Couples full vs. italian-only (for PDR and Correctness Shift)
PAIRS = [
    ("pred_full_zs", "pred_ita_zs", "Zero-shot"),
    ("pred_full_fs", "pred_ita_fs", "Few-shot"),
]

LABELS   = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
REGIONS  = ["Campania", "Veneto", "Sicilia"]

# Utilities 

def is_valid(val: str) -> bool:
    return str(val).strip().upper() in LABELS

def normalize(val: str) -> str:
    return str(val).strip().upper()

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, dtype=str)
    print(f"Uploaded dataset: {len(df)} rows | Columns: {list(df.columns)}")
    return df

# Accuracy and F1-macro 

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    
    rows = []

    subsets = {"Globale": df} | {r: df[df[COL_REGION] == r] for r in REGIONS}

    for scope, subset in subsets.items():
        gold_all = subset[COL_GOLD].apply(normalize)

        for col, label in CONDITIONS:
            # Filtra solo le righe con predizioni valide
            mask  = subset[col].apply(is_valid)
            gold  = gold_all[mask]
            pred  = subset.loc[mask, col].apply(normalize)
            n_err = (~mask).sum()

            if len(gold) == 0:
                continue

            acc = accuracy_score(gold, pred)
            f1  = f1_score(gold, pred, labels=LABELS, average="macro",
                           zero_division=0)

            rows.append({
                "Scope":      scope,
                "Condizione": label,
                "N validi":   len(gold),
                "N errori":   n_err,
                "Accuracy":   round(acc, 4),
                "F1-macro":   round(f1, 4),
            })

    return pd.DataFrame(rows)


# Detailed classification report

def compute_classification_reports(df: pd.DataFrame) -> pd.DataFrame:
    
    rows = []
    gold_all = df[COL_GOLD].apply(normalize)

    for col, label in CONDITIONS:
        mask = df[col].apply(is_valid)
        gold = gold_all[mask]
        pred = df.loc[mask, col].apply(normalize)

        report = classification_report(
            gold, pred, labels=LABELS,
            output_dict=True, zero_division=0
        )
        for lbl in LABELS:
            rows.append({
                "Condizione": label,
                "Classe":     lbl,
                "Precision":  round(report[lbl]["precision"], 4),
                "Recall":     round(report[lbl]["recall"], 4),
                "F1":         round(report[lbl]["f1-score"], 4),
                "Support":    int(report[lbl]["support"]),
            })

    return pd.DataFrame(rows)


# Distribution of predictions 

def compute_label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    
    rows = []
    all_cols = [("Gold (manuale)", COL_GOLD)] + \
               [(label, col) for col, label in CONDITIONS]

    for display_label, col in all_cols:
        valid = df[col].apply(is_valid) if col != COL_GOLD else pd.Series([True]*len(df))
        counts = df.loc[valid, col].apply(normalize).value_counts()
        total  = counts.sum()
        for lbl in LABELS:
            n = counts.get(lbl, 0)
            rows.append({
                "Condizione": display_label,
                "Classe":     lbl,
                "Count":      n,
                "%":          round(n / total * 100, 1) if total > 0 else 0,
            })

    return pd.DataFrame(rows)


# Prediction Divergence Rate

def compute_pdr(df: pd.DataFrame) -> pd.DataFrame:
    
    rows = []
    subsets = {"Globale": df} | {r: df[df[COL_REGION] == r] for r in REGIONS}

    for scope, subset in subsets.items():
        for col_full, col_ita, strategy in PAIRS:
            mask = subset[col_full].apply(is_valid) & subset[col_ita].apply(is_valid)
            s    = subset[mask]
            if len(s) == 0:
                continue

            divergent = (s[col_full].apply(normalize) != s[col_ita].apply(normalize)).sum()
            pdr = divergent / len(s)

            rows.append({
                "Scope":    scope,
                "Strategia": strategy,
                "N validi": len(s),
                "Divergenti": int(divergent),
                "PDR":       round(pdr, 4),
                "PDR %":     round(pdr * 100, 1),
            })

    return pd.DataFrame(rows)


# Correctness Shift 

def compute_correctness_shift(df: pd.DataFrame) -> pd.DataFrame:
    
    rows = []
    subsets = {"Globale": df} | {r: df[df[COL_REGION] == r] for r in REGIONS}

    for scope, subset in subsets.items():
        for col_full, col_ita, strategy in PAIRS:
            mask = (subset[col_full].apply(is_valid) &
                    subset[col_ita].apply(is_valid))
            s    = subset[mask].copy()
            if len(s) == 0:
                continue

            gold      = s[COL_GOLD].apply(normalize)
            pred_full = s[col_full].apply(normalize)
            pred_ita  = s[col_ita].apply(normalize)

            ok_full = (pred_full == gold)
            ok_ita  = (pred_ita  == gold)

            cc = (ok_full &  ok_ita).sum()
            cw = (ok_full & ~ok_ita).sum()
            wc = (~ok_full &  ok_ita).sum()
            ww = (~ok_full & ~ok_ita).sum()
            n  = len(s)

            rows.append({
                "Scope":              scope,
                "Strategia":          strategy,
                "N":                  n,
                "Correct→Correct":    cc,
                "Correct→Wrong":      cw,
                "Wrong→Correct":      wc,
                "Wrong→Wrong":        ww,
                "C→C %":              round(cc/n*100, 1),
                "C→W % (dialetto aiuta)":  round(cw/n*100, 1),
                "W→C % (dialetto confonde)": round(wc/n*100, 1),
                "W→W %":              round(ww/n*100, 1),
            })

    return pd.DataFrame(rows)


# Summary of errors

def compute_error_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Lista degli item con predizioni INVALID o ERROR per revisione."""
    rows = []
    for col, label in CONDITIONS:
        mask = ~df[col].apply(is_valid)
        errs = df[mask][[COL_ID, COL_REGION, COL_GOLD, col]]
        for _, row in errs.iterrows():
            rows.append({
                "Condizione": label,
                "ID":         row[COL_ID],
                "Region":     row[COL_REGION],
                "Gold":       row[COL_GOLD],
                "Output":     row[col],
            })
    return pd.DataFrame(rows)


# Export 

def save_to_excel(sheets: dict, path: str):
    """Salva un dizionario {nome_foglio: DataFrame} in un file Excel."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df_sheet in sheets.items():
            df_sheet.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"\nFile salvato: {path}")


# Main 

def main():
    df = load_data(INPUT_FILE)

    print("\nCalcolo metriche in corso...")

    metrics      = compute_metrics(df)
    cls_report   = compute_classification_reports(df)
    distribution = compute_label_distribution(df)
    pdr          = compute_pdr(df)
    cs           = compute_correctness_shift(df)
    errors       = compute_error_summary(df)

    # Stampa riepilogo a terminale
    print("\n── Accuracy e F1-macro (globale) ──")
    global_metrics = metrics[metrics["Scope"] == "Globale"]
    print(global_metrics[["Condizione","N validi","N errori",
                           "Accuracy","F1-macro"]].to_string(index=False))

    print("\n── Prediction Divergence Rate (globale) ──")
    global_pdr = pdr[pdr["Scope"] == "Globale"]
    print(global_pdr[["Strategia","N validi","Divergenti",
                       "PDR","PDR %"]].to_string(index=False))

    print("\n── Correctness Shift (globale) ──")
    global_cs = cs[cs["Scope"] == "Globale"]
    print(global_cs[["Strategia","N","C→C %",
                      "C→W % (dialetto aiuta)",
                      "W→C % (dialetto confonde)",
                      "W→W %"]].to_string(index=False))

    if len(errors) > 0:
        print(f"\n⚠ Output invalidi/errori trovati: {len(errors)}")

    save_to_excel({
        "Accuracy_F1":         metrics,
        "F1_per_classe":       cls_report,
        "Distribuzione":       distribution,
        "PDR":                 pdr,
        "Correctness_Shift":   cs,
        "Errori":              errors,
    }, OUTPUT_FILE)


if __name__ == "__main__":
    main()
