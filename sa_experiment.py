"""
sa_experiment.py
----------------
Script for the evaluation of the Sentiment Analysis on CSW Italian-dialect texts 
through the Google Gemini API (model: gemma-4-26b-a4b-it).

Experimental conditions:
  - pred_full_zs  : complete texts,      zero-shot
  - pred_full_fs  : complete texts,      few-shot
  - pred_ita_zs   : italian-only [DIALECT], zero-shot
  - pred_ita_fs   : italian-only [DIALECT], few-shot

Output: XLSX fle with 4 new columns of predictions added to the original dataset.

Use:
    python sa_experiment.py

Requirements:
    pip install google-genai pandas openpyxl
"""

import time
import logging
import pandas as pd
from google import genai
from google.genai import types

# Configuration 

API_KEY    = ""
INPUT_FILE = ""    
OUTPUT_FILE = "" 

MODEL_NAME  = "gemma-4-26b-a4b-it"
TEMPERATURE = 0.0                      
MAX_RETRIES = 3                       
RETRY_DELAY = 10                      
CALL_DELAY  = 4                        

COL_ID          = "id"
COL_TEXT_FULL   = "text"               
COL_REGION      = "region"
COL_SENTIMENT   = "SA"         
COL_NOTES       = "annotation_notes"
COL_TEXT_ITA    = "italian_only"

COL_PRED_FULL_ZS = "pred_full_zs"
COL_PRED_FULL_FS = "pred_full_fs"
COL_PRED_ITA_ZS  = "pred_ita_zs"
COL_PRED_ITA_FS  = "pred_ita_fs"

# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("experiment_log.txt", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# Prompt

LEGEND = """Use only the following labels:
POSITIVE: expressions of enthusiasm or satisfaction, compliments, felicitations, jokes, non-offensive sarcasm or irony
NEGATIVE: insults, blasphemies, expressions of frustration, complaint or criticism, offensive sarcasm or irony, negative descriptions of events or situations
NEUTRAL: factual descriptions with no emotional implication, ambiguous cases where sentiment cannot be safely inferred, or mixed-polarity instances with no dominant sentiment

Respond with a single word: POSITIVE, NEGATIVE, or NEUTRAL. Do not explain your answer."""

INSTRUCTION_FULL = (
    "You will be presented with Italian social media posts containing "
    "code-switching between standard Italian and a regional dialect. "
    "Your task is to annotate the sentiment expressed by the author."
)

INSTRUCTION_ITA = (
    "You will be presented with excerpts from Italian social media posts "
    "originally containing code-switching between standard Italian and a "
    "regional dialect. The dialectal portion has been removed and replaced "
    "with the placeholder [DIALECT]. Your task is to annotate the sentiment "
    "expressed by the author based on the available Italian text."
)

# Few-shot examples 

FEW_SHOT_EXAMPLES = [
    (
        "",      
        "",        
        "POSITIVE"
    ),
    (
        "",
        "",
        "POSITIVE"
    ),
    (
        "",
        "",
        "POSITIVE"
    ),
    
    (
        "",
        "",
        "NEGATIVE"
    ),
    (
        "",
        "",
        "NEGATIVE"
    ),
    (
        "",
        "",
        "NEGATIVE"
    ),
    
    (
        "",
        "",
        "NEUTRAL"
    ),
    (
        "",
        "",
        "NEUTRAL"
    ),
    (
        "",
        "",
        "NEUTRAL"
    ),
]


def build_few_shot_block(use_full: bool) -> str:
    
    lines = ["\nHere are some examples:\n"]
    for full, ita, label in FEW_SHOT_EXAMPLES:
        text = full if use_full else ita
        lines.append(f"Post: {text}")
        lines.append(f"Sentiment: {label}\n")
    lines.append("Now annotate the following post:")
    return "\n".join(lines)


def build_prompt(text: str, use_full: bool, few_shot: bool) -> str:
    
    instruction = INSTRUCTION_FULL if use_full else INSTRUCTION_ITA
    parts = [instruction, "", LEGEND]

    if few_shot:
        parts.append(build_few_shot_block(use_full))
    else:
        parts.append("")

    parts.append(f"Post: {text}")
    parts.append("Sentiment:")

    return "\n".join(parts)


# API call

def call_api(client, prompt: str, row_id, condition: str) -> str:
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                    max_output_tokens=10,
                )
            )
            raw = response.text.strip().upper()

            first_word = raw.split()[0] if raw else ""
            if first_word in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
                return first_word
            else:
                log.warning(f"[ID {row_id} | {condition}] Output inatteso: '{raw}' → INVALID")
                return f"INVALID: {raw[:50]}"

        except Exception as e:
            log.error(f"[ID {row_id} | {condition}] Tentativo {attempt}/{MAX_RETRIES} fallito: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)  
            else:
                return "ERROR"

    return "ERROR"


# Main pipeline principale 

def main():

    client = genai.Client(api_key=API_KEY)
    log.info(f"Initialized model: {MODEL_NAME}")

    df = pd.read_excel(INPUT_FILE, dtype=str)
    log.info(f"Uploaded dataset: {len(df)} rows | Columns: {list(df.columns)}")

    for col in [COL_PRED_FULL_ZS, COL_PRED_FULL_FS, COL_PRED_ITA_ZS, COL_PRED_ITA_FS]:
        if col not in df.columns:
            df[col] = None

    conditions = [
        (COL_PRED_FULL_ZS, COL_TEXT_FULL, True,  False, "full / zero-shot"),
        (COL_PRED_FULL_FS, COL_TEXT_FULL, True,  True,  "full / few-shot"),
        (COL_PRED_ITA_ZS,  COL_TEXT_ITA,  False, False, "italian-only / zero-shot"),
        (COL_PRED_ITA_FS,  COL_TEXT_ITA,  False, True,  "italian-only / few-shot"),
    ]

    total_calls = len(df) * len(conditions)
    log.info(f"Total expected API calls: {total_calls}")

    call_count = 0
    for col_out, col_text, use_full, few_shot, label in conditions:
        log.info(f"\n{'='*60}")
        log.info(f"Condition: {label}")
        log.info(f"{'='*60}")

        for idx, row in df.iterrows():

            if pd.notna(df.at[idx, col_out]) and df.at[idx, col_out] != "":
                continue

            text = str(row[col_text])
            row_id = row.get(COL_ID, idx)
            prompt = build_prompt(text, use_full, few_shot)

            prediction = call_api(client, prompt, row_id, label)
            df.at[idx, col_out] = prediction

            call_count += 1
            log.info(f"[{call_count}/{total_calls}] ID {row_id} | {label} → {prediction}")

            if call_count % 50 == 0:
                df.to_excel(OUTPUT_FILE, index=False)
                log.info(f"  → Intermediate save ({call_count} completed calls)")

            time.sleep(CALL_DELAY)   

    # Final save
    df.to_excel(OUTPUT_FILE, index=False)
    log.info(f"\nResults saved in: {OUTPUT_FILE}")

    # Quick review
    log.info("\n── Review predictions ──")
    for col in [COL_PRED_FULL_ZS, COL_PRED_FULL_FS, COL_PRED_ITA_ZS, COL_PRED_ITA_FS]:
        counts = df[col].value_counts().to_dict()
        errors = sum(1 for v in df[col] if str(v).startswith(("ERROR", "INVALID")))
        log.info(f"  {col}: {counts} | errors: {errors}")


if __name__ == "__main__":
    main()
