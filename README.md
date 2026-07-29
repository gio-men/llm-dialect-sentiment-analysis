# Can LLMs Handle Dialect Code-Switching?
### An Exploratory Sentiment Analysis Study on Italian Varieties

This repository contains the materials for an independent research project developed as part of the *Human Language Technologies* course at the University of Trento.

The project investigates whether a Large Language Model (LLM) can effectively perform **Sentiment Analysis** on Italian social media posts containing **code-switching between Standard Italian and regional dialects**, and whether its predictions genuinely exploit dialectal information or rely primarily on the Standard Italian portion of the input.

---

## Research Question

Current LLMs achieve remarkable performance on Sentiment Analysis in standard languages, but their behavior on non-standard linguistic phenomena remains largely unexplored.

This study addresses the following questions:

* Can an LLM correctly perform Sentiment Analysis on Italian posts containing code-switching with regional dialects?
* Does the dialectal component influence the model's predictions?
* Which Italian dialects appear to be better represented within the model's semantic space?

---

## Methodology

The project adopts an **ablation-based experimental design**.

Each social media post was evaluated under two conditions:

* **Full**: the original post, including the dialectal code-switching segment;
* **Italian-only**: the dialectal segment replaced with a `[DIALECT]` placeholder.

This design makes it possible to directly compare the model's behaviour in the presence and absence of dialectal information.

The experiment was conducted using:

* **Model:** Gemma 4 (gemma-4-26b-a4b-it)
* **Prompting strategies:** Zero-shot and Few-shot
* **Evaluation metrics:**

  * Accuracy
  * Macro F1-score
  * Prediction Divergence Rate (PDR)
  * Correctness Shift (CS)

---

## Dataset

The experiment relies on the **DIATOPIT** corpus, developed for research on Italian social media posts containing regional language variation (Ramponi and Casula, 2023) [1]. **The dataset is NOT included in this repository.**

DIATOPIT is distributed under specific licensing conditions and therefore cannot be redistributed here.

Researchers interested in reproducing the experiments should obtain the dataset directly from the original authors.

---

## Repository Structure

```text
.
├── paper/
│   └── project_report.pdf
│
├── src/
│   ├── sa_experiment.py
│   └── sa_analysis.py
│
├── prompts/
│   └── prompt_template.md
│
├── results/
│   └── sa_analysis_results.xlsx
│
└── README.md
```

---

## Repository Contents

### `paper/`

Contains the complete project report describing:

* background and motivation;
* data collection and preprocessing;
* annotation guidelines;
* experimental design;
* prompting strategy;
* evaluation methodology;
* quantitative and qualitative analyses;
* discussion and conclusions.

---

### `src/`

Contains the Python scripts used during the project.

* **sa_experiment.py**

  * executes the prompting pipeline through the Gemma API;
  * evaluates the model under Zero-shot and Few-shot conditions;
  * produces prediction files for subsequent analysis.

* **sa_analysis.py**

  * computes the evaluation metrics;
  * performs the statistical analyses;
  * generates the tables reported in the project report.

Sensitive information (API keys, local paths and restricted dataset references) has been removed.

---

### `prompts/`

Contains the prompting template adopted during the experiments.

Example instances originating from the licensed dataset are intentionally omitted.

---

### `results/`

Contains aggregated experimental results generated during the evaluation process.

No original dataset entries are distributed.

---

## Main Findings

The experiments show that:

* the model reaches moderate overall performance on sentiment classification for Italian dialect code-switching;
* dialectal information influences model predictions in approximately one third of the evaluated instances;
* the dialectal component contributes positively to prediction quality more often than negatively;
* the Neapolitan (Campanian) dialect appears to be the variety most consistently exploited by the model, suggesting a richer semantic representation than the other investigated dialects.

---

## Limitations

This project has several limitations, including:

* evaluation on a single Large Language Model;
* relatively small dataset size;
* single-annotator gold standard;
* inclusion of selected idiomatic and reported speech instances due to data availability.

These aspects represent promising directions for future research.

---

## Future Work

Possible extensions include:

* evaluation of additional LLMs;
* larger annotated datasets;
* multi-annotator annotation procedures;
* investigation of pragmatic functions of code-switching (e.g. irony, emphasis, identity expression);
* broader analyses of low-resource dialects in NLP.

The experiments make use of the **DIATOPIT** corpus, created by its original authors, whose work is gratefully acknowledged.

## Acknowledgements

This project was developed as part of the Human Language Technologies course at the University of Trento.

The author gratefully acknowledges Alan Ramponi and collaborators for making the DIATOPIT corpus available for research under its licensing terms.

## References

[1] Alan Ramponi and Camilla Casula. 2023.
**DiatopIt: A Corpus of Social Media Posts for the Study of Diatopic Language Variation in Italy.**
In *Proceedings of the Tenth Workshop on NLP for Similar Languages, Varieties and Dialects (VarDial 2023)*, pages 187–199, Dubrovnik, Croatia. Association for Computational Linguistics.

🔗 **ACL Anthology:** https://aclanthology.org/2023.vardial-1.19/
