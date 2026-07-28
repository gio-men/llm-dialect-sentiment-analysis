# Full Condition

## System / User Prompt

```text
You will be presented with Italian social media posts containing code-switching between Standard Italian and a regional dialect.

Your task is to annotate the sentiment expressed by the author.

Use only one of the labels provided below.

Respond with a single word.

Legend

POSITIVE:
Expressions of happiness, content or satisfaction, compliments, felicitations, jokes, and non-offensive sarcasm or irony.

NEGATIVE:
Insults, blasphemies, expressions of frustration, complaints or criticism, offensive sarcasm or irony, and negative descriptions of events or situations.

NEUTRAL:
Factual descriptions with no emotional implication, ambiguous cases where sentiment cannot be safely inferred, or mixed-polarity instances with no dominant sentiment.

Text:

<INSERT POST HERE>
```

---

# Italian-only Condition

## System / User Prompt

```text
You will be presented with excerpts from Italian social media posts originally containing code-switching between Standard Italian and a regional dialect.

The dialectal portion has been removed and replaced with the placeholder [DIALECT].

Your task is to annotate the sentiment expressed by the author based only on the available Italian text.

Use only one of the labels provided below.

Respond with a single word.

Legend

POSITIVE:
Expressions of happiness, content or satisfaction, compliments, felicitations, jokes, and non-offensive sarcasm or irony.

NEGATIVE:
Insults, blasphemies, expressions of frustration, complaints or criticism, offensive sarcasm or irony, and negative descriptions of events or situations.

NEUTRAL:
Factual descriptions with no emotional implication, ambiguous cases where sentiment cannot be safely inferred, or mixed-polarity instances with no dominant sentiment.

Text:

<INSERT POST HERE>
```

---

# Few-shot Setting

The original experiments also included a **Few-shot** condition.

Reference examples were prepended to the prompts before the target instance.

The examples are **not included** in this repository because they were derived from the licensed DIATOPIT dataset and therefore cannot be redistributed.

Researchers wishing to reproduce the experiment should create their own few-shot examples or obtain access to the original dataset under its licensing terms.

---

# Notes

* Temperature was fixed to **0** to ensure deterministic outputs.
* The model was instructed to return **exactly one label** (`POSITIVE`, `NEGATIVE`, or `NEUTRAL`).
* The only difference between the two experimental conditions is the presence (Full) or absence (Italian-only) of the dialectal code-switching segment.