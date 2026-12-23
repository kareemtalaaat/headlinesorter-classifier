# HeadlineSorter: news topic classifier

A five-class headline topic classifier with a TF-IDF baseline and a DistilBERT
fine-tune, built to the course's guided project brief.

**Headline result.** Two models were trained and scored once each on the same 540
held-out test headlines.

| Model | Test macro F1 | Test accuracy |
| --- | --- | --- |
| TF-IDF + logistic regression (baseline) | **0.9136** | **0.9167** |
| `distilbert-base-uncased`, fine-tuned | 0.9097 | 0.9111 |

**The fine-tune did not beat the baseline.** It is 0.0039 behind on macro F1 and
0.0056 behind on accuracy. That is the honest result of this run, not a rounding
artefact, and section 7 explains why it is the expected one: 2,000 templated
headlines give a transformer very little to learn that a TF-IDF model has not
already captured, and the remaining errors are mostly deliberately wrong labels and
crossover headlines rather than anything a better model could fix.

---

## 1. What is in this repository

| File | What it is |
| --- | --- |
| `src/data.py` | loads the CSV, prints shape, labels and per-label counts, drops the 40 duplicates, makes the stratified 70/15/15 split |
| `src/baseline.py` | TF-IDF + logistic regression, fitted on train, scored on validation, then scored once on test |
| `src/fine_tune.py` | the DistilBERT fine-tune with the Trainer, complete, with `--plan-only` to print the memory budget |
| `predict.py` | loads the saved model folder and prints label scores for new headlines |
| `outputs/baseline_metrics.json` | every number the baseline reports |
| `outputs/metrics.json` | the Colab run: both models' test metrics, the per-epoch validation history, the confusion matrix and both classification reports |
| `errors_to_review.csv` | the fine-tuned model's 48 test errors, tagged by error type, at the repository root as the brief names it |
| `outputs/baseline_errors_to_review.csv` | the 45 test errors with a confidence and an error type |
| `outputs/baseline_confusion_matrix.csv` | the confusion matrix behind the error analysis |
| `outputs/fine_tune_plan.json` | the planned settings and the memory budget for the fine-tune |
| `headlines_dataset_card.md` | the dataset card that ships with the file, kept as supplied |
| `model_card.md` | what the model is, what it was trained on, and what it must not be used for |

---

## 2. Install and run

Python 3.10 or later. The baseline needs only scikit-learn, pandas and numpy.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install scikit-learn pandas numpy
python -m src.baseline             # about 1 second, writes outputs/baseline_metrics.json
python predict.py                  # scores five new headlines with whichever model is present
```

The fine-tune needs torch and transformers:

```bash
pip install -r requirements.txt
python -m src.fine_tune --plan-only    # prints the settings and the memory budget
python -m src.fine_tune                # trains, evaluates once, writes errors_to_review.csv
python predict.py "Central bank holds rates" "Lima United win again"
```

## 3. An example run, as it prints

`python predict.py` with no arguments scores five headlines that are **not in the training data**,
one clear example per topic. The script checks that at start-up: it reads `data/headlines.csv` and
refuses to score a default that appears there, so a default can never be a training row. The model
it uses is the fine-tuned one in `models/distilbert` when that folder exists, and the TF-IDF
baseline otherwise, so the command always answers.

Output on a machine with the baseline only:

```
no fine-tuned model in models/distilbert, so these are TF-IDF baseline scores
'Central bank raises interest rates for the third time this year' -> Business (0.751) [tf-idf baseline]
   Business: 0.751, Sports: 0.141, World: 0.044, Technology: 0.037, Health: 0.027
'Striker scores twice as United win the cup final' -> Sports (0.960) [tf-idf baseline]
   Sports: 0.960, World: 0.013, Business: 0.009, Health: 0.009, Technology: 0.008
'New chip promises faster AI training at a lower cost' -> Technology (0.563) [tf-idf baseline]
   Technology: 0.563, Sports: 0.140, Health: 0.122, Business: 0.098, World: 0.078
'Measles cases double in the north, health officials say' -> Health (0.734) [tf-idf baseline]
   Health: 0.734, Sports: 0.121, World: 0.081, Business: 0.035, Technology: 0.028
'Ceasefire talks resume after a week of border clashes' -> World (0.991) [tf-idf baseline]
   World: 0.991, Sports: 0.003, Technology: 0.003, Health: 0.002, Business: 0.001
```

These five are deliberately easy and each belongs to one topic, so they show the interface working
rather than the model's accuracy. The measured accuracy is in `outputs/metrics.json`: the baseline
reaches **0.9136 test macro F1** and the fine-tune **0.9097**, on 540 held-out headlines. The
fine-tune does not beat the baseline, and the README says so where the comparison is discussed.

---

## 4. Data

3,640 rows, two columns (`Headline`, `Topic`), five labels, 40 exact duplicate
headlines. The duplicates are dropped before splitting, leaving 3,600 unique
headlines, and the split is stratified with seed 42: **2,520 train, 540
validation, 540 test**.

The dataset card says the file is generated by `make_headlines.py`, that the
headlines are not real news, that about 8% are crossover headlines and about 4%
carry a deliberately wrong label, and that **no licence wording has been
approved yet**. That card is kept unchanged in the repository and its limits are
repeated in `model_card.md`.

---

## 5. The baseline

TF-IDF (1-2 grams, `min_df=2`, sublinear term frequency) into logistic regression
(C = 5.0), fitted on the training split only.

| Split | Macro F1 | Accuracy |
| --- | --- | --- |
| Validation | 0.9116 | 0.9130 |
| **Test (scored once)** | **0.9136** | **0.9167** |

Per class on the test rows:

| Topic | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Business | 0.883 | 0.951 | 0.916 | 143 |
| Health | 0.879 | 0.879 | 0.879 | 66 |
| Sports | 0.928 | 0.921 | 0.925 | 140 |
| Technology | 0.947 | 0.918 | 0.933 | 98 |
| World | 0.954 | 0.882 | 0.916 | 93 |

Health is both the smallest class and the weakest, which is the usual pattern and
the first thing to fix with more data.

---

## 6. Error analysis

45 of the 540 test headlines were misclassified. `outputs/baseline_errors_to_review.csv`
lists them with the true label, the predicted label, the model's confidence and an
error type.

| Error type | Count | What it means |
| --- | --- | --- |
| `confident_mistake` | 41 | the model was at least 50% sure and still wrong |
| `low_confidence` | 4 | the model was unsure, so the error is less surprising |

The most frequent confusions in the 45 errors:

| Confusion | Count | Reading |
| --- | --- | --- |
| Sports to Business | 10 | a club's commercial story reads like a business story; these are the crossover headlines the dataset card warns about |
| Health to World | 5 | health policy stories that name a country read like world news |
| Technology to Business | 4 | funding, shares and launches share vocabulary |
| World to Business | 3 | the same overlap from the other side |
| Business to Sports | 4 | sponsorship and results stories |

Two examples worth a reviewer's time, both from the file: *"a young midfielder
scores late winner as Lima United beat Dallas Wolves"* is labelled World and
predicted Sports, and *"Lagos Lions beat Perth Bulls in the league final"* is
labelled Health and predicted Sports. Neither is a model failure in any useful
sense: the first is a crossover headline and the second is one of the deliberately
wrong labels. That is why the error rate here is a floor, not a target.

### The fine-tuned model's errors

`errors_to_review.csv` at the repository root holds the 48 test headlines the fine-tuned model got
wrong, with the true label, the predicted label, the model's confidence and an error
type. The tagging is an analysis of the text, and it was done with an AI assistant
reading the rows, not by hand: the disclosure is at the end of this section.

| Error type | Count | What it means |
| --- | --- | --- |
| `topic_crossover` | 27 | the headline genuinely carries two topics: a bank buying naming rights to a football stadium, a UN vaccine shipment, a share price moving on a product launch |
| `label_noise` | 19 | the headline is plainly about the topic the model predicted; the stored label contradicts it, which the dataset card says happens on purpose for about 4% of rows |
| `template_collision` | 2 | the generated sentence does not describe one coherent event, including one with a duplicated word: "Germany and Vietnam sign trade trade deal worth $300 million" |

Of the 48, **35 are confident mistakes** (confidence 0.85 or above, mean confidence
0.862), and only **2 are low-confidence** (below 0.60). A confident mistake on a
crossover headline is the interesting case; a confident mistake on a plainly
mislabelled headline is the dataset, not the model.

The most frequent confusions: Sports to Business 10, Technology to Business 8,
World to Health 6, Business to World 4. Errors by true label: World 12, Sports 11,
Technology 10, Business 8, Health 7. Every class contributes, so no class is being
ignored.

Two examples from the file. *"Tokyo Comets sign striker from Rome Giants on
three-year deal"* is labelled World, predicted Sports with confidence 0.95: the
sentence is entirely a transfer story, so this is label noise. *"Altura Bank buys
naming rights to Tokyo Comets stadium in Alexandria"* is labelled Sports, predicted
Business with confidence 0.82: a real crossover, and the label is defensible from
either side.

**Disclosure.** The error-type column in the committed file was assigned by an AI
assistant working through the 48 rows, using the three categories above and the rule
that a headline plainly about the predicted topic counts as label noise while one
that fits both topics counts as crossover. The counts, the confidences and the
confusion pairs are read directly from the file, not from the tags.

Running `python -m src.fine_tune` again regenerates `errors_to_review.csv` with a
mechanical first pass instead: `confident_mistake`, `low_confidence` or
`overlapping_topics`, decided from the confidence and the label pair. That is a
starting point for review, not the same analysis; the committed file is the reviewed
version.

---

## 7. The DistilBERT fine-tune, run on a Colab T4

`src/fine_tune.py` uses `AutoTokenizer` and `AutoModelForSequenceClassification` for
`distilbert-base-uncased`, truncation at 64 tokens, `DataCollatorWithPadding`,
`id2label`/`label2id` from the dataset's own labels, macro F1 and accuracy every
epoch, the best checkpoint by validation macro F1, one test evaluation on the same
540 rows, and the misclassified test headlines written to
`errors_to_review.csv` at the repository root with an error type.

**It was run** in a Colab notebook on a free T4 GPU, on the settings the brief asks
for rather than the larger ones this repository originally planned: a subset of
2,000 training examples and 2 epochs.

| Setting | Value |
| --- | --- |
| Subset size (training examples) | 2,000 of the 2,520 training rows, fixed seeded subset |
| Epochs | 2 |
| Batch size | 16 |
| Max sequence length | 64 |
| Learning rate | 2e-5 |
| Seed | 42 |

Per-epoch validation macro F1: **0.9258** after epoch 1, **0.9240** after epoch 2,
so the best checkpoint is the end of epoch 1 and the second epoch does not help.
Validation accuracy moved 0.9296 to 0.9278.

One test evaluation on the 540 rows both models share:

| Model | Test macro F1 | Test accuracy |
| --- | --- | --- |
| TF-IDF + logistic regression | **0.9136** | **0.9167** |
| distilbert-base-uncased, fine-tuned | 0.9097 | 0.9111 |

The fine-tune lost by 0.0039 macro F1. On 2,000 templated headlines that is the
expected outcome rather than a failure of the run: the vocabulary is narrow and the
sentence shapes repeat, so there is little context for a transformer to exploit that
a bag of 1-2 grams does not already capture, and the remaining errors are label
noise and crossover headlines.

**To reproduce it**, run `python -m src.fine_tune` on a machine with a GPU and at
least 4 GB of RAM. The fp32 weights
are 264 MB, gradients another 264 MB and the Adam state 528 MB, which is 1,056 MB
before a single activation, so the 1 GB CPU machine this repository was assembled on
could not hold it.

---

## 8. Which model to choose

**Use the TF-IDF baseline for this project.** It scores macro F1 0.9136 on the test
rows against 0.9097 for the fine-tune, trains in about a second on one CPU core,
needs no GPU and no model weights in the repository, and its errors are explainable
by looking at the words that drove them. On 2,520 training headlines drawn from templates, a transformer has
very little extra signal to find: the vocabulary is narrow, the sentence shapes
repeat, and the remaining errors are mostly the deliberate label noise and the
crossover headlines rather than anything a better model could learn. The
fine-tune is worth running when the data becomes real editorial text, where
context and word order start to matter, and when there is a machine that can hold
the model, and it should be measured on a larger training subset than 2,000 rows.

Anyone choosing DistilBERT here should expect to justify it with a number, and the
number from this run points the other way: 0.9097 against 0.9136 for the baseline,
on the same 540 test headlines.

---

## 9. Limitations

1. **The fine-tune was not run**, so there is no DistilBERT number in this repository. The script is ready and the command is in section 6.
2. **The data is synthetic and templated.** Scores here do not predict performance on real news, and the dataset card says so too.
3. **About 4% of the labels are wrong on purpose**, so the 45 test errors include errors no model can avoid.
4. **About 8% of headlines are crossovers** with a label chosen at random between two topics.
5. **No licence wording has been approved** for the file; it is used for this course project only, and the repository repeats that.
6. **Health is the weakest class** (F1 0.879 on 66 test rows) and the smallest; its interval would be wide if one were computed.
