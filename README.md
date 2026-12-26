# Game chat moderation: toxicity and scam detection

A chat moderation system for games. A fine-tuned DistilBERT model scores each message as `toxic` and `scam`,
an API allows it, blocks it or sends it to a person, and moderators handle the unsure ones in a dashboard.

![Dashboard with a review queue and a chart of flagged messages, showing demo data](reports/dashboard.jpg)

*Demo data: the scores come from the real model, the dates and past decisions are simulated.*

## Try it

**[Open the live demo](https://wannthe1.github.io/game-chat-moderation/)** on a phone or computer. Type a message and see whether it
would be allowed, reviewed or blocked, or judge ten messages yourself and compare your answers with the model's.
The model (14 MB) runs inside the browser, so messages never leave the device. It is a [smaller, weaker model](#the-browser-demo)
than the one described below.

## Highlights

- **Tested on unseen matches:** F1 of 0.825 on 4,281 real Dota 2 messages, against 0.806 for a TF-IDF baseline.
  The official data files share 1,772 matches, so the data was re-split to stop that leak.
- **Sees through disguised spelling:** a decoder ("tr4sh" -> "trash") raised catches of disguised insults from
  3-4 to 13-14 out of 16 on a small test set written before the decoder existed.
- **Bias found, traced and reduced:** the first model treated "gay" as an insult. [What was fixed, and what was not](#two-failures-investigated-and-fixed).
- **Fast without a GPU:** about 13 ms per message on a laptop CPU.
- **Privacy by default:** the text of allowed messages is never stored. Flagged text is deleted after 30 days.

This is a portfolio project, not a finished product: see [known limitations](#known-limitations).
Test files and training templates contain insults and offensive language.

## How it works

```mermaid
flowchart TD
    A[Message] --> B[Clean text and undo disguised spelling] --> C[DistilBERT scores, then calibration] --> D{Policy}
    D --> E[Allow]
    D --> F[Review]
    D --> G[Block]
    F --> H[Moderator dashboard]
    G --> H
```

| Part | Code in `moderation/` |
|---|---|
| Data and splits | `build_data.py`, `scam_data.py`, `robust_data.py` |
| Models | `baseline.py`, `finetune.py`, `calibration.py`, `export.py` |
| Shared scoring for every model | `evaluate.py`, `compare.py` |
| Text handling | `text.py`, `decode.py` |
| API, storage, dashboard | `api.py`, `scorer.py`, `store.py`, `static/` |
| Browser demo | `public_data.py`, `public_model.py`, `public_export.py`, page in `docs/` |

## Results

DistilBERT columns are the mean of 3 seeds (min-max). Thresholds are chosen on validation data.

| F1 | TF-IDF baseline | DistilBERT | Final model |
|---|---|---|---|
| Toxic: real Dota 2 chat, unseen matches (4,281) | 0.806 | 0.822 (0.819-0.828) | 0.825 (0.818-0.830) |
| Scam: Dota 2 chat + synthetic, unseen templates (4,632) | 0.814 | 0.878 (0.866-0.885) | 0.882 (0.874-0.888) |
| Toxic: second hand-written set (105)* | 0.440 | 0.279 (0.195-0.408) | **0.726** (0.680-0.772) |
| Scam: second hand-written set (105)* | 0.733 | 0.803 (0.788-0.833) | **0.885** (0.865-0.919) |

*Optimistic for the final model: this set was written before the fixes, but its mistakes were
then used to design the decoder. The fair test of the decoder is the third set, below.

All tables: `python -m moderation.compare`.

## Two failures, investigated and fixed

**1. Identity bias.** The first DistilBERT called "im gay" toxic. In CONDA's training messages,
93% of those containing "gay" are toxic (24% overall), so the word itself looked like an insult.
Adding real comments from Civil Comments and short templates raised correct answers on harmless
identity messages from 14-16 to 18-20 out of 20.

*Not solved:* on 551 harmless real-world comments mentioning an identity, false alarms did not fall
(6% before, 8% after). On the 234 toxic ones, recall rose from 17% to 62%.

**2. Disguised spelling.** Training on disguised copies barely helped (2-4 of 15 caught) and lowered
PR-AUC on normal chat, so it was dropped. Decoding text before the model reads it ("tr4sh" -> "trash")
worked. On a third set, written before the decoder existed:

| Correct, each seed | Decoder off | Decoder on |
|---|---|---|
| Toxic, disguised | 4, 3, 3 of 16 | **14, 13, 14 of 16** |
| Scam, disguised | 5, 4, 4 of 6 | **6, 6, 6 of 6** |
| Harmless odd spelling | 14, 13, 14 of 14 | 14, 13, 14 of 14 |

A later fix taught the decoder stretched letters ("l000ser" -> "loser"). It was found through this set's mistakes, so the table
keeps the results from before it. The fix changed one message here and none in the training data.

**Cost:** toxicity PR-AUC on normal chat went from 0.889 to 0.884 (validation: 0.922 to 0.912).
The final model was chosen for fixing these failures, not for the best validation score.

**Calibration.** Platt scaling cut the toxicity calibration error from 0.036 to 0.021, so scores can be
read roughly as probabilities. Scam scores are calibrated mostly on synthetic data and are less trustworthy.

## API

    POST /moderate   {"text": "gg ez uninstall noob"}
    -> {"action": "block", "reasons": ["toxic"], "scores": {"toxic": 0.942, "scam": 0.005},
        "read_as": "gg ez uninstall noob"}

There is also `/moderate/batch` (up to 64 messages) and `/health`. Interactive docs are at `/docs`.
Allowed messages keep only a time and scores. Flagged messages keep their text for review, for 30 days.

### Decisions

Cutoffs are in `moderation/policy.json`: toxic goes to review at 0.20 and is blocked at 0.90. **Scams are
always reviewed, never auto-blocked.** A 0.95 cutoff was 99% precise on validation, but blocked 28 of 165
harmless synthetic messages in the test, all from one phrase ("redeem code gives ... in the shop menu").

On held-out test data:

| Message | Allowed | Sent to review | Blocked |
|---|---|---|---|
| Harmless, real chat (3,298) | 92.3% | 6.0% | 1.6% |
| Toxic, real chat (983) | 14.8% | 18.7% | 66.5% |
| Harmless, synthetic (165) | 77.6% | 22.4% | 0% |
| Scam, synthetic (186) | 4.8% | 95.2% | 0% |

The scam decision was changed after seeing this test, so the last two rows are not a fully fair estimate.

### Speed

ONNX Runtime on a laptop CPU, over local HTTP: about 13 ms per message (p95 18 ms), and 171 messages per second
with 8 requests at once. An 8-bit version was about 3 ms faster per message and 4x smaller, but ranked scams
worse (PR-AUC 0.965 to 0.938), so it is not used.

## Moderator dashboard

Open http://127.0.0.1:8000 while the API runs. Moderators mark each message harmless, toxic or scam, with
buttons or keys, and can undo. Decisions download as JSON lines for retraining. Blocked messages have
their own list, so wrong blocks get noticed.

To try it with made-up traffic (real model scores, simulated dates and decisions):

    .\.venv\Scripts\python.exe -m moderation.demo
    $env:MODERATION_DB = "data/demo.db"; .\.venv\Scripts\python.exe -m uvicorn moderation.api:app

## The browser demo

`docs/` is a static page: ONNX Runtime Web runs an 8-bit ELECTRA-small, and `docs/engine.js` repeats the Python text cleaning,
spelling decoder and tokenizer. Tests check that both languages give the same answers on thousands of messages.

CONDA has no stated license, so this model was trained without it: on Civil Comments, the synthetic scams and written game chat
(`moderation/public_data.py`). CONDA only measured the result. The cost of leaving it out, on the same unseen Dota 2 matches:

| Same cutoffs | Main model | Demo model |
|---|---|---|
| Toxic messages flagged | 85% | 55% |
| Harmless messages flagged | 7.5% | 6% |
| Blocked messages that are really toxic | 92% | 80% |
| Toxic F1 (one seed each) | 0.830 | 0.622 |
| Size | 269 MB | 14 MB |

F1 uses a cutoff tuned on Dota 2 chat for the main model and a fixed 0.5 for the demo model.

An earlier version treated harmless swearing ("damn good shot") as an insult. More examples of swearing at nobody fixed most of
that. They were added after seeing validation mistakes, so the validation scores are optimistic; the CONDA numbers are not affected.

## Data

- **[CONDA](https://github.com/usydnlp/CONDA)**: Dota 2 chat. Explicit and implicit toxicity
  both count as `toxic`. The official train and validation files share 1,772 matches, so this
  project re-splits by match. No license is stated, so the data is not included here.
- **Synthetic scams and safe lookalikes**: `moderation/scam_data.py`. Whole templates are held
  out for validation and test, and URLs are masked.
- **[Civil Comments](https://huggingface.co/datasets/google/civil_comments)** (CC0): short comments that
  mention an identity. Its validation file is used for training, its test file for testing.
- **Hand-written tests**: three files in `data/handwritten/`, never used for training or thresholds.

## Known limitations

- Scam messages and all hand-written tests were written with an AI assistant, not collected from players.
  They are small, so treat their scores as rough.
- **Sarcasm** is still missed: 0 of 4 in every seed.
- **Insults without swear words**, such as "nobody wants you here", are often missed.
- **Some identity attacks** are missed: 5-6 of 10 caught.
- **Safe messages that look like scams** are sometimes flagged: 8-10 of 12 correct.
- "im gay" is no longer auto-blocked, but still scores 0.48 and is sent to review.
- The API and dashboard have no login or rate limit yet. Keep it on your own machine until it does.
- Toxicity data comes from one game and is mostly English.
- Each message is scored alone, without conversation context.

## Run it (PowerShell)

The trained model is not included, because CONDA has no stated license. You need to download the data and train it
first. Built and tested with Python 3.12 on Windows 11. Tests that need the data or model are skipped until both exist.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Put `CONDA_train.csv` and `CONDA_valid.csv` from the CONDA repo in `data/raw/conda/`. Put the Civil Comments
`validation` and `test` parquet files in `data/raw/civil/` as `validation.parquet` and `test.parquet`. Then:

    .\.venv\Scripts\python.exe -m moderation.build_data
    .\.venv\Scripts\python.exe -m moderation.decode
    .\.venv\Scripts\python.exe -m moderation.baseline
    .\.venv\Scripts\python.exe -m moderation.finetune --variant identity
    .\.venv\Scripts\python.exe -m moderation.export
    .\.venv\Scripts\python.exe -m pytest

Start the API, then open http://127.0.0.1:8000 (dashboard) or http://127.0.0.1:8000/docs:

    .\.venv\Scripts\python.exe -m uvicorn moderation.api:app

To rebuild and open the browser demo (http://127.0.0.1:8010):

    .\.venv\Scripts\python.exe -m moderation.public_model
    .\.venv\Scripts\python.exe -m moderation.public_export
    .\.venv\Scripts\python.exe -m http.server 8010 --bind 127.0.0.1 --directory docs

To only run the API, `requirements-serve.txt` is enough (no PyTorch).

`moderation.compare` also needs the `--variant base` and `--variant robust` runs.

Fine-tuning needs an NVIDIA GPU with about 2 GB of free memory. Three seeds take
about 5 minutes on an RTX 3050 laptop GPU.
