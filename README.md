# Laya System One

A small model (0.44B parameters) that answers typed questions about a text with calibrated probabilities. You give it a text or
a JSON object and questions of three types: `choice` (pick one of these), `noul` (yes or no) and `score` (which level).
It does not write text.

- **Weights:** <https://huggingface.co/kleinpanic93/laya-gliclass>
- **Base model:** [knowledgator/gliclass-v4-edge](https://huggingface.co/knowledgator/gliclass-v4-edge) at `885af1af` (Apache-2.0)
- **This repository:** the code that made the training rows, the trainer, the scorers, and every pass mark with its result, including
  the failures ([GATE.md](GATE.md)).

## Results

[System One Bench](https://github.com/alilibx/system-one-bench) v1, 8 English suites, accuracy in percent. The Clef and Jev numbers
are the ones its authors publish. The other two rows were measured here with the same scorer.

| Model | AG News | Banking77 | BoolQ | Emotion | SST-2 | SST-5 | Typed decisions | XNLI | **Mean** |
|---|---|---|---|---|---|---|---|---|---|
| **This model** | 88.5 | 94.5 | 86.0 | 80.5 | 95.5 | 64.0 | 78.4 | 89.3 | **84.6** |
| Clef | 90.5 | 95.5 | 91.0 | 58.5 | 97.0 | 51.5 | 72.2 | 88.7 | 80.6 |
| Jev | 87.5 | 79.5 | 89.5 | 56.5 | 94.5 | 63.5 | 73.1 | 88.0 | 79.0 |
| Base model, untrained | 91.5 | 88.5 | 83.5 | 64.5 | 92.0 | 53.0 | 52.9 | 88.7 | 76.8 |

**Read this before you quote the mean.** The model trained on the public *train* splits of banking77, BoolQ, emotion, SST-2, SST-5,
MultiNLI and typed-decisions. The benchmark uses the *test* splits of the same datasets. No benchmark text was found in the
training rows, except one two-word review ("what's next?"). Training on the same kind of question is still an advantage that a model
without it does not have. Most of the lead over Clef comes from two such suites, Emotion and SST-5. Clef is better on four of the eight; on BoolQ it is 5 points better. Without Emotion, several published models (Glide, for example) score higher than this one.

A fairer test of general skill is our exam of 1,343 questions from seven datasets that we never trained on (`exam()` in
[train/general_rows.py](train/general_rows.py)):

| Model | Exam |
|---|---|
| Base model, untrained | 78.1 |
| **This model** | 76.7 |

So the training made the model much better at its tasks and 1.4 points worse on unseen kinds of question. We do not know which data
the makers of the base model used, so its exam score may not be on unseen data.

It was also tested on private sets of real requests. It picks the right tool in 130 of 151 cases, says correctly that no tool
fits in 142 of 149, and answers 270 of 304 questions about real chat messages.

**It missed two of our four pass marks** ([GATE.md](GATE.md)): it is more than 3 points behind Clef on BoolQ, and the exam mark was 77.0. No
candidate met all four. This one was chosen because it is the best on our own tasks.

### Limits

- About seven candidate models were compared on the same tests, so the scores of the chosen one are slightly optimistic.
- It is weak at logic puzzles with several steps (52% on that part of the exam) and at rating long answers (36%).
- English only. The scorer cuts texts over 4,096 tokens. Memory grows with the square of the length: 2.4 GiB for one question of 2,560 tokens, more than 3 GiB above 3,072.
- It has not been run on the [Decision Index](https://github.com/apolinario/decision-index).
- Do not use it as the only check for safety or for decisions about people.

### Speed

DGX Spark GPU, bf16, median of one request, 1.6 GiB of GPU memory at peak in these cases:

| Text | 1 question | 4 questions |
|---|---|---|
| 20 words | 37 ms | 73 ms |
| 200 words | 45 ms | 124 ms |
| 800 words | 218 ms | 792 ms |

## Use it

```sh
pip install gliclass==0.1.22 torch transformers huggingface_hub
hf download kleinpanic93/laya-gliclass --local-dir laya
git clone https://github.com/kleinpanic/laya-systemone && cd laya-systemone
```

```python
import sys; sys.path.insert(0, "eval")
from predict_gliclass import Decider

model = Decider("../laya", device="cuda")  # or "cpu"
print(model.predict(
    {"message": "my card was charged twice", "sender": "customer"},
    {
        "topic": {"type": "choice", "instructions": "What is this about?",
                  "criteria": {"billing": "Charges and refunds", "login": "Access to the account", "none": "Something else"}},
        "angry": {"type": "noul", "instructions": "Is the sender angry?"},
        "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["can wait", "this week", "today"]},
    },
))
```

Use this code for questions and not the plain GLiClass pipeline: the way a question is written into the prompt
([train/gliclass_rows.py](train/gliclass_rows.py)) and the fitted temperatures (`decision.json`) are part of the model.

## How a small model got better

1. **Marks first.** Every round had its pass marks written down before training. Models and mixes were chosen on calibration rows only.
2. **A better start.** Rounds on the original Laya base stopped rising near 83. A newer base of the same size started higher on unseen questions.
3. **Broad public rows.** About 40 kinds of question from public train splits, in several layouts ([train/formats.py](train/formats.py)).
4. **Balance.** Scarce kinds were repeated and learned kinds were cut.
5. **Matched pairs.** For tool choice, the same request appears once with the right tool in the list and once without it
   ([train/pair_rows.py](train/pair_rows.py)). This moved all three tool counts over their marks for the first time.
6. **Practice on the weak spot.** 6,872 public rows that ask whether a message is a request ([train/request_rows.py](train/request_rows.py)).
7. **Mixing back.** The final weights are 70% trained and 30% base, averaged. This kept some of the general skill of the base.

One round trained for 110 minutes on one RTX 6000 Ada, about 2 USD of rented time.

## Data and licences

The code and the weights are Apache-2.0. The training rows are not published here. The scripts rebuild the public ones from their
sources; each source, its revision and its licence is listed at the top of [train/general_rows.py](train/general_rows.py) and
[train/skill_rows.py](train/skill_rows.py). About a fifth of the rows are synthetic and are described, not published.

Check these before commercial use: `dair-ai/emotion` says research and education only, SST-2 and SST-5 state no clear licence, and several
sources are CC-BY-SA. GoEmotions (Reddit) and Civil Comments contain public comments by real people, and OpenAssistant contains messages by volunteers.

**Teachers.** 13% of the training answers (19,011 of 149,068) are the average of the dataset label and the probabilities of
[Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) (Apache-2.0), only where Clef-Flash agreed with the label
([train/clef_teacher.py](train/clef_teacher.py)). So part of this model learned from the family it is compared with. No answer of Jev was
used as a training label.

## Repeat it

```sh
python train/general_rows.py --help    # public rows and the exam
python train/gliclass_trainer.py --model BASE --train train.jsonl --cal cal.jsonl --out OUT --seconds 6600
python eval/predict_gliclass.py --model OUT --cases exam.jsonl --out answers.jsonl
python eval/score.py exam.jsonl answers.jsonl
```

This is an independent project. It is not affiliated with the makers of Laya, GLiClass, Clef or Jev.
