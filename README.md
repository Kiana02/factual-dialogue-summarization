# Teaching Small Language Models to Stop Making Things Up

### Factual dialogue summarization with contrastive learning, reproduced and extended

Final project for the **Deep Natural Language Processing** course, Politecnico di Torino (MSc in Data Science and Engineering).
Team: **Kiana Khalili, Sphoorthi Madutha, Kosar, Victor**.

> **In one sentence:** we take a published research method that makes small summarization models more truthful, re-run it on a smaller budget, and test two ideas of our own that the original paper does not cover.

---

## Contents

1. [The problem in plain words](#1-the-problem-in-plain-words)
2. [The paper we build on](#2-the-paper-we-build-on)
3. [How the method works](#3-how-the-method-works)
4. [What we are doing](#4-what-we-are-doing)
5. [Our two extensions](#5-our-two-extensions)
6. [How we measure success](#6-how-we-measure-success)
7. [Results](#7-results)
8. [Project status](#8-project-status)
9. [How we work as a team](#9-how-we-work-as-a-team)
10. [Repository layout](#10-repository-layout)
11. [How to reproduce our work](#11-how-to-reproduce-our-work)
12. [Limitations and honest caveats](#12-limitations-and-honest-caveats)
13. [Glossary](#13-glossary)
14. [Credits, licenses and references](#14-credits-licenses-and-references)

---

## 1. The problem in plain words

Imagine you come back to a group chat with 200 unread messages and ask an AI to tell you what happened. You want a short, accurate summary. What you do **not** want is a summary that sounds great but says that Anna is coming to dinner when she actually cancelled.

That failure has a name in research: **factual inconsistency**, or more casually, **hallucination**. A summary is factually inconsistent when it contains information that is not in the original text or that contradicts it. Summarization models, especially small ones, do this surprisingly often, and the mistakes are hard to spot because the text still reads smoothly.

A small invented example:

| | |
|---|---|
| **Chat** | *Marco:* Are we still on for football Saturday? *Luca:* Can't, my knee is bad. Let's do Sunday. *Marco:* Sunday works, 10am at the usual pitch. |
| **Faithful summary** | Luca can't play on Saturday because of his knee, so they move the football game to Sunday at 10am. |
| **Hallucinated summary** | Marco is injured, so the football game is moved to Saturday at 10am. |

Both are fluent, but only one is true. Our project is about getting small models to produce the first kind.

**Why small models?** Very large language models (like ChatGPT) are good at this, but they are expensive to run, and sending private conversations to an outside service is often not acceptable. Small models can run on a laptop or a company's own server, so making them trustworthy is practically useful.

## 2. The paper we build on

We reproduce and extend:

> Rongxin Zhu, Jey Han Lau, Jianzhong Qi. **Factual Dialogue Summarization via Learning from Large Language Models.** *COLING 2025.* [Paper](https://aclanthology.org/2025.coling-main.302/) | [Authors' code](https://github.com/731935354/symbolic_distill_contrastive_summ)

The authors had an idea: use a big model as a **teacher** for a small **student** model. The big model writes examples of good summaries *and* deliberately flawed ones, and the student learns to tell them apart.

What they found, in short:

- Students trained this way are clearly more faithful to the source chat than students trained normally.
- The best student matched human-written summaries on factual accuracy in their automatic tests and beat them on how informative they were.
- The price is that the new summaries are longer and worded differently from the human ones, so a word-overlap score called ROUGE drops. The authors argue this does not mean the summaries are worse, and we test that claim ourselves.

Their experiments used large GPUs (an NVIDIA A100) and took between 4 and 72 hours per training run. We do not have that, which shapes our design (see section 4).

## 3. How the method works

The pipeline has three stages: **make the training material, train the student, measure the result.**

```
 Chat dialogues (SAMSum)
        |
        v
 [1] TEACHER (a large language model)
        |-- writes 3 CORRECT summaries per chat      ("positives")
        '-- rewrites each with hidden mistakes       ("negatives")
        |
        v
 [2] STUDENT (a small model, Flan-T5) is trained in 4 different ways
        |
        v
 [3] EVALUATION: factual accuracy, word overlap, length, human check
```

### Stage 1: the teacher creates good and bad examples

For every training chat, the teacher produces:

- **Positives:** three correct summaries.
- **Negatives:** for each correct summary, a copy with factual errors planted in it, such as the wrong person doing an action, a wrong time, or an invented detail. The teacher is also asked to explain its errors, which the authors found makes the flawed versions more realistic.

This is called **symbolic knowledge distillation**: instead of copying the teacher's internal numbers, the student only receives the teacher's written *text* as training material.

### Stage 2: four ways to train the student

The student starts as a pretrained small model and is fine-tuned in four ways. Each builds on the last:

| Strategy | What the student is taught | Intuition |
|---|---|---|
| **MLE** (baseline) | Copy the one human-written summary. | Standard practice. |
| **SeqDistill** | Copy the human summary *and* the three correct teacher summaries. | More good examples, with more variety. |
| **MarginContrast** | SeqDistill, plus: the student must rate every correct summary as more likely than every flawed one, by a safety margin. | "Correct versions should beat wrong versions by a clear gap." |
| **PairContrast** | SeqDistill, plus: internally, correct summaries should look alike, and flawed ones should look different from them. | "Good summaries cluster together, bad ones stay away." |

In maths terms, the contrastive strategies add a penalty to the normal training loss: `loss = standard loss + weight x contrastive loss`. The contrastive term is where the "learn from mistakes" happens. The two variants differ in where they look: MarginContrast compares how likely the model thinks each summary is, while PairContrast compares the model's internal representations.

### Stage 3: evaluation

We check the trained models on chats they have never seen, using several measures (explained in section 6).

## 4. What we are doing

Reproducing a paper exactly would need hardware we do not have, so we reproduce its **idea and its comparisons** on a smaller scale and say clearly where we differ.

| | The paper | Our project |
|---|---|---|
| Student model | BART, PEGASUS, Flan-T5 (large) | Flan-T5 **base** (a smaller version) |
| Training data | All of SAMSum (14,732 chats) and DialogSum | A **subset** of SAMSum (1,000 to 3,000 chats) |
| Teacher | ChatGPT (gpt-3.5-turbo) | The authors' released summaries if available, otherwise a free open model |
| Strategies | MLE, SeqDistill, MarginContrast, PairContrast | Same four, plus untrained baseline and our own hybrid |
| Metrics | AlignScore, G-Eval, UniEval, ROUGE, human study | AlignScore, ROUGE, length, small manual study, UniEval if it installs |
| Hardware | A100 GPU | Free Kaggle or Colab GPUs |

The absolute numbers will therefore differ from the paper. What we check is whether the **same pattern appears**: contrastive training beats standard training on faithfulness, and the length-versus-ROUGE trade-off shows up.

**Data.** We use [SAMSum](https://huggingface.co/datasets/samsum), a collection of about 16,000 short, messenger-style chats written by linguists, each with a human summary. Its license (CC BY-NC-ND 4.0) does not allow redistribution, so this repository contains only scripts that download and prepare it.

## 5. Our two extensions

The course asks for work that goes **beyond** the original paper. We chose two directions. (The paper already studies removing parts of its own method, so we deliberately did not repeat that.)

### Extension A: one loss that combines both

**Question:** The two contrastive losses look at different things. Does combining them beat using either alone?

**Idea:** train with `standard loss + a x MarginContrast + b x PairContrast`, then search for good values of `a` and `b`. As a safety check, setting `b = 0` must give back MarginContrast and `a = 0` must give back PairContrast.

**Why it is interesting:** nobody guarantees that two helpful ingredients add up; they might overlap or even interfere. A negative result is still a result, and we will report it either way.

### Extension B: does it generalize, and is it just longer summaries?

Three connected questions, all aimed at weaknesses the paper itself mentions:

1. **New domains.** The paper only tests short everyday chats. We take models trained on SAMSum and test them, with no retraining, on a different kind of dialogue (DialogSum, and customer-service conversations if we can get them). How much does faithfulness drop?
2. **Is it just length?** The new summaries are longer. Longer text could look more "supported" for trivial reasons. We compare models at **matched summary lengths** to see whether the gain survives.
3. **Do the automatic scores match a human reading?** We hand-label factual errors on 50 chats for the main models, using a written error guide (wrong person, wrong action, wrong time or number, invented fact, negation, unclear pronoun) and two annotators, and compare the counts with the automatic score.

## 6. How we measure success

Judging whether a summary is *truthful* is itself hard, so we combine several views.

| Measure | What it tells us | How to read it |
|---|---|---|
| **AlignScore** | An AI judge checks whether each statement in the summary is supported by the chat. | 0 to 1, higher means more faithful. Our main measure. |
| **ROUGE-1 / ROUGE-2** | How many words (or word pairs) overlap with the human summary. | Higher means closer wording to the human reference. It can drop even when a summary is accurate, because a correct summary may be phrased differently. |
| **Summary length** | Average number of words. | Needed to interpret the other two. |
| **UniEval** (if it installs) | Coherence, fluency, relevance. | Checks that faithfulness did not cost readability. |
| **Manual error study** | People count real mistakes. | Our reality check on the automatic scores. |

To keep comparisons honest: every model uses the same data subset, the same random seed and the same settings; we tune only on the validation split; and the test split is used once for final numbers.

## 7. Results

**Results will be added here as the experiments finish.** We prefer to leave this section empty rather than show numbers that are not ours.

For orientation, these are the numbers **reported in the original paper** (Flan-T5 large, full SAMSum, test set). We do not expect to match them, only the ordering:

| Strategy | AlignScore (higher = more faithful) | ROUGE-1 | ROUGE-2 |
|---|---|---|---|
| MLE (standard) | 0.82 | 0.52 | 0.28 |
| SeqDistill | 0.88 | 0.40 | 0.17 |
| MarginContrast | 0.90 | 0.42 | 0.20 |
| PairContrast | 0.91 | 0.38 | 0.16 |

Our tables, plots and a few side-by-side example summaries will go in `results/` and be summarised here:

| Result | Where | Status |
|---|---|---|
| Reproduction table (all strategies) | `results/` | not yet run |
| Extension A: hybrid loss | `results/` | not yet run |
| Extension B: cross-domain | `results/` | not yet run |
| Extension B: length analysis | `results/` | not yet run |
| Extension B: manual error study | `results/` | not yet run |

## 8. Project status

The work is organised into **31 numbered steps** in three phases. The full plan, with owners, reviewers, dates and detailed instructions for every step, is in [`docs/TEAM_PLAN.md`](docs/TEAM_PLAN.md), and each step is also a GitHub issue.

| Phase | Dates | What happens |
|---|---|---|
| 1. Foundations | 13 to 22 Dec | Repository, environment, data preparation, teacher summaries, evaluation tools |
| 2. Reproduction and extension building | 23 Dec to 1 Jan | Train the four strategies; build the code for both extensions |
| 3. Extension experiments and report | 2 to 12 Jan | Run the extensions, build a live demo, write the report |
| Delivery | 13 to 15 Jan | Clean re-run from scratch, final read, submission |

The official course deadline is 13 February 2027; we aim to finish a month earlier.

## 9. How we work as a team

We built our workflow so that **every piece of work is checked by someone else**.

- Each step has one **owner** and one **reviewer**, and the pairs rotate through the whole team.
- Work happens on its own branch and reaches the main branch only through a **pull request** that the reviewer approves. The main branch is protected, so nobody (including the repository owner) can skip this.
- Every pull request has a checklist: does it run from a clean start, do the numbers in the notes match the result files, is anything secret or oversized committed, and can the reviewer explain the work themselves.
- Every merged step is logged in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md), showing who did what. The course requires this, and it also keeps the history honest.
- Everyone owns a distinct part of **each** extension, so contributions never overlap.

## 10. Repository layout

| Folder / file | Purpose |
|---|---|
| `data/` | Scripts that download and prepare datasets (the data itself is never stored here) |
| `src/` | Training code and the loss functions, including our hybrid |
| `evaluation/` | Scripts that compute AlignScore, ROUGE and length |
| `configs/` | One settings file per experiment, so each run can be repeated exactly |
| `results/` | Result tables, plots and model outputs |
| `demo/` | A small web app where you paste a chat and get a summary |
| `docs/` | The team plan and a short write-up for every step |
| `CONTRIBUTIONS.md` | Who did what, step by step |
| `LICENSE` | Apache-2.0 |

## 11. How to reproduce our work

> This section is filled in as the steps are merged. The goal is that anyone can rerun everything from the instructions below alone.

1. **Set up the environment:** Python version, pinned library versions (`requirements.txt`), and the GPU used. *(Step 2)*
2. **Prepare the data:** one command downloads SAMSum and builds the exact same subsets every time. *(Step 3)*
3. **Get the teacher summaries:** one command, or a download, depending on what the authors released. *(Steps 5, 8)*
4. **Train a model:** one config file per strategy. *(Steps 9 to 12, 13)*
5. **Evaluate:** one command produces the results table. *(Steps 4, 7)*
6. **Try the demo:** a single command starts the web app. *(Step 17)*

Before submission, a team member re-runs the whole pipeline on a fresh machine using only this README (Step 28). If a step fails, the README is wrong, and we fix it.

## 12. Limitations and honest caveats

- **Smaller scale than the paper.** A smaller model and a data subset mean our numbers are not directly comparable to the published ones.
- **Different teacher possible.** If the authors' teacher summaries are not fully released, we generate our own with an open model. That changes the quality of the training material, and we will say so.
- **Automatic scores are imperfect.** AlignScore and similar tools correlate with human judgement but are not the same as it; the paper itself reports uneven agreement. This is why we add a manual check.
- **Short chats only.** SAMSum chats are brief and casual. Conclusions may not hold for long meetings or technical conversations.
- **Fixed budget.** Free GPUs limit how many settings and random seeds we can try, so small differences between models should not be over-read.

## 13. Glossary

| Term | Meaning |
|---|---|
| **Summarization** | Writing a short text that captures the main points of a longer one. |
| **Hallucination / factual inconsistency** | A statement in a summary that is not supported by, or contradicts, the source. |
| **Language model** | A program trained on large amounts of text that predicts and generates text. |
| **Fine-tuning** | Further training of an existing model on a specific task. |
| **Teacher / student** | A large model that produces training material, and a small model that learns from it. |
| **Distillation** | Transferring what a big model can do into a smaller one. |
| **Contrastive learning** | Training by comparison: pull good examples together, push bad ones away. |
| **Loss** | A number measuring how wrong the model currently is; training tries to reduce it. |
| **Train / validation / test split** | Data for learning, for choosing settings, and for the final untouched check. |
| **Checkpoint** | A saved copy of a model during or after training. |
| **Seed** | A number that fixes randomness so a run can be repeated exactly. |
| **Ablation** | An experiment that removes one component to see what it contributed. |

## 14. Credits, licenses and references

- This project is based on the work of Zhu, Lau and Qi (University of Melbourne). Their code is licensed under Apache-2.0. Any file we copy or adapt from it keeps its original notice and says what we changed.
- Our code is released under the **Apache-2.0** license (see `LICENSE`).
- **SAMSum** (Gliwa et al., 2019) is licensed CC BY-NC-ND 4.0 and is not redistributed here. Please obtain it from its original source.
- Tools used for evaluation: [AlignScore](https://github.com/yuh-zha/AlignScore) (Zha et al., 2023), [UniEval](https://github.com/maszhongming/UniEval) (Zhong et al., 2022), ROUGE (Lin, 2004).

**Main reference**

```bibtex
@inproceedings{zhu-etal-2025-factual,
    title = "Factual Dialogue Summarization via Learning from Large Language Models",
    author = "Zhu, Rongxin  and Lau, Jey Han  and Qi, Jianzhong",
    booktitle = "Proceedings of the 31st International Conference on Computational Linguistics",
    year = "2025",
    address = "Abu Dhabi, UAE",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.coling-main.302/",
    pages = "4474--4492"
}
```

*Questions about the project? Open an issue in this repository.*
