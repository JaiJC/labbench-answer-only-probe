"""How much of LAB-Bench can be answered from the answer options alone?

Question: LAB-Bench's own discussion warns that models can score well on hard
questions "by leveraging good test-taking practice (e.g. eliminating unreasonable
distractors and guessing)". This measures that directly: with the question text,
the protocol, the literature and the model all removed, how often does a plain
logistic regression on surface features of the options alone pick the ideal answer?

Data: the public LAB-Bench release, https://huggingface.co/datasets/futurehouse/lab-bench
(LitQA2, ProtocolQA, DbQA, CloningScenarios). SeqQA and the multimodal sets are left
out on purpose: SeqQA options are generated programmatically, so they are not a test
of human-written distractors.

Run: python3 script.py            (about 20 seconds, no GPU, no model API)
     LABBENCH_DIR=/path/to/cache python3 script.py   to reuse a download
"""
import os, re, difflib, urllib.request
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

URL = "https://huggingface.co/datasets/futurehouse/lab-bench/resolve/main/{0}/train-00000-of-00001.parquet"
CACHE = os.environ.get("LABBENCH_DIR", "data")
# category -> column that defines a leakage-safe group (never split inside a group)
SETS = {"LitQA2": "paper", "ProtocolQA": "protocol", "DbQA": "subtask", "CloningScenarios": "plasmid"}
# category -> number of questions reported in Table 1 of the LAB-Bench paper
TABLE1 = {"LitQA2": 248, "ProtocolQA": 135, "DbQA": 650, "CloningScenarios": 41}
WORD = re.compile(r"[A-Za-z0-9]+")


def load(cat):
    """Read one category, downloading it once into CACHE if it is not there."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, cat + ".parquet")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(cat), path)
    return pd.read_parquet(path)


def group_of(cat, row):
    """A stable group label, so a trained model never sees its test group."""
    if cat == "LitQA2":
        src = list(row["sources"])
        return src[0] if src else "none"
    if cat == "ProtocolQA":
        return row["protocol"][:400]
    if cat == "DbQA":
        return row["subtask"]
    return row["question"][:120]


def features(option, siblings):
    """Surface features of one option, using only the other options for context."""
    words = WORD.findall(option)
    lens = [len(s) for s in siblings] or [len(option)]
    sim = [difflib.SequenceMatcher(None, option, s).ratio() for s in siblings] or [0.0]
    other = set().union(*[set(WORD.findall(s)) for s in siblings]) if siblings else set()
    shared = len(set(words) & other) / max(1, len(set(words)))
    return [
        len(option),
        len(words),
        len(option) - np.mean(lens),
        (len(option) - np.mean(lens)) / (np.std(lens) + 1e-6),
        float(len(option) >= max(lens + [len(option)])),
        float(len(option) <= min(lens + [len(option)])),
        sum(c.isdigit() for c in option) / max(1, len(option)),
        sum(c.isupper() for c in option) / max(1, len(option)),
        float("(" in option), float("," in option), float("-" in option),
        float(bool(re.search(r"\b(no|not|none|without|cannot)\b", option, re.I))),
        float(bool(re.search(r"\b(all|both|any|each)\b", option, re.I))),
        np.mean(sim), max(sim), shared,
    ]


def table(cat):
    """One row per option: features, label, question index and group."""
    df = load(cat)
    rows, labels, qid, groups = [], [], [], []
    for i, row in df.iterrows():
        opts = [str(row["ideal"])] + [str(d) for d in row["distractors"]]
        g = group_of(cat, row)
        for k, o in enumerate(opts):
            rows.append(features(o, [x for j, x in enumerate(opts) if j != k]))
            labels.append(1 if k == 0 else 0)
            qid.append(i)
            groups.append(g)
    return (np.array(rows, float), np.array(labels), np.array(qid),
            np.array(groups), df)


def options_only_accuracy(X, y, qid, groups):
    """Held-out accuracy of picking the highest-scoring option, whole groups out."""
    score = np.zeros(len(y))
    n_splits = min(5, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        model.fit(X[tr], y[tr])
        score[te] = model.predict_proba(X[te])[:, 1]
    hit = []
    for q in np.unique(qid):
        m = qid == q
        hit.append(bool(y[m][np.argmax(score[m])]))
    return float(np.mean(hit)), np.array(hit), score


def main():
    out = []
    say = lambda s="": (print(s), out.append(s))
    rows_for_table, detail = [], []
    headline = {}
    for cat, grp in SETS.items():
        X, y, qid, groups, df = table(cat)
        n_opts = 1 + df["distractors"].apply(len)
        chance = float((1.0 / n_opts).mean())
        acc, hit, score = options_only_accuracy(X, y, qid, groups)
        headline[cat] = (acc, chance, len(df), len(np.unique(groups)))
        rows_for_table.append((cat, len(df), round(chance, 3), round(acc, 3),
                               round(acc / chance, 2), len(np.unique(groups)), grp))
        # which artifact: is the ideal answer the longest option?
        longest = np.array([np.argmax([len(str(o)) for o in [r["ideal"]] + list(r["distractors"])]) == 0
                            for _, r in df.iterrows()])
        detail.append((cat, float(longest.mean()), float(hit[longest].mean()) if longest.any() else float("nan"),
                       float(hit[~longest].mean()) if (~longest).any() else float("nan")))
        if cat == "DbQA":
            per = []
            for st in sorted(df["subtask"].unique()):
                m = df["subtask"].values == st
                per.append((st.replace("-v1-public", ""), int(m.sum()), round(float(hit[m].mean()), 3)))
            dbqa_per = per

    say("HEADLINE: A logistic regression that never sees the question, the protocol or the paper "
        "and reads only surface features of the answer options picks the ideal ProtocolQA answer "
        "%.1f%% of the time against a %.1f%% chance rate, rising to %.1f%% on the %.0f%% of ProtocolQA "
        "questions whose ideal answer is the longest option and falling to %.1f%% on the rest, with "
        "LitQA2 at %.1f%% and DbQA at %.1f%% over chance rates of %.1f%% and %.1f%%."
        % (100 * headline["ProtocolQA"][0], 100 * headline["ProtocolQA"][1],
           100 * detail[1][2], 100 * detail[1][1], 100 * detail[1][3],
           100 * headline["LitQA2"][0], 100 * headline["DbQA"][0],
           100 * headline["LitQA2"][1], 100 * headline["DbQA"][1]))
    say()
    say("Reproduction check against Table 1 of the LAB-Bench paper (arXiv:2407.10362):")
    for cat in SETS:
        n = len(load(cat))
        say("  %-18s public %4d of %4d reported  = %.1f%% of the category"
            % (cat, n, TABLE1[cat], 100 * n / TABLE1[cat]))
    say()
    say("Options-only accuracy, whole groups held out:")
    say("  %-18s %5s %8s %9s %7s %7s  %s" % ("category", "n", "chance", "optonly", "ratio", "groups", "group held out"))
    for r in rows_for_table:
        say("  %-18s %5d %8.3f %9.3f %7.2f %7d  %s" % r)
    say()
    say("Where the signal comes from (share of questions whose ideal answer is the longest option):")
    say("  %-18s %8s %12s %12s" % ("category", "longest", "acc if long", "acc if not"))
    for c, f, a, b in detail:
        say("  %-18s %8.3f %12.3f %12.3f" % (c, f, a, b))
    say()
    say("DbQA by subtask (groups are subtasks, so every subtask here was unseen in training):")
    for st, n, a in dbqa_per:
        say("  %-38s n=%3d  options-only %.3f" % (st, n, a))
    say()
    say("Notes: no language model and no retrieval were used anywhere. Option order is never "
        "a feature, since LAB-Bench permutes options at evaluation time.")
    with open("result.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
