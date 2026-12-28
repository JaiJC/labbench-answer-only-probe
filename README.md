# How much of LAB-Bench can be answered from the answer options alone?

Question: LAB-Bench's own discussion section warns that models can score well on hard
questions "by leveraging good test-taking practice (e.g. eliminating unreasonable
distractors and guessing)". This measures the size of that effect directly. With the
question text, the protocol, the paper and the model all removed, how often can the
ideal answer be picked from surface features of the options alone?

Their paper: LAB-Bench: Measuring Capabilities of Language Models for Biology Research,
arXiv:2407.10362, https://doi.org/10.48550/arXiv.2407.10362

Data: the public LAB-Bench release on Hugging Face,
https://huggingface.co/datasets/futurehouse/lab-bench
Categories used: LitQA2 (199), ProtocolQA (108), DbQA (520), CloningScenarios (33).
SeqQA and the multimodal sets are left out on purpose, since SeqQA options are generated
programmatically and are not a test of human-written distractors.

Run: python3 script.py          (about 20 seconds, no GPU, no model API, no network
                                 after the first run)
     LABBENCH_DIR=/path/to/cache python3 script.py   to reuse an existing download

Result: see result.txt. The headline is the first line.

Leakage guard: every fold holds out whole groups. The group is the source paper DOI for
LitQA2, the protocol text for ProtocolQA, the subtask for DbQA (so each DbQA subtask is
entirely unseen during training), and the plasmid for CloningScenarios.

Honest limits
- This measures an artifact in the options, not the difficulty of the questions. A model
  that reads the question is doing something different and probably better.
- ProtocolQA has 108 public questions and 41 protocol groups, so the 92 percent figure on
  the longest-answer subset rests on 38 questions.
- CloningScenarios comes out below chance. With 33 questions and 9 groups that result is
  not evidence of anything either way, and I report it rather than drop it.
- The public release is 80 percent of each category. The private half may be built
  differently, and I cannot see it.
- Surface features are a weak learner by design. A stronger options-only model would
  likely find more, so these numbers are a lower bound on the artifact.
