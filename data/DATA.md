# Data attribution

- `simpleqa-verified/` — SimpleQA-Verified benchmark questions (Haas, Yona,
  D'Antonio, Goldshtein, Das, 2025; arXiv:2509.07968; Google DeepMind),
  derived from SimpleQA (Wei et al., 2024, OpenAI). Redistributed here with
  the `gold_in_kb` knowledge-base coverage flags added by this project.
- `canary_question_ids.txt` — the 18 knowledge-gap canaries (questions whose
  answers are absent from the constructed corpus).
- `hard_set_question_ids.txt` — the 107-question validation hard set mined
  from pilot runs.

The 1,000-document knowledge-base corpus is web-sourced content; a download
script is provided in `scripts/kb-management/`.
