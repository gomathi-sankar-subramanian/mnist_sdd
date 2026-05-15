Commit all staged and unstaged changes in this MNIST SDD repo.

## Step 1 — gather context

Run these two commands and read their full output before writing anything:

```
!git status
```

```
!git diff HEAD
```

## Step 2 — write the commit message

Using only what you observed in Step 1, draft a commit message following these rules:

- **Subject line** (≤72 chars): imperative mood, no trailing period.  
  Prefer ML-specific verbs: *add*, *fix*, *update*, *refactor*, *remove*, *tune*.  
  Call out the primary component touched first, e.g.:  
  `data: add Normalize(0.1307, 0.3081) to build_transform`  
  `infer: derive transform from checkpoint instead of hardcoding`  
  `train: persist normalize stats in checkpoint payload`  
  `config: add data.normalize block`  
  `tests: add normalization regression test to test_data`

- **Body** (optional, blank line after subject): explain *why*, not *what*.  
  Mention train/val/test accuracy impact if results.md changed.  
  Keep lines ≤72 chars.

- **Never mention** Claude, AI, or this prompt in the message.

- **Never push** — stop after `git commit`.

## Step 3 — stage and commit

Only use these git bash commands. No other tools.

1. `git add` individual files by name (never `git add -A` or `git add .` — avoid accidentally staging `.env`, `runs/`, `data/`, or `gomathis.md`).  
2. Confirm nothing sensitive is staged: re-read `git status` before committing.  
3. Run `git commit -m "$(cat <<'EOF'\n<subject>\n\n<body>\nEOF\n)"` using a heredoc so multi-line messages are safe.  
4. Print the output of `git log --oneline -5` so the user can verify.

## Hard constraints

- Do **not** run `git push`, `git push --force`, or any remote operation.  
- Do **not** stage files matching: `runs/`, `data/`, `*.pt`, `gomathis.md`, `.venv/`, `__pycache__/`, `*.pyc`.  
- If `git status` shows nothing to commit, say so and stop.
