# V4 Kaggle notebooks

Copies without outputs; the HF token is read from a Kaggle secret.

- `kaggle_v4_test.ipynb`: the test session, with its commit and pre-registration sha256 pinned.
- `kaggle_v4_train.ipynb`: the training **template**. `COMMIT` is a placeholder and `JOBS` was edited
  per session; the per-session copies run on Kaggle are not stored here. Recipe B settings, from each
  run's `result.json` and the session logs:

| session | JOBS | COMMIT |
|---|---|---|
| 1 | `0 1 2` | c0aa755 |
| 2 | `3` | 723c04b |
| 3 | `4` | 9db076b |
| 4 | `5` | 9db076b |
| 5 | `6` | 9db076b |

The inputs bundle and the balanced archive were built by other notebooks, not stored here.
