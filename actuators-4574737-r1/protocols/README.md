# Protocols

| File | Content | SHA-256 |
|---|---|---|
| `tuning_opt-v1.0/opt_protocol_v1.0.json` | Tuning protocol opt-v1.0, applied to all families:<br>• search boxes;<br>• validity checks;<br>• objectives (Pareto fronts of peak commanded torque and log₁₀ RMS for e₀ = 0.1, 0.2, 0.3, 0.5 rad);<br>• the 3 s settling constraint;<br>• the search algorithm and seeds (10, 11);<br>• the data partition: training, model selection and reserved phases | `a7acab18…4cc4161c` |
| `holdout_6Bb-v1.0/holdout_protocol_6Bb_v1.0.json` | Holdout protocol holdout-6Bb-v1.0:<br>• the 20 phases and seeds 200–219;<br>• the designs and the representative set;<br>• the matched-level map frozen from model selection;<br>• the focused studies;<br>• metric definitions and reporting rules;<br>• the SHA-256 of every code file | `36084c2f…f950c65c` |
| `*/V1_SHA256.txt`, `*/HOLDOUT_SHA256.txt` | Hash records written when each protocol was frozen | — |

Both protocols were frozen before the runs they govern.
- `src/sim/run_holdout.py` refuses to run if any code file differs from the hash recorded in the holdout protocol.
- After the holdout, the protocol and code hashes were checked again (`data/frozen/v6bb_step6bb/final/frozen_verification.txt`).
