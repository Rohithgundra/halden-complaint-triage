"""Draw a learner's personal eval-40 from eval_pool.csv: 5 complaints per desk, seeded by the learner ID.
Usage: python3 -I make_eval40.py EVAL_POOL_CSV LEARNER_ID OUT_CSV
"""
import sys, hashlib
import pandas as pd

def seed_from_id(learner_id):
    return int(hashlib.sha256(learner_id.strip().lower().encode()).hexdigest()[:8], 16)

def main(pool_csv, learner_id, out_csv):
    pool = pd.read_csv(pool_csv)
    seed = seed_from_id(learner_id)
    e = pool.groupby('desk', group_keys=False).sample(n=5, random_state=seed)
    e = e.sample(frac=1, random_state=seed).reset_index(drop=True)
    e.to_csv(out_csv, index=False)
    print(f'{len(e)} complaints written to {out_csv} for seed {seed}')

if __name__ == '__main__':
    main(*sys.argv[1:4])

# Test inputs and expected outcomes
# 1. Input: eval_pool.csv, learner ID "c4-017". Expected: 40 rows, exactly 5 per desk, identical output on every run.
# 2. Input: the same pool with learner ID " C4-017 " (extra spaces, capitals). Expected: the same 40 rows as test 1, because the ID is trimmed and lower-cased.
# 3. Input: the same pool with learner ID "c4-018". Expected: a different set of 40 rows from test 1, with some overlap possible.
# 4. Input: a pool with fewer than 5 rows for any desk. Expected: a ValueError from sampling.
