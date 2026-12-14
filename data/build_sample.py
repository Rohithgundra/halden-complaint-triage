"""Build the frozen Halden Credit sample from a CFPB archive export.

Usage:
  python3 -I build_sample.py EXPORT_CSV OUT_DIR

Reads the CFPB export CCDB_Export_5_September_2023_through_March_2024.csv, keeps rows that have a
narrative, drops rows with leftover personal identifiers or too-short narratives, maps the 11 CFPB
products to 8 routing desks, draws 20,000 rows at the natural desk mix with a fixed seed, and writes:
  halden_sample.csv   20,000 rows: complaint_id, date_received, product, desk, narrative
  eval_pool.csv       8 desks x 60 complaints each, disjoint from halden_sample.csv, for the per-learner eval-40
  build_report.json   counts at every filtering step
"""
import sys, re, json, os
import pandas as pd

SEED = 20261201
DESKS = {
    'Credit reporting or other personal consumer reports': 'Credit reporting',
    'Debt collection': 'Debt collection',
    'Credit card': 'Cards', 'Prepaid card': 'Cards',
    'Checking or savings account': 'Bank and transfers',
    'Money transfer, virtual currency, or money service': 'Bank and transfers',
    'Mortgage': 'Mortgage',
    'Student loan': 'Student loan',
    'Vehicle loan or lease': 'Vehicle loan',
    'Payday loan, title loan, personal loan, or advance loan': 'Other lending',
    'Debt or credit management': 'Other lending',
}
PII = re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+|\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b|\b\d{3}-\d{2}-\d{4}\b')
MIN_CHARS = 80
MAX_CHARS = 6000

def main(src, out):
    os.makedirs(out, exist_ok=True)
    rep = {}
    df = pd.read_csv(src, usecols=['Complaint ID', 'Date received', 'Product', 'Consumer complaint narrative'])
    rep['rows_in_export'] = len(df)
    df = df[df['Consumer complaint narrative'].notna()].copy()
    rep['with_narrative'] = len(df)
    df.columns = ['date_received', 'product', 'narrative', 'complaint_id']
    df['narrative'] = df['narrative'].str.strip()
    df = df[df['narrative'].str.len() >= MIN_CHARS]
    rep['after_min_length'] = len(df)
    df = df[df['narrative'].str.len() <= MAX_CHARS]
    rep['after_max_length'] = len(df)
    pii = df['narrative'].str.contains(PII)
    rep['dropped_pii_pattern'] = int(pii.sum())
    df = df[~pii]
    dup = df.duplicated('narrative', keep='first')
    rep['dropped_duplicate_text'] = int(dup.sum())
    df = df[~dup]
    unmapped = ~df['product'].isin(DESKS)
    rep['dropped_unmapped_product'] = int(unmapped.sum())
    df = df[~unmapped]
    df['desk'] = df['product'].map(DESKS)
    rep['eligible'] = len(df)
    rep['eligible_by_desk'] = df['desk'].value_counts().to_dict()
    # eval pool first: 60 per desk, so the main sample never overlaps it
    pool = df.groupby('desk', group_keys=False).sample(n=60, random_state=SEED)
    rest = df.drop(pool.index)
    sample = rest.sample(n=20000, random_state=SEED)
    rep['sample_by_desk'] = sample['desk'].value_counts().to_dict()
    cols = ['complaint_id', 'date_received', 'product', 'desk', 'narrative']
    sample[cols].to_csv(os.path.join(out, 'halden_sample.csv'), index=False)
    pool[cols].to_csv(os.path.join(out, 'eval_pool.csv'), index=False)
    json.dump(rep, open(os.path.join(out, 'build_report.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

# Test inputs and expected outcomes
# 1. Input: CCDB_Export_5_September_2023_through_March_2024.csv.
#    Expected: halden_sample.csv has 20,000 rows, eval_pool.csv has 480 rows (8 desks x 60), no complaint_id appears in both files.
# 2. Input: a CSV whose narrative column is empty (such as the August 2026 export).
#    Expected: the script stops with a ValueError from sampling, because no eligible rows remain.
# 3. Input: a row whose narrative contains "call me on 555-123-4567".
#    Expected: that row is counted in dropped_pii_pattern and never reaches either output file.
# 4. Input: a narrative with 40 characters.
#    Expected: dropped by the minimum length filter and not present in the outputs.
