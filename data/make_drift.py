"""Build drift_window.csv from the Nov-Dec 2025 CFPB archive export, using the same filters as build_sample.py.
Usage: python3 -I make_drift.py EXPORT_CSV OUT_CSV
"""
import sys, re
import pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__file__))
from build_sample import DESKS, PII, MIN_CHARS, MAX_CHARS, SEED

def main(src, out):
    df = pd.read_csv(src, usecols=['Complaint ID', 'Date received', 'Product', 'Consumer complaint narrative'])
    n_rows = len(df)
    df = df[df['Consumer complaint narrative'].notna()].copy()
    df.columns = ['date_received', 'product', 'narrative', 'complaint_id']
    df['narrative'] = df['narrative'].str.strip()
    df = df[df['narrative'].str.len().between(MIN_CHARS, MAX_CHARS)]
    df = df[~df['narrative'].str.contains(PII)]
    df = df[~df.duplicated('narrative', keep='first')]
    df = df[df['product'].isin(DESKS)]
    df['desk'] = df['product'].map(DESKS)
    print('rows in export', n_rows, 'eligible', len(df))
    s = df.sample(n=2000, random_state=SEED)
    s[['complaint_id', 'date_received', 'product', 'desk', 'narrative']].to_csv(out, index=False)
    print(s['desk'].value_counts(normalize=True).round(3).to_dict())

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

# Test inputs and expected outcomes
# 1. Input: CCDB_Export_14_November_2025_through_December_2025.csv. Expected: drift_window.csv with 2,000 rows and the same five columns as halden_sample.csv.
# 2. Input: the August 2026 export. Expected: a ValueError, because only one narrative exists in that file.
