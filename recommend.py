"""Recommend actual sourced offers using the model selected on validation."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from campusmatch import recommend
ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',type=Path,default=ROOT/'data/example_profile.json')
    parser.add_argument('--limit',type=int,default=5);args=parser.parse_args()
    payload=json.loads(args.profile.read_text())
    bundle=joblib.load(ROOT/'models/campusmatch.joblib')
    rows=recommend(bundle,payload['profile'],payload.get('requirements',{}),pd.read_csv(ROOT/'data/listings.csv'),args.limit)
    if not rows:
        print('No offers satisfy these source-verifiable requirements. Change a requirement explicitly to broaden the search.')
        return
    for rank,row in enumerate(rows,1):
        print(f"{rank}. {row['address']} ({row['company']})")
        print(f"   {row['bedrooms']} bedrooms / {row['bathrooms']} bathrooms; {row['floorplan_name']}")
        print(f"   Known rent/fees plus reserve: ${row['known_cost_plus_reserve']:.2f} per person/month")
        print(f"   {row['source_url']}")
    print('Prices are snapshots and lower bounds. Verify availability, full charges and unconfirmed preferences.')


if __name__=='__main__':main()
