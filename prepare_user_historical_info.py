#!/usr/bin/env python3
"""Build user_historical_info.csv (required by the evaluator; one row per date x stock).

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

The final model uses only the official info files, so this file carries the required date/name
skeleton plus one calendar column (day of week, known in advance). I did test outside data
(S&P 500 closes from FRED, i.e. the US session that ends at 01:30-02:30 IST, before the Indian
open): it did not improve the cross-validated results on the training dates, so it was left out
(see NOTES.md).
"""
import argparse
import csv
import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'weekday'])
        for d in dates:
            weekday = datetime.datetime.strptime(d, '%Y%m%d').weekday()
            for n in names:
                w.writerow([d, n, weekday])
    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
