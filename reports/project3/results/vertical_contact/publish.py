"""Publish the 16 matched trials and forecast samples from the last control ticks."""
import argparse
import csv
import json
from pathlib import Path


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(source, output):
    endpoints, samples = [], []
    for case in ('nominal', 'asds_ref', 'navigation_bias', 'gravity_high'):
        for law in ('zemzev', 'pdg'):
            for mode in ('observe', 'predict'):
                stem = f'{case}_{law}_{mode}'
                endpoint = json.loads((source/(stem+'.json')).read_text())
                if not endpoint['entry_verified'] or endpoint['rcs'] != 'unlimited':
                    raise ValueError('Unmatched trial: ' + stem)
                endpoints.append(endpoint)
                with (source/(stem+'_trace.csv')).open() as stream:
                    trace = list(csv.DictReader(stream))
                for lead in (1., .5, .2, .05):
                    # Select the last control tick at or before the requested
                    # lead, allowing one 50 Hz sample period for alignment.
                    row = next((r for r in reversed(trace)
                                if lead-1e-8 <= float(r['actual_time_to_contact_s']) <= lead+.02000001), None)
                    if row is None:
                        raise ValueError(f'Missing observed tick {stem} at {lead} s')
                    data = dict(row, requested_lead_s=lead)
                    if not row['sink_m_s']:
                        status = 'no_crossing_under_held_command'
                    elif float(row['forecast_dt_s']) == 0.:
                        status = 'estimated_pad_already_at_surface'
                    else:
                        status = 'future_crossing'
                    data['forecast_status'] = status
                    samples.append(data)
    output.mkdir(parents=True, exist_ok=True)
    write(output/'flights.csv', endpoints)
    write(output/'predictions.csv', samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    publish(args.source, args.output)
