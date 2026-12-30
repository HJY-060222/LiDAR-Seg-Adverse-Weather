"""Reproduce published CADC operating points from aggregate sufficient statistics."""

import argparse
import csv
import json
from pathlib import Path


def combine(sparse_matrices):
    matrix = [[0] * 20 for _ in range(20)]
    for sparse in sparse_matrices:
        for actual, predicted, count in sparse:
            matrix[actual - 1][predicted - 1] += count
    return matrix


def average_precision(score_groups):
    """Non-interpolated AP from descending score-tie groups of class counts."""
    if score_groups is None:
        return None
    positives = sum(p for p, _ in score_groups)
    if not positives:
        return None
    true_so_far = total_so_far = 0
    area = 0.0
    for p, n in score_groups:
        true_so_far += p
        total_so_far += p + n
        area += p / positives * true_so_far / total_so_far
    return area


def metrics(sparse_matrices, score_groups=None):
    matrix = combine(sparse_matrices)
    support = [sum(row) for row in matrix]
    valid = sum(support[:19])
    assert valid and support[19], 'Both valid and invalid examples are required for the published cohorts'
    predicted = [sum(row[i] for row in matrix) for i in range(20)]
    hits = [matrix[i][i] for i in range(19)]
    union = [support[i] + predicted[i] - hits[i] for i in range(19)]
    iou = [h / u if u else 0.0 for h, u in zip(hits, union)]
    supported = [value for i, value in enumerate(iou) if support[i]]
    rejected_valid = sum(row[19] for row in matrix[:19])
    rejected_invalid = matrix[19][19]
    return {
        'n_valid': valid,
        'n_invalid': support[19],
        'rejected_valid': rejected_valid,
        'rejected_invalid': rejected_invalid,
        'valid_fi_rate': rejected_valid / valid,
        'invalid_suppression_rate': rejected_invalid / support[19],
        'invalid_ap': average_precision(score_groups),
        'fixed_19_miou_pct': 100 * sum(iou) / 19,
        'supported_miou_pct': 100 * sum(supported) / len(supported),
    }


def reproduce(benchmark):
    result = {}
    for cohort_key in ('archived_confirmation', 'development_lodo'):
        cohort = benchmark[cohort_key]
        result[cohort_key] = {
            key: metrics(arm['drive_matrices'].values(), arm.get('descending_score_groups'))
            for key, arm in cohort.items()
        }
        for score in result[cohort_key].values():
            score['gain_vs_none_pp'] = score['fixed_19_miou_pct'] - result[cohort_key]['none']['fixed_19_miou_pct']

    development = benchmark['development_lodo']
    results_by_omission = []
    for drive in development['none']['drive_matrices']:
        base = metrics(matrix for k, matrix in development['none']['drive_matrices'].items() if k != drive)
        row = {'omitted_drive': drive}
        for method in ('multiclass_linear', 'dsor', 'dsor_scan', 'margin', 'energy'):
            score = metrics(matrix for k, matrix in development[method]['drive_matrices'].items() if k != drive)
            row[method] = score['fixed_19_miou_pct'] - base['fixed_19_miou_pct']
        results_by_omission.append(row)
    result['omit_one_drive_no_refit'] = results_by_omission

    result['matched_fi_decomposition'] = {}
    original = result['development_lodo']['none']['fixed_19_miou_pct']
    for method, stages in benchmark['matched_fi_decomposition'].items():
        baseline = original
        steps = {}
        for key in ('invalid_only', 'plus_incorrect_valid', 'plus_correct_valid'):
            current = metrics(stages[key].values())['fixed_19_miou_pct']
            steps[key + '_change_pp'] = current - baseline
            baseline = current
        steps['total_change_pp'] = baseline - original
        result['matched_fi_decomposition'][method] = steps
    result['label_sensitivity'] = benchmark['label_sensitivity_published_summary']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('cadc_reproduced.json'))
    parser.add_argument('--csv', type=Path, help='Optional combined operating-point table')
    args = parser.parse_args()
    benchmark = json.loads(Path(__file__).with_name('cadc_aggregate_inputs.json').read_text(encoding='utf-8'))
    result = reproduce(benchmark)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.csv:
        rows = [{'cohort': cname, 'method': mname, **values}
                for cname in ('archived_confirmation', 'development_lodo')
                for mname, values in result[cname].items()]
        with args.csv.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
