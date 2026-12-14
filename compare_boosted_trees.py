"""Compare gradient boosted trees with the frozen CampusMatch methods."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score


def compare(project, output):
    sys.path.insert(0, str(project))
    from campusmatch import fit_preprocessing
    from train import matrix, predict, ranking_results

    output.mkdir(parents=True, exist_ok=True)
    originals = [project / name for name in (
        'models/campusmatch.joblib', 'results/selection.json',
        'results/test_results.csv', 'results/test_predictions.csv',
    )]
    original_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in originals}
    profiles = pd.read_csv(project / 'data/student_profiles.csv')
    offers = pd.read_csv(project / 'data/listings.csv')
    pairs = pd.read_csv(project / 'data/comparison_responses.csv')
    seed = json.loads((project / 'protocol.json').read_text())['seed']
    preprocessing = fit_preprocessing(offers)
    x_train, y_train, _ = matrix(pairs[pairs.split.eq('train')], profiles, offers, preprocessing)
    x_val, y_val, _ = matrix(pairs[pairs.split.eq('val')], profiles, offers, preprocessing)
    x_mirrored = np.concatenate([x_train, -x_train])
    y_mirrored = np.concatenate([y_train, 1 - y_train])

    grid = []
    best = None
    best_settings = None
    # In a validation tie, prefer shallower and then fewer trees.
    for depth in [1, 2, 3]:
        for trees in [100, 200]:
            settings = dict(max_depth=depth, n_estimators=trees, learning_rate=0.05, min_samples_leaf=10)
            candidate = GradientBoostingClassifier(**settings, random_state=seed)
            candidate.fit(x_mirrored, y_mirrored)
            score = float(accuracy_score(y_val, predict(candidate, x_val) >= 0.5))
            entry = dict(**settings, validation_accuracy=score)
            grid.append(entry)
            if best_settings is None or score > best_settings['validation_accuracy']:
                best, best_settings = candidate, entry

    pd.DataFrame(grid).to_csv(output / 'boosted_validation.csv', index=False)
    (output / 'boosted_settings.json').write_text(json.dumps({
        'selected_on': 'validation accuracy', 'settings': best_settings, 'random_seed': seed,
        'train_binary_pairs': len(y_train), 'validation_binary_pairs': len(y_val),
        'scope': 'Exploratory follow-up on the previously reported, simulated-response test split',
    }, indent=2) + '\n')

    # Only the validation-selected candidate is evaluated on the test split.
    test_pairs = pairs[pairs.split.eq('test')]
    test_profiles = profiles[profiles.split.eq('test')]
    x_test, y_test, _ = matrix(test_pairs, profiles, offers, preprocessing)
    probabilities = predict(best, x_test)
    np.testing.assert_allclose(probabilities + predict(best, -x_test), 1.0, atol=1e-12)
    correct = (probabilities >= 0.5) == y_test
    slates = pd.read_csv(project / 'data/ranking_responses.csv')
    ranking = pd.DataFrame(ranking_results('boosted', best, test_profiles, offers, slates, preprocessing))
    assert len(y_train) == 1190 and len(y_val) == 258 and len(y_test) == 264 and len(ranking) == 23
    ranking.to_csv(output / 'boosted_test_rankings.csv', index=False)

    predictions = test_pairs[test_pairs.label_a.notna()][['student_id', 'comparison_id', 'choice']].copy()
    predictions['probability_a'] = probabilities
    predictions['correct'] = correct
    predictions.to_csv(output / 'boosted_test_predictions.csv', index=False)
    original = pd.read_csv(project / 'results/test_results.csv').drop(columns='selected_for_app')
    new_row = dict(model='boosted', method='Gradient boosted trees',
                   validation_accuracy=best_settings['validation_accuracy'], test_accuracy=float(correct.mean()),
                   correct=int(correct.sum()), test_binary_comparisons=len(y_test), ndcg_at_5=float(ranking.ndcg_at_5.mean()))
    comparison = pd.concat([original, pd.DataFrame([new_row])], ignore_index=True)
    comparison.to_csv(output / 'model_comparison.csv', index=False)

    # A paired, profile-level interval keeps the repeated choices together.
    baseline = pd.read_csv(project / 'results/test_predictions.csv').query('model == "logistic"')
    joined = predictions.merge(baseline[['student_id', 'comparison_id', 'correct']],
                               on=['student_id', 'comparison_id'], validate='one_to_one', suffixes=('_boosted', '_logistic'))
    assert len(joined) == len(y_test)
    joined['difference'] = joined.correct_boosted.astype(int) - joined.correct_logistic.astype(int)
    grouped = joined.groupby('student_id').difference.agg(['sum', 'size'])
    rng = np.random.default_rng(441130)
    sampled = rng.integers(0, len(grouped), size=(20000, len(grouped)))
    resamples = grouped['sum'].to_numpy()[sampled].sum(axis=1) / grouped['size'].to_numpy()[sampled].sum(axis=1)
    lower, upper = np.quantile(resamples, [0.025, 0.975]) * 100
    difference = float(100 * joined.difference.mean())
    interval = dict(contrast='boosted minus logistic accuracy', difference_percentage_points=difference,
                    exploratory_95_percent_interval_percentage_points=[float(lower), float(upper)],
                    bootstrap_resamples=len(sampled), paired_test_profiles=len(grouped))
    (output / 'paired_accuracy_comparison.json').write_text(json.dumps(interval, indent=2) + '\n')

    for path, digest in original_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    print(comparison.to_string(index=False))
    print(json.dumps(interval, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True, help='Path to the extracted CampusMatch project')
    parser.add_argument('--output', type=Path, required=True, help='Folder for follow-up results')
    args = parser.parse_args()
    compare(args.project.resolve(), args.output.resolve())
