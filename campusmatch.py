"""Small, explicit feature and recommendation API for CampusMatch.

Only structured stated preferences and sourced listing facts enter prediction.
IDs, free text, response confidence, reasons and generated latent weights do not.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

PRIORITIES = ['cost', 'walk', 'privacy', 'roommates', 'space', 'furnished', 'laundry', 'gym']
AMENITIES = {'furnished': 'furnished', 'laundry': 'in_unit_laundry', 'gym': 'gym',
             'parking': 'parking_available', 'pets': 'pets_allowed'}


def numeric(value, fallback=0.):
    """Treat an optional missing input as a documented neutral value."""
    try:
        result = float(value)
        return result if np.isfinite(result) else fallback
    except (TypeError, ValueError):
        return fallback


def fit_preprocessing(listings):
    """Fit imputations using training buildings only."""
    train = listings[listings.split.eq('train')]
    values = {'area_per_person': float((train.square_feet / train.assumed_occupants).median())}
    for target in ['engineering', 'main', 'south']:
        values['walk_' + target] = float(train['estimated_walk_' + target].median())
    return values


def facts(profile, item, preprocessing):
    occupants = max(1, numeric(item['bedrooms']))
    target = profile.get('campus_target', 'main')
    rent = numeric(item['derived_rent_per_person_usd'])
    fee = numeric(item.get('quoted_recurring_fee_per_person_usd'))
    reserve = numeric(profile.get('additional_monthly_allowance'))
    area = numeric(item.get('square_feet'), np.nan)
    walk = numeric(item.get('estimated_walk_' + target), preprocessing['walk_' + target])
    result = dict(cost=rent + fee + reserve, rent=rent, fee=fee, walk=walk,
                  occupants=occupants, bedrooms=numeric(item['bedrooms']),
                  bathroom_ratio=min(1., numeric(item['bathrooms']) / occupants),
                  people_per_bathroom=occupants / max(.25, numeric(item['bathrooms'])),
                  area_per_person=area / occupants if np.isfinite(area) else preprocessing['area_per_person'],
                  area_observed=np.isfinite(area),walk_observed=np.isfinite(numeric(item.get('estimated_walk_' + target),np.nan)))
    for key, column in AMENITIES.items():
        result[key] = numeric(item.get(column), .5)
    return result


def utility_features(profile, item, preprocessing):
    """Feature values for one student and one apartment (same order everywhere)."""
    a = facts(profile, item, preprocessing)
    weights = {key: numeric(profile.get('priority_' + key), 3) / 5 for key in PRIORITIES}
    budget = max(1, numeric(profile.get('budget'), 1000))
    preferred_walk = max(1, numeric(profile.get('preferred_walk'), 15))
    ratio = a['cost'] / budget
    base = {
        'relative_cost': -ratio,
        'over_budget': -max(ratio - 1, 0),
        'walk': -a['walk'] / 20,
        'over_preferred_walk': -max(a['walk'] / preferred_walk - 1, 0),
        'bedroom_match': -abs(a['bedrooms'] - numeric(profile.get('desired_bedrooms'), 2)) / 3,
        'bathroom_ratio': a['bathroom_ratio'],
        'space': np.log1p(a['area_per_person'] / 250),
        'furnished': a['furnished'], 'laundry': a['laundry'], 'gym': a['gym'],
        'parking_for_car': a['parking'] * numeric(profile.get('has_car')),
        'pets_for_owner': a['pets'] * numeric(profile.get('has_pet')),
    }
    links = {'relative_cost': 'cost', 'over_budget': 'cost', 'walk': 'walk',
             'over_preferred_walk': 'walk', 'bedroom_match': 'roommates',
             'bathroom_ratio': 'privacy', 'space': 'space', 'furnished': 'furnished',
             'laundry': 'laundry', 'gym': 'gym'}
    features = dict(base)
    for name, priority in links.items():
        features[name + '_x_priority'] = base[name] * weights[priority]
    features['weekly_walk'] = -a['walk'] / 20 * numeric(profile.get('walk_days')) / 5
    target = profile.get('secondary_target')
    second = numeric(item.get('estimated_walk_' + str(target)), np.nan)
    features['secondary_walk'] = -second / 20 * numeric(profile.get('secondary_walk_days')) / 5 if np.isfinite(second) else 0.
    desired_space = numeric(profile.get('preferred_area_per_person'), a['area_per_person'])
    features['home_space_shortfall'] = -max(desired_space - a['area_per_person'], 0) / 300 * numeric(profile.get('home_days')) / 7 if a['area_observed'] else 0.
    features['bathroom_sharing_excess'] = -max(a['people_per_bathroom'] - numeric(profile.get('max_people_per_bathroom'), a['people_per_bathroom']), 0) * weights['privacy']
    features['roommate_excess'] = -max(a['occupants'] - 1 - numeric(profile.get('max_roommates'), a['occupants']), 0) * weights['roommates']
    certainty = numeric(profile.get('priority_price_certainty')) / 5
    features['from_price_penalty'] = -float(item.get('price_kind') in ['from', 'range']) * certainty
    features['unquoted_fee_penalty'] = -float(pd.isna(item.get('quoted_recurring_fee_per_person_usd'))) * certainty
    features['parking_priority'] = a['parking'] * numeric(profile.get('has_car')) * numeric(profile.get('priority_parking')) / 5
    features['pet_priority'] = a['pets'] * numeric(profile.get('has_pet')) * numeric(profile.get('priority_pets')) / 5
    direction = {'furnished': 1, 'unfurnished': -1}.get(profile.get('furnishing_preference'), 0)
    features['furnishing_match'] = a['furnished'] * direction
    return features


def pair_features(profile, apartment_a, apartment_b, preprocessing):
    left = utility_features(profile, apartment_a, preprocessing)
    right = utility_features(profile, apartment_b, preprocessing)
    return np.array([left[key] - right[key] for key in left], dtype=float)


def manual_utility(profile, item, preprocessing):
    """An unfitted preference-weighted reference, including budget thresholds."""
    f = utility_features(profile, item, preprocessing)
    coefficients = {'relative_cost_x_priority': 2., 'over_budget_x_priority': 3.,
                    'walk_x_priority': 1.1, 'over_preferred_walk_x_priority': .6,
                    'bedroom_match_x_priority': 1., 'bathroom_ratio_x_priority': .7,
                    'space_x_priority': .45, 'furnished_x_priority': .4,
                    'laundry_x_priority': .55, 'gym_x_priority': .25,
                    'parking_for_car': .35, 'pets_for_owner': .6}
    return sum(value * f[key] for key, value in coefficients.items())


def pair_probability(name, model, profile, apartment_a, apartment_b, preprocessing):
    if name == 'rules':
        return float(expit(manual_utility(profile, apartment_a, preprocessing) - manual_utility(profile, apartment_b, preprocessing)))
    difference = pair_features(profile, apartment_a, apartment_b, preprocessing)[None, :]
    forward = model.predict_proba(difference)[0, 1]
    reverse = model.predict_proba(-difference)[0, 1]
    return float((forward + 1 - reverse) / 2)


def rank_offers(name, model, profile, listings, preprocessing):
    """Average predicted pairwise wins; stable tie handling gives one ranking."""
    rows = listings.to_dict('records') if isinstance(listings, pd.DataFrame) else listings
    n = len(rows)
    if n == 0:
        return []
    if name == 'rules':
        scores = [manual_utility(profile, item, preprocessing) for item in rows]
    else:
        matrix = np.array([list(utility_features(profile, item, preprocessing).values()) for item in rows])
        left, right = np.triu_indices(n, 1)
        difference = matrix[left] - matrix[right]
        scores = np.zeros(n)
        if len(difference):
            probability = (model.predict_proba(difference)[:, 1] + 1 - model.predict_proba(-difference)[:, 1]) / 2
            np.add.at(scores, left, probability); np.add.at(scores, right, 1 - probability)
            scores /= max(1, n - 1)
    for item, score in zip(rows, scores):
        item['recommendation_score'] = float(score)
        item['known_cost_plus_reserve'] = facts(profile, item, preprocessing)['cost']
    return sorted(rows, key=lambda item: (-item['recommendation_score'], item['known_cost_plus_reserve'], item['listing_id']))


def eligible_offers(listings, profile, requirements):
    """Hard filters require observed source facts, never imputed confirmations."""
    frame = listings.copy()
    occupants = np.maximum(1, frame.bedrooms)
    keep = pd.Series(True, index=frame.index)
    cost = frame.derived_rent_per_person_usd + frame.quoted_recurring_fee_per_person_usd.fillna(0) + numeric(requirements.get('additional_monthly_allowance'))
    limits = {'max_monthly_cost': cost, 'max_walk_minutes': frame['estimated_walk_' + profile['campus_target']]}
    for key, values in limits.items():
        if requirements.get(key) is not None:
            keep &= values.notna() & values.le(float(requirements[key]))
    if requirements.get('living_arrangement') == 'alone': keep &= frame.bedrooms.le(1)
    if requirements.get('living_arrangement') == 'shared': keep &= frame.bedrooms.ge(2)
    if requirements.get('exact_bedrooms') is not None: keep &= frame.bedrooms.eq(requirements['exact_bedrooms'])
    if requirements.get('max_shared_residents') is not None: keep &= occupants.le(requirements['max_shared_residents'])
    if requirements.get('min_bathroom_ratio') is not None: keep &= (frame.bathrooms / occupants).ge(requirements['min_bathroom_ratio'])
    if requirements.get('min_area_per_person') is not None: keep &= frame.square_feet.notna() & (frame.square_feet / occupants).ge(requirements['min_area_per_person'])
    for key, column in AMENITIES.items():
        if requirements.get('require_' + key): keep &= frame[column].eq(1)
    return frame[keep].copy()


def recommend(bundle, profile, requirements, listings, limit=5):
    profile = dict(profile, additional_monthly_allowance=numeric(requirements.get('additional_monthly_allowance')))
    options = eligible_offers(listings, profile, requirements)
    name = bundle['selected_model']
    return rank_offers(name, bundle['models'][name], profile, options, bundle['preprocessing'])[:limit]
