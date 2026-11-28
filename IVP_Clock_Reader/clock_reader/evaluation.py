

def time_minutes(text):
    parts = text.strip().split(':')
    if len(parts) not in (2, 3):
        raise ValueError('Enter a time as hh:mm')
    hour, minute = map(int, parts[:2])
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError('Invalid time')
    return hour % 12 * 60 + minute


def time_error(predicted, actual):
    difference = abs(time_minutes(predicted) - time_minutes(actual))
    return min(difference, 720 - difference)


def tolerance_score(error):
    if error <= 2:
        return 1.0
    if error <= 10:
        return .8
    if error <= 30:
        return .5
    return 0.0


def summarize(errors):
    n = len(errors)
    if not n:
        return None
    return {'count': n, 'exact': sum(e == 0 for e in errors),
            'within_2': sum(e <= 2 for e in errors),
            'within_10': sum(e <= 10 for e in errors),
            'within_30': sum(e <= 30 for e in errors),
            'over_30': sum(e > 30 for e in errors),
            'mean_error': sum(errors) / n,
            'score': sum(map(tolerance_score, errors)) / n}
