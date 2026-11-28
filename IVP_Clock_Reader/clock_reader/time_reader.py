from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from .hand_detection import HandCandidate, angle_diff_deg, detect_hands
from .evaluation import time_minutes, time_error, tolerance_score, summarize

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
FALLBACK_TIME = '12:00'

@dataclass
class TimeReading:
    hour: int                         
    minute: int                       
    hour_hand: HandCandidate | None
    minute_hand: HandCandidate | None
    cost: float                       

    def text(self) -> str:
        return f'{self.hour or 12:02d}:{self.minute:02d}'


def angles_to_time(hour_angle: float, minute_angle: float) -> tuple[int, int, float]:
    minute = round(minute_angle / 6) % 60                 
    hour = round((hour_angle - 0.5 * minute) / 30) % 12   
    error = angle_diff_deg(hour_angle, 30 * hour + 0.5 * minute)
    return hour, minute, error


def choose_hands(cands: list[HandCandidate]) -> TimeReading | None:
    top = cands[:8]
    if not top:
        return None
    best = None
    strongest = max(c.score for c in top)
    for i, hour_hand in enumerate(top):
        for j, minute_hand in enumerate(top):
            hour, minute, residual = angles_to_time(hour_hand.angle_deg, minute_hand.angle_deg)
            cost = residual * .45
            cost += 13 * (2 - (hour_hand.score + minute_hand.score) / max(strongest, .001))
            cost += 38 * max(0, hour_hand.length - minute_hand.length + .015)
            cost += 5 * max(0, .38 - hour_hand.length) + 5 * max(0, .58 - minute_hand.length)
            if i == j:
                cost += 10
            else:
                cost += 10 * max(0, (minute_hand.thickness_px - hour_hand.thickness_px) / 8)
                if hour_hand.colour is not None and minute_hand.colour is not None:
                    chroma = sum((a-b)**2 for a,b in zip(hour_hand.colour[1:], minute_hand.colour[1:]))**.5
                    cost += min(8, chroma * .17)
            # A very narrow third hand is usually the seconds hand.
            if len(top) >= 3:
                widest = max(c.thickness_px for c in top[:4])
                for c in (hour_hand, minute_hand):
                    if c.thickness_px < .55 * widest and c.length > .65:
                        cost += 3
            if best is None or cost < best.cost:
                best = TimeReading(hour, minute, hour_hand, minute_hand, cost)
    return best


def read_time(hand_candidates: list[HandCandidate]) -> str:
    reading = choose_hands(hand_candidates)
    return FALLBACK_TIME if reading is None else reading.text()


def read_image_time(path: str | Path, debug_path: str | Path | None = None,
                    verbose: bool = False) -> str:
    from .analysis import analyze_image
    result = analyze_image(path)
    if debug_path is not None:
        import cv2
        cv2.imwrite(str(debug_path), result.hand_overlay())
    if verbose:
        print(result.status, f'{result.elapsed_ms:.1f} ms')
    return result.prediction


def parse_time(text: str) -> int:
    return time_minutes(text)


def time_error_minutes(predicted: str, actual: str) -> int:
    return time_error(predicted, actual)


def find_image(folder: Path, image_id: str) -> Path | None:
    options = [folder / image_id] + [folder / f'{image_id}{ext}' for ext in IMAGE_EXTENSIONS]
    match = next((p for p in options if p.is_file()), None)
    if match is not None:
        return match
    return next((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem.casefold() == Path(image_id).stem.casefold()), None)


def load_labels(csv_path: Path) -> list[tuple[str, str]]:
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    columns = list(rows[0].keys())
    id_col = columns[0]
    lower = {c.lower(): c for c in columns}
    time_col = next((c for c in columns[1:] if 'time' in c.lower()), None)
    if time_col is None and 'hour' in lower and 'minute' in lower:
        return [(r[id_col], f'{int(r[lower["hour"]])}:{int(r[lower["minute"]]):02d}') for r in rows]
    time_col = time_col or columns[1]
    return [(r[id_col], r[time_col]) for r in rows]


def evaluate(image_dir: Path, labels_csv: Path, debug_dir: Path | None = None,
             out_csv: Path | None = None) -> None:
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    errors, rows = [], []
    for image_id, actual in load_labels(labels_csv):
        path = find_image(image_dir, image_id)
        if path is None:
            print(f'  missing image: {image_id}')
            continue
        debug = debug_dir / f'{path.stem}_hands.png' if debug_dir is not None else None
        predicted = read_image_time(path, debug)
        error = time_error_minutes(predicted, actual)
        errors.append(error)
        rows.append((image_id, actual, predicted, error, tolerance_score(error)))
        if error > 0:
            print(f'  {image_id}: predicted {predicted}, actual {actual} ({error} min off)')

    n = len(errors)
    if n == 0:
        print('No images evaluated.')
        return
    print(f'\n{n} images')
    print(f'  exact:         {sum(e == 0 for e in errors) / n:6.1%}')
    print(f'  within 2 min:  {sum(e <= 2 for e in errors) / n:6.1%}')
    print(f'  within 10 min: {sum(e <= 10 for e in errors) / n:6.1%}')
    print(f'  within 30 min: {sum(e <= 30 for e in errors) / n:6.1%}')
    print(f'  tolerance score: {summarize(errors)["score"]:6.1%}')
    print(f'  mean error:    {sum(errors) / n:6.1f} min')

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'actual', 'predicted', 'error_min', 'score'])
            writer.writerows(rows)
        print(f'Predictions saved to: {out_csv.resolve()}')


def make_submission(image_dir: Path, out_csv: Path, sample_csv: Path | None = None) -> None:
    from .dataset import load_ids, image_paths, write_submission
    ids = load_ids(sample_csv) if sample_csv is not None else sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    paths = image_paths(image_dir, ids)
    predictions = []
    for k, (image_id, path) in enumerate(zip(ids, paths), 1):
        predictions.append((image_id, read_image_time(path)))
        if k % 10 == 0:
            print(f'{k}/{len(ids)} done')
    write_submission(out_csv, predictions)
    print(f'Submission saved to: {out_csv.resolve()}')



# just to run from the terminal
def main() -> None:
    parser = argparse.ArgumentParser(description='Read the time from analogue clock images (Part 3).')
    sub = parser.add_subparsers(dest='command', required=True)

    p_read = sub.add_parser('read', help='Print the time for one or more images')
    p_read.add_argument('images', type=Path, nargs='+', help='Clock image files')
    p_read.add_argument('--verbose', action='store_true', help='Also print the hand candidates')

    p_eval = sub.add_parser('evaluate', help='Compare predictions with the training labels')
    p_eval.add_argument('images', type=Path, help='Folder with the training images')
    p_eval.add_argument('labels', type=Path, help='CSV with the correct times')
    p_eval.add_argument('--debug', type=Path, help='Folder for hand debug images')
    p_eval.add_argument('--out', type=Path, help='CSV with every prediction and its error')

    p_sub = sub.add_parser('submit', help='Write the Kaggle submission CSV')
    p_sub.add_argument('images', type=Path, help='Folder with the test images')
    p_sub.add_argument('--sample', type=Path, help="Kaggle's sample submission CSV (ids + header)")
    p_sub.add_argument('--out', type=Path, default=Path('submissions/submission.csv'))

    import cv2
    cv2.setNumThreads(1)
    args = parser.parse_args()
    if args.command == 'read':
        for path in args.images:
            print(f'{path.name}: {read_image_time(path, verbose=args.verbose)}')
    elif args.command == 'evaluate':
        evaluate(args.images, args.labels, args.debug, args.out)
    else:
        make_submission(args.images, args.out, args.sample)


if __name__ == '__main__':
    main()