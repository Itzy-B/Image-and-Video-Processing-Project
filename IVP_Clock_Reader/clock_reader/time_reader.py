from __future__ import annotations

import argparse
import contextlib
import csv
import io
from dataclasses import dataclass
from pathlib import Path

from .hand_detection import HandCandidate, angle_diff_deg, detect_hands
from .preprocessing import prepare_clock_from_path

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
FALLBACK_TIME = '12:00'      # need to change possibly

LENGTH_WEIGHT = 100.0        
RANK_WEIGHT = 3.0            
OVERLAP_PENALTY = 6.0        
TOP_K = 4                    


@dataclass
class TimeReading:
    hour: int                         
    minute: int                       
    hour_hand: HandCandidate | None
    minute_hand: HandCandidate | None
    cost: float                       

    def text(self) -> str:
        return f'{self.hour or 12:02d}:{self.minute:02d}'


def remove_second_hand(cands: list[HandCandidate]) -> list[HandCandidate]:
    if len(cands) < 3:
        return cands
    thinnest = min(cands, key=lambda c: c.thickness_px)
    others = [c for c in cands if c is not thinnest]
    much_thinner = thinnest.thickness_px < 0.5 * min(c.thickness_px for c in others)
    longest = thinnest.length >= max(c.length for c in others) - 0.05
    return others if much_thinner and longest else cands


def angles_to_time(hour_angle: float, minute_angle: float) -> tuple[int, int, float]:
    minute = round(minute_angle / 6) % 60                 
    hour = round((hour_angle - 0.5 * minute) / 30) % 12   
    error = angle_diff_deg(hour_angle, 30 * hour + 0.5 * minute)
    return hour, minute, error


def choose_hands(cands: list[HandCandidate]) -> TimeReading | None:
    top = remove_second_hand(cands[:TOP_K])
    best = None
    for i, hour_hand in enumerate(top):
        for j, minute_hand in enumerate(top):
            hour, minute, cost = angles_to_time(hour_hand.angle_deg, minute_hand.angle_deg)
            if i == j:
                cost += OVERLAP_PENALTY                   
                cost += RANK_WEIGHT * i
            else:
                cost += RANK_WEIGHT * (i + j - 1)         
            cost += LENGTH_WEIGHT * max(0.0, hour_hand.length - minute_hand.length)
            if best is None or cost < best.cost:
                best = TimeReading(hour, minute, hour_hand, minute_hand, cost)
    return best


def read_time(hand_candidates: list[HandCandidate]) -> str:
    reading = choose_hands(hand_candidates)
    return FALLBACK_TIME if reading is None else reading.text() # possiby remove


def read_image_time(path: str | Path, debug_path: str | Path | None = None,
                    verbose: bool = False) -> str:
    try:
        clock = prepare_clock_from_path(path)
        quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with quiet:  
            candidates = detect_hands(clock, debug_path=debug_path)
        return read_time(candidates)
    except Exception as error:  # possibly change
        print(f'  WARNING: {Path(path).name}: {error}')
        return FALLBACK_TIME


def parse_time(text: str) -> int:
    """'3:07', '03:07' or '15:07:00' -> minutes after 12 o'clock (0 to 719)."""
    hour, minute = (int(part) for part in text.strip().split(':')[:2])
    return (hour % 12) * 60 + minute


def time_error_minutes(predicted: str, actual: str) -> int:
    d = abs(parse_time(predicted) - parse_time(actual))
    return min(d, 720 - d)  


def find_image(folder: Path, image_id: str) -> Path | None:
    """Kaggle ids may or may not include the file extension."""
    options = [folder / image_id] + [folder / f'{image_id}{ext}' for ext in IMAGE_EXTENSIONS]
    return next((p for p in options if p.is_file()), None)


def load_labels(csv_path: Path) -> list[tuple[str, str]]:
    """Read (image id, 'h:mm') pairs. The first column is the id. The time comes from a column
    with 'time' in its name, or from 'hour' + 'minute' columns, or else the second column."""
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
        rows.append((image_id, actual, predicted, error))
        if error > 0:
            print(f'  {image_id}: predicted {predicted}, actual {actual} ({error} min off)')

    n = len(errors)
    if n == 0:
        print('No images evaluated.')
        return
    print(f'\n{n} images')
    print(f'  exact:         {sum(e == 0 for e in errors) / n:6.1%}')
    print(f'  within 5 min:  {sum(e <= 5 for e in errors) / n:6.1%}')
    print(f'  mean error:    {sum(errors) / n:6.1f} min')

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'actual', 'predicted', 'error_min'])
            writer.writerows(rows)
        print(f'Predictions saved to: {out_csv.resolve()}')


def make_submission(image_dir: Path, out_csv: Path, sample_csv: Path | None = None) -> None:
    if sample_csv is not None: 
        with open(sample_csv, newline='', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            header = next(reader)[:2]
            ids = [row[0] for row in reader if row]
    else:
        header = ['id', 'time']
        ids = sorted(p.stem for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    missing = 0
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k, image_id in enumerate(ids, 1):
            path = find_image(image_dir, image_id)
            if path is None:
                missing += 1
                predicted = FALLBACK_TIME
            else:
                predicted = read_image_time(path)
            writer.writerow([image_id, predicted])
            if k % 50 == 0:
                print(f'  {k}/{len(ids)} done')
    if missing:
        print(f'WARNING: {missing} images not found; wrote {FALLBACK_TIME} for them.')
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