import csv
import re
from pathlib import Path

from .time_reader import find_image


def load_ids(path):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or 'ID' not in reader.fieldnames:
            raise ValueError('CSV must contain an ID column.')
        ids = [row['ID'] for row in reader]
    if not ids or any(not x for x in ids) or len(ids) != len(set(ids)):
        raise ValueError('CSV has empty or duplicate IDs.')
    return ids


def image_paths(folder, ids):
    paths = [find_image(Path(folder), name) for name in ids]
    missing = [name for name, path in zip(ids, paths) if path is None]
    if missing:
        raise ValueError(f'{len(missing)} images missing. First: {missing[0]}')
    return paths


def write_submission(path, predictions):
    rows = list(predictions)
    ids = [row[0] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError('Missing or duplicate IDs.')
    for image_id, prediction in rows:
        if not re.fullmatch(r'(0[1-9]|1[0-2]):[0-5][0-9]', prediction):
            raise ValueError(f'Invalid prediction for {image_id}: {prediction}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['ID', 'time'])
        writer.writerows(rows)
