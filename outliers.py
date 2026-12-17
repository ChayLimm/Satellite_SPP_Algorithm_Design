"""Run python3 outliers.py from the project folder to compare walk solutions."""
import csv
import math
from statistics import median

from spp_map import NAV_FILE, OBS_FILE, ecef_to_llh, prepare, read_nav, read_obs, spp

RESIDUAL_LIMIT = 20.0
HEIGHT_LIMIT = 50.0  # metres from the walk median, assuming fairly level terrain


def satellite_weights(sats, xyz, signals):
    lat, lon, _ = ecef_to_llh(*xyz)
    lat, lon = math.radians(lat), math.radians(lon)
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    weights = {}
    for name, sat in sats.items():
        delta = [sat[i] - xyz[i] for i in range(3)]
        sin_el = sum(a * b for a, b in zip(delta, up)) / math.hypot(*delta)
        # Heuristic floors keep weak measurements from receiving zero weight.
        strength = min(1.0, max(0.1, 10 ** ((signals.get(name, 40) - 40) / 20)))
        weights[name] = max(0.2, sin_el) ** 2 * strength
    return weights


def correct(sats, initial, signals):
    used = sats.copy()
    removed = []
    sol = initial
    while sol and len(used) >= 5:
        weights = satellite_weights(used, sol[:3], signals)
        sol = spp(used, weights=weights)
        if sol is None:
            break
        residuals = sol[-1]
        worst = max(residuals, key=lambda s: abs(residuals[s]))
        if abs(residuals[worst]) <= RESIDUAL_LIMIT:
            return sol, removed, 'valid'
        if len(used) == 5:
            return None, removed, 'high residual'
        removed.append(worst)
        del used[worst]
    return None, removed, 'too few satellites' if len(used) < 5 else 'solve failed'


def horizontal_distance(previous, current):
    lat, lon, _ = ecef_to_llh(*previous)
    lat, lon = math.radians(lat), math.radians(lon)
    dx, dy, dz = (b - a for a, b in zip(previous, current))
    east = -math.sin(lon) * dx + math.cos(lon) * dy
    north = dz * math.cos(lat) - math.sin(lat) * (dx * math.cos(lon) + dy * math.sin(lon))
    return math.hypot(east, north)


def main():
    signals = {}
    eph = read_nav(NAV_FILE)
    rows = []
    for name, t, obs in read_obs(OBS_FILE, signals):
        sats = prepare(eph, t, obs)
        raw = spp(sats)
        sol, removed, status = correct(sats, raw, signals.get(t, {}))
        rows.append((name, set(sats), raw, sol, removed, status))

    heights = [ecef_to_llh(*sol[:3])[2] for _, _, _, sol, _, _ in rows if sol]
    if not heights:
        raise ValueError('No solutions passed the residual check')
    reference = median(heights)
    print(f'Median ellipsoid height {reference:.1f} m')
    previous = None
    counts = {True: [], False: []}
    with open('spp_corrected_results.csv', 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['gps_time', 'status', 'lat', 'lon', 'height_m', 'removed',
                      'satellites_changed', 'raw_step_m', 'corrected_step_m'])
        for name, ids, raw, sol, removed, status in rows:
            if sol:
                lat, lon, height = ecef_to_llh(*sol[:3])
                if not abs(height - reference) <= HEIGHT_LIMIT:
                    status = 'invalid height'
                    sol = None
            changed = before = after = ''
            if previous:
                old_ids, old_raw, old_sol = previous
                changed = ids != old_ids
                if raw and old_raw:
                    before = horizontal_distance(old_raw[:3], raw[:3])
                if sol and old_sol:
                    after = horizontal_distance(old_sol[:3], sol[:3])
                    counts[changed].append((before, after))
            coords = (lat, lon, height) if sol else ('', '', '')
            out.writerow([name, status, *coords, ' '.join(removed), changed, before, after])
            previous = ids, raw, sol

    for changed, pairs in counts.items():
        print('Changed' if changed else 'Unchanged', len(pairs), 'valid pairs')
        if pairs:
            for label, steps in zip(('Raw', 'Corrected'), zip(*pairs)):
                print(f'  {label} jumps > 10 m: {sum(d > 10 for d in steps)/len(pairs):.2%}')


if __name__ == '__main__':
    main()
