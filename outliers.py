"""Run .venv/bin/python outliers.py to calculate the walk and save eight PNGs."""
import csv
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import NamedTuple, Optional

from spp_map import (SYSTEMS, clock_group, ecef_to_llh, load_walk, prediction,
                     prepare, spp, system_counts, unknown_count, write_map)
from walk_data import Observation

RESIDUAL_LIMIT = 20.0
HEIGHT_LIMIT = 50.0  # metres from the walk median, assuming fairly level terrain
FIGURE_SIZE = (10, 8)  # inches
FIGURE_DIR = Path("outlier_figures")


class Epoch(NamedTuple):
    name: str
    ids: set
    raw: Optional[tuple]
    weighted: Optional[tuple]
    solution: Optional[tuple]
    removed: list
    status: str


class RangeDecision(NamedTuple):
    iteration: int
    decision: str
    residual: float
    measurement: Observation
    corrected: float
    first_rejection: Optional[float] = None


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


def correct(sats, initial, signals, audit=None, fits=None):
    used = sats.copy()
    removed = []
    sol = initial
    # Keep at least one redundant observation after fitting XYZ and the clocks.
    while sol and len(used) > unknown_count(used):
        weights = satellite_weights(used, sol[:3], signals)
        sol = spp(used, weights=weights)
        if sol is None:
            break
        if fits is not None:
            fits.append(sol)
        residuals = sol[-1]
        worst = max(residuals, key=lambda s: abs(residuals[s]))
        passed = abs(residuals[worst]) <= RESIDUAL_LIMIT
        if passed or len(used) == unknown_count(used) + 1:
            if audit is not None:
                for s, v in residuals.items():
                    audit[s] = (len(removed)+1, "retained" if passed else "failed fit", v)
            if passed:
                return sol, removed, 'valid'
            return None, removed, 'high residual'
        if audit is not None:
            audit[worst] = (len(removed)+1, "removed", residuals[worst])
        removed.append(worst)
        del used[worst]
    reason = 'too few satellites' if len(used) <= unknown_count(used) else 'solve failed'
    return None, removed, reason


def evaluate_epoch(name, t, obs, eph, delays):
    """Fit all eligible satellites, then give rejected satellites a second chance."""
    sats = prepare(eph, t, obs, delays)
    signals = {s: m.cn0 for s, m in obs.items() if m.cn0 is not None}
    raw = spp(sats)
    decisions, fits = {}, []
    sol, removed, status = correct(sats, raw, signals, decisions, fits)
    audit = {s: RangeDecision(i, decision, v, obs[s], sats[s][4])
             for s, (i, decision, v) in decisions.items()}
    row = Epoch(name, set(sats), raw, fits[0] if fits else None, sol, removed, status)
    if not sol or not removed:
        return row, audit

    # An earlier outlier may have distorted the initial fit. Test each code
    # against a passing solution that did not use that satellite at all.
    used = {s: sats[s] for s in sol[-1]}
    iteration = len(fits)
    for s in reversed(removed):
        group = clock_group(s)
        if group not in sol[3]:
            continue
        for measurement in (obs[s], *obs[s].alternates):
            sat = sats[s]
            if measurement is not obs[s]:
                sat = prepare(eph, t, {s: measurement}, delays).get(s)
                if sat is None:
                    continue
            predicted, _ = prediction(sat, sol[:3], sol[3][group])
            if abs(sat[4] - predicted) > RESIDUAL_LIMIT:
                continue
            trial = {**used, s: sat}
            signals[s] = measurement.cn0 if measurement.cn0 is not None else 40
            weights = satellite_weights(trial, sol[:3], signals)
            fit = spp(trial, weights=weights)
            if fit and max(map(abs, fit[-1].values())) <= RESIDUAL_LIMIT:
                iteration += 1
                used, sol = trial, fit
                audit[s] = RangeDecision(iteration, "retained", fit[-1][s], measurement,
                                         sat[4], audit[s].residual)
                break
    if iteration > len(fits):
        for s, v in sol[-1].items():
            audit[s] = audit[s]._replace(iteration=iteration, residual=v)
        row = row._replace(solution=sol, removed=[s for s in removed if s not in used])
    return row, audit


def horizontal_distance(previous, current):
    lat, lon, _ = ecef_to_llh(*previous)
    lat, lon = math.radians(lat), math.radians(lon)
    dx, dy, dz = (b - a for a, b in zip(previous, current))
    east = -math.sin(lon) * dx + math.cos(lon) * dy
    north = dz * math.cos(lat) - math.sin(lat) * (dx * math.cos(lon) + dy * math.sin(lon))
    return math.hypot(east, north)


def main():
    eph, epochs, delays = load_walk()
    rows = []
    tested = Counter()
    with open("spp_weighted_residuals.csv", "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["gps_time", "satellite", "code", "iteration", "decision",
                      "corrected_m", "predicted_m", "residual_m", "observed_m",
                      "initial_code", "first_rejection_m"])
        for name, t, obs in epochs:
            row, audit = evaluate_epoch(name, t, obs, eph, delays)
            tested.update(s[0] for s in audit)
            for s, d in audit.items():
                log.writerow([name, s, d.measurement.code, d.iteration, d.decision,
                              d.corrected, d.corrected - d.residual, d.residual,
                              d.measurement.range_m, obs[s].code, d.first_rejection])
            rows.append(row)

    heights = [ecef_to_llh(*row.solution[:3])[2] for row in rows if row.solution]
    if not heights:
        raise ValueError('No solutions passed the residual check')
    reference = median(heights)
    print(f'Median ellipsoid height {reference:.1f} m')
    previous = None
    points = []
    with open('spp_corrected_results.csv', 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['gps_time', 'status', 'lat', 'lon', 'height_m', 'removed',
                      'satellites_changed', 'raw_step_m', 'corrected_step_m',
                      'available', 'satellites', *SYSTEMS.values(), 'used_ids'])
        for index, row in enumerate(rows):
            name, ids, raw, _, sol, removed, status = row
            if sol:
                lat, lon, height = ecef_to_llh(*sol[:3])
                if not abs(height - reference) <= HEIGHT_LIMIT:
                    status = 'invalid height'
                    rows[index] = row._replace(status=status)
                    sol = None
            changed = before = after = ''
            if previous:
                old_ids, old_raw, old_sol = previous
                changed = ids != old_ids
                if raw and old_raw:
                    before = horizontal_distance(old_raw[:3], raw[:3])
                if sol and old_sol:
                    after = horizontal_distance(old_sol[:3], sol[:3])
            coords = (lat, lon, height) if sol else ('', '', '')
            used = sorted(sol[-1]) if sol else []
            counts = system_counts(used)
            out.writerow([name, status, *coords, ' '.join(removed), changed, before, after,
                          len(ids), len(used), *counts, ' '.join(used)])
            if sol:
                points.append((name, round(lat, 8), round(lon, 8), round(height, 2),
                               len(used), round(sol[4], 2), counts, ' '.join(removed)))
            previous = ids, raw, sol

    if points:
        print(f'{len(points):,} accepted epochs, median {median(p[4] for p in points):g} '
              f'satellites, maximum {max(p[4] for p in points)}')
        write_map(points, None, "spp_corrected_map.html")
    plot_results(rows, reference, tested)


def plot_results(rows, reference, tested, output=FIGURE_DIR):
    """Write one 10 by 8 inch figure per file using the fits from this run."""
    import numpy as np
    from matplotlib import dates as mdates
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    output.mkdir(exist_ok=True, parents=True)
    ink, muted = '#152F44', '#506677'
    orange, blue, green, red = '#C66322', '#386BB0', '#08796B', '#B53450'
    colors = [orange, blue, green]
    stages = ['Equal weights', 'Weighting only', 'After removal']
    times = [datetime.strptime(row.name, '%Y %m %d %H %M %S') for row in rows]
    valid = [row for row in rows if row.status == 'valid']

    def graph(number, title, subtitle):
        fig = Figure(figsize=FIGURE_SIZE, facecolor='white')
        ax = fig.add_subplot()
        fig.subplots_adjust(left=.15, right=.95, bottom=.16, top=.83)
        fig.text(.05, .93, f'{number:02d}', fontsize=16, weight='bold', color=green)
        fig.text(.11, .93, title, fontsize=19, weight='bold', color=ink)
        fig.text(.11, .88, subtitle, fontsize=12, color=muted)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11, colors=muted, length=0, pad=6)
        for side, edge in ax.spines.items():
            edge.set_visible(side in ('bottom', 'left'))
            edge.set_color('#DDE6EC')
        return ax

    def save(ax, filename, grid='y', legend=False):
        ax.grid(axis=grid, color='#DDE6EC', linewidth=.8)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontsize(12)
            label.set_color(muted)
        if legend:
            ax.figure.legend(loc='lower center', ncol=3, frameon=False,
                             fontsize=11, markerscale=1.6, bbox_to_anchor=(.5, .015))
        ax.figure.savefig(output / filename, dpi=150)

    def timeline(ax):
        ax.set_xlim(times[0], times[-1])
        ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.set_xlabel('GPS time', labelpad=10)

    # Use the same accepted one-second intervals for all three steps.
    pairs = {True: [], False: []}
    for i in range(1, len(rows)):
        prev, cur = rows[i-1], rows[i]
        if (cur.status != 'valid' or prev.status != 'valid'
                or times[i] - times[i-1] != timedelta(seconds=1)):
            continue
        steps = [horizontal_distance(getattr(prev, key)[:3], getattr(cur, key)[:3])
                 for key in ('raw', 'weighted', 'solution')]
        pairs[prev.ids != cur.ids].append((times[i], *steps))

    for changed, group in pairs.items():
        print('Changed' if changed else 'Unchanged', len(group), 'valid one-second pairs')
        if group:
            for j, stage in enumerate(stages, start=1):
                rate = sum(p[j] > 10 for p in group) / len(group)
                print(f'  {stage} jumps > 10 m: {rate:.2%}')

    ax = graph(1, 'Jump rates by satellite set',
               'Horizontal steps over 10 m among the same one-second pairs at each stage.')
    for j, (stage, color) in enumerate(zip(stages, colors)):
        rates = [100 * sum(p[j+1] > 10 for p in group) / len(group) if group else 0
                 for group in pairs.values()]
        bars = ax.barh(np.arange(2) + (j-1)*.23, rates, height=.18, color=color, label=stage)
        ax.bar_label(bars, labels=[f'{rate:.2f}%' if group else 'No pairs'
                                  for rate, group in zip(rates, pairs.values())], padding=5)
    ax.set_yticks([0, 1], [f'{name}\n{len(group):,} pairs'
                          for name, group in zip(['Changed', 'Unchanged'], pairs.values())])
    ax.invert_yaxis()
    ax.margins(x=.22)
    ax.set_xlabel('Share of pairs (%)', labelpad=10)
    save(ax, '01_jump_rates.png', 'x', legend=True)

    ax = graph(2, 'Remaining jumps after satellite removal',
               'Each point is a one-second step during which the available satellite set changed.')
    for large, color in [(False, green), (True, red)]:
        points = [(p[0], p[3]) for p in pairs[True] if (p[3] > 10) == large]
        ax.scatter([p[0] for p in points], [p[1] for p in points], color=color,
                   s=24 if large else 10, alpha=.85 if large else .55, lw=0,
                   label=f'{len(points)} jumps over 10 m' if large else None)
    ax.axhline(10, color=red, ls='--', lw=1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Horizontal step (m)')
    ax.legend(frameon=False)
    timeline(ax)
    save(ax, '02_remaining_jumps.png')

    ax = graph(3, 'Largest residual per epoch',
               'The curves show the share of accepted epochs within each residual limit.')
    for name, color, key in zip(stages, colors, ('raw', 'weighted', 'solution')):
        peaks = sorted(max(map(abs, getattr(row, key)[-1].values())) for row in valid)
        ax.step(peaks, np.arange(1, len(peaks)+1)*100 / max(1, len(peaks)),
                where='post', lw=2, color=color, label=name)
    ax.set_xscale('log')
    ax.axvline(RESIDUAL_LIMIT, color=red, ls='--')
    ax.text(RESIDUAL_LIMIT*1.2, 5, f'{RESIDUAL_LIMIT:g} m', color=red, weight='bold')
    ax.set_ylim(0, 104)
    ax.set_xlabel('Largest absolute residual (m, log scale)', labelpad=10)
    ax.set_ylabel('Cumulative share of epochs (%)')
    save(ax, '03_peak_residuals.png', legend=True)

    removed = Counter(s[0] for row in rows for s in row.removed)
    order = sorted(tested, key=removed.__getitem__, reverse=True)
    ax = graph(4, 'Satellite removals by constellation',
               'Percentages show the fraction of tested measurements removed in each system.')
    bars = ax.barh([SYSTEMS[k] for k in order], [removed[k] for k in order], height=.55, color=ink)
    ax.bar_label(bars, labels=[f'{removed[k]:,}  ({removed[k]/tested[k]:.1%})' for k in order], padding=5)
    ax.invert_yaxis()
    ax.margins(x=.3)
    ax.set_xlabel('Measurements removed', labelpad=10)
    save(ax, '04_removals_by_constellation.png', 'x')

    low, high = reference - HEIGHT_LIMIT, reference + HEIGHT_LIMIT

    def heights(ax, key, status, **style):
        data = [(t, ecef_to_llh(*getattr(row, key)[:3])[2]) for t, row in zip(times, rows)
                if getattr(row, key) and (status is None or row.status == status)]
        ax.scatter([p[0] for p in data], [p[1] for p in data], **style)

    def height_guides(ax):
        timeline(ax)
        ax.axhspan(low, high, color=green, alpha=.09)
        ax.axhline(reference, color=ink, ls=':', lw=1)
        for edge in (low, high):
            ax.axhline(edge, color=red, ls='--', lw=1)
        ax.set_ylabel('Ellipsoid height (m)')

    ax = graph(5, 'Extreme heights during the walk',
               'The vertical scale is compressed beyond ±75 m. Dashed lines mark the height limits.')
    ax.set_yscale('symlog', linthresh=75)
    ax.set_yticks([-400000, -100000, -10000, -1000, -100, 0, 100, 1000, 10000, 100000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:,.0f}'))
    height_guides(ax)
    heights(ax, 'raw', None, color=orange, s=10, alpha=.55, lw=0, label='Equal weights')
    heights(ax, 'solution', 'valid', color=green, s=8, alpha=.75, lw=0, label='Accepted')
    heights(ax, 'solution', 'invalid height', color=red, s=32, marker='x', label='Rejected by height')
    save(ax, '05_extreme_heights.png', legend=True)

    ax = graph(6, 'Accepted heights during the walk',
               f'The dotted line marks the median height before the {HEIGHT_LIMIT:g} m height check.')
    height_guides(ax)
    heights(ax, 'solution', 'valid', color=green, s=11, lw=0, alpha=.65)
    ax.set_ylim(low-13, high+13)
    ax.text(.98, .93, f'Upper limit  {high:.1f} m', ha='right', color=red, transform=ax.transAxes)
    ax.text(.98, .045, f'Lower limit  {low:.1f} m', ha='right', color=red, transform=ax.transAxes)
    save(ax, '06_accepted_heights.png')

    # Both tracks use the same origin, timestamps and bounds.
    if not valid:
        print('No accepted positions for the track plots.')
        return
    before = np.array([r.raw[:3] for r in valid])
    after = np.array([r.solution[:3] for r in valid])
    origin = np.median(after, axis=0)
    lat, lon = np.radians(ecef_to_llh(*origin)[:2])
    east = [-np.sin(lon), np.cos(lon), 0]
    north = [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)]
    rotation = np.array([east, north]).T
    tracks = [(xyz-origin) @ rotation for xyz in (before, after)]
    lo, hi = tracks[1].min(axis=0) - 40, tracks[1].max(axis=0) + 40
    for num, name, track, color, filename in [
        (7, 'Walking track with equal weights', tracks[0], orange, '07_equal_weight_track.png'),
        (8, 'Walking track after filtering', tracks[1], green, '08_filtered_track.png'),
    ]:
        inside = ((track >= lo) & (track <= hi)).all(axis=1)
        ax = graph(num, name, f'{inside.sum():,} positions shown  ·  {(~inside).sum():,} outside the frame  ·  North is up')
        ax.scatter(*track[inside].T, s=10, color=color, lw=0, alpha=.65)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel='East (m)', ylabel='North (m)')
        ax.set_aspect('equal')
        save(ax, filename, 'both')
    print(f'Saved eight 10 × 8 inch plots in {output}/')


if __name__ == '__main__':
    # The project environment also contains the notebook's plotting dependencies.
    import os
    import sys
    from importlib.util import find_spec

    if find_spec('matplotlib') is None or find_spec('numpy') is None:
        local_python = Path(__file__).resolve().parent / '.venv' / 'bin' / 'python'
        if local_python.is_file() and Path(sys.prefix) != local_python.parents[1]:
            os.execv(local_python, [str(local_python), *sys.argv])
        raise SystemExit('Install plotting packages with python3 -m pip install -r requirements.txt')
    main()
