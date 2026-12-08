"""Render an explicitly published cache snapshot in the existing family layout."""
import hashlib
import html
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

from benchmark_catalog import public_rows
from gen_bench_pages import (
    _MANIFEST_FAMILY,
    DATA_PAGES,
    DETAIL_FOOTER,
    DETAIL_HEADER,
    _label_html,
    _ratio_cell,
    _sig_ms,
    _stack,
)
from workload_shape import DTYPE_ABBR

ROOT = Path(__file__).resolve().parents[1]


def cell(value):
    return html.escape(str(value)).replace('|', '&#124;').replace('\n', ' ')


def label_dtype(case):
    parts, dtypes = case.split('-'), []
    while len(parts) > 1 and parts[-1] in DTYPE_ABBR:
        dtypes.insert(0, DTYPE_ABBR[parts.pop()])
    return '-'.join(parts), '/'.join(dtypes) or '·'


def normalized_workload(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
    if isinstance(value, dict):
        return {key: normalized_workload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized_workload(item) for item in value]
    return value


def merge_torch_release(official, published, release):
    """Overlay the explicit torch release, retaining validated nightly TileOPs values."""
    def key(row):
        return row['library'], row['op'], row['case']

    published_rows = {key(row): row for row in published['rows']}
    rows = {key(row): dict(row) for row in official['rows']}
    cases = {(row['op'], row['case']): row for row in official['rows']}
    tile_only = {(row['op'], row['case']): row for row in official.get('tileops_rows', [])}
    promoted = set()
    for item in release['measurements']:
        identity = ('torch-eager', item['op'], item['case'])
        row = dict(published_rows[identity])
        assert row['measurement_id'] == item['measurement_id']
        assert row['protocol'] == item['protocol']
        case = (row['op'], row['case'])
        assert case not in promoted, 'Duplicate torch release entry'
        promoted.add(case)
        prior = cases.get(case)
        for field in list(row):
            if field.startswith('tileops_'):
                del row[field]
        row.update(tileops_latency_us=None, ratio=None)
        if prior is not None:
            assert normalized_workload(prior['workload']) == normalized_workload(row['workload']), 'Nightly/release workload mismatch'
            row.update({field: value for field, value in prior.items()
                        if field.startswith('tileops_')})
        elif case in tile_only:
            tile = tile_only[case]
            assert normalized_workload(tile['workload']) == normalized_workload(row['workload']), 'Nightly/release workload mismatch'
            for field in ('latency_us', 'samples', 'verified', 'protocol'):
                row['tileops_' + field] = tile[field]
            for field in ('measurement_id', 'commit', 'date'):
                if field in tile:
                    row['tileops_' + field] = tile[field]
        if row['tileops_latency_us'] is not None:
            row['ratio'] = row['latency_us'] / row['tileops_latency_us']
        rows[identity] = row
    assert len(promoted) == release['count']
    return {**official, 'rows': list(rows.values()),
            'tileops_rows': [row for case, row in tile_only.items() if case not in promoted],
            'frozen_at': max(official['frozen_at'], published['frozen_at']),
            'publication_notes': published.get('publication_notes', [])}


def render():
    source = ROOT / 'data/baseline-cache/snapshot.json'
    published_source = source
    official = os.environ.get('ASCEND950_OFFICIAL_SNAPSHOT')
    if official and (Path(official) / 'baseline-cache.json').exists():
        from nightly_snapshot import validate
        validate(Path(official))
        source = Path(official) / 'baseline-cache.json'
    if not source.exists():
        return
    data = json.loads(source.read_text())
    release_path = ROOT / 'data/baseline-cache/latest-release.json'
    if not release_path.exists():
        release_path = ROOT / 'data/baseline-cache/torch2208-release.json'
    if not release_path.exists():
        release_path = ROOT / 'data/baseline-cache/torch1135-release.json'
    if source != published_source and release_path.exists():
        release = json.loads(release_path.read_text())
        assert hashlib.sha256(published_source.read_bytes()).hexdigest() == release['snapshot_sha256']
        if release.get('schema') == 2:
            from baseline_release import merge_latest_release
            data = merge_latest_release(data, json.loads(published_source.read_text()), release)
        else:
            data = merge_torch_release(data, json.loads(published_source.read_text()), release)
    # Only validated full-snapshot metadata may supersede an older partial run.
    # A newer partial measurement or timestamp alone is not proof of completion.
    if official and (Path(official) / 'meta.json').exists():
        meta = json.loads((Path(official) / 'meta.json').read_text())
        if meta.get('status') == 'passed' and meta.get('selection_scope') == 'all':
            data['full_nightly'] = {key: meta[key] for key in
                                   ('run_id', 'date', 'fresh_cases', 'registered_operators')}
            recovery = meta.get('recovery')
            if recovery:
                assert recovery['retained_cases'] + recovery['remeasured_cases'] == meta['fresh_cases']
                assert str(recovery['original_run_id']) == str(meta['run_id'])
                data['full_nightly']['recovery'] = recovery
                data.setdefault('publication_notes', []).append(
                    f"Recovered nightly {meta['run_id']}: {recovery['retained_cases']} results retained "
                    f"from the original run and {recovery['remeasured_cases']} remeasured after "
                    f"the IndexedExpert input fix. Details: {recovery['issue_url']}"
                )
    if any(row.get('requested_library') for row in data['rows']):
        data.setdefault('publication_notes', []).append(
            'Labels containing (via ...) identify the actual complete API provider; '
            'they do not certify a native implementation of the requested library. '
            'Recorded protocols and source environments are retained in the download; '
            'these ratios are not a new paired same-environment closure.'
        )
    metadata = (json.loads(release_path.read_text()).get('workload_metadata', {})
                if release_path.exists() else {})
    for row in data['rows']:
        # A released reference can precede the first published TileOPs timing.
        row.setdefault('tileops_latency_us', None)
        row.setdefault('ratio', None)
        spec = metadata.get(row['op'])
        if spec:
            workload = row['workload']
            workload.setdefault('family', spec['family'])
            params = workload['params']
            workload.setdefault('tensors', {k: params[k] for k in spec['tensor_names']
                                            if isinstance(params.get(k), list)})
    rows = list(data['rows'])
    identities = set()
    contracts = defaultdict(set)
    for row in rows:
        assert not {'host', 'cohort', 'metric', 'original_metric'} & row.keys(), 'Measurement provenance must remain private'
        key = (row['library'], row['op'], row['case'])
        assert key not in identities, 'Duplicate measurement'
        identities.add(key)
        contracts[(row['op'], row['case'])].add(json.dumps(row['workload'], sort_keys=True))
        assert row['samples'] == 15 and math.isfinite(row['latency_us']) and row['latency_us'] > 0
        tile = row['tileops_latency_us']
        if tile is None:
            assert row['ratio'] is None
        else:
            assert math.isfinite(tile) and tile > 0
            assert row.get('tileops_samples') == 15
            assert row.get('tileops_verified') is True
            assert math.isfinite(row['ratio']) and math.isclose(row['ratio'], row['latency_us'] / tile, rel_tol=1e-9)
    assert all(len(values) == 1 for values in contracts.values()), 'Inconsistent workload contract across baselines'
    timings = defaultdict(set)
    for row in rows:
        timings[(row['op'], row['case'])].add(row['tileops_latency_us'])
    assert all(len(values) == 1 for values in timings.values()), 'Inconsistent TileOPs timing for the same workload'
    for tile in data.get('tileops_rows', []):
        assert not {'host', 'cohort', 'metric', 'original_metric'} & tile.keys(), 'Measurement provenance must remain private'
        key = (tile['op'], tile['case'])
        assert key not in timings, 'Duplicate or overlapping TileOPs-only measurement'
        assert tile['samples'] == 15 and tile['verified'] is True
        assert math.isfinite(tile['latency_us']) and tile['latency_us'] > 0
        timings[key].add(tile['latency_us'])
        rows.append(dict(library=None, op=tile['op'], case=tile['case'],
                         workload=tile['workload'], latency_us=None, samples=None,
                         tileops_latency_us=tile['latency_us'], ratio=None,
                         **{'tileops_' + k: tile[k] for k in ('samples', 'verified', 'protocol', 'date', 'commit', 'measurement_id') if k in tile}))
    out = ROOT / 'docs/benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    # Old official artifacts can carry infinity in workload parameters. Keep
    # their meaning and IDs, but publish standard JSON; never normalize timing
    # fields, whose finite-value validation above must still reject bad results.
    for record in (data['rows'] + data.get('historical_rows', [])
                   + data.get('tileops_rows', []) + data.get('historical_tileops_rows', [])):
        if 'workload' in record:
            record['workload'] = normalized_workload(record['workload'])
        if 'baseline_evidence' in record:
            record['baseline_evidence'] = normalized_workload(record['baseline_evidence'])
    (out / 'baseline-cache.json').write_text(
        json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
    )
    # Keep the published source download intact for existing evidence consumers.
    # Only the current catalog supplies dashboard headings, workload rows and counts.
    catalog_path = ROOT / 'data/benchmark-catalog.json'
    manifest_cases = data['manifest_cases']
    if catalog_path.exists() or data.get('baseline_release'):
        catalog = json.loads(catalog_path.read_text())
        rows = public_rows(catalog, rows)
        manifest_cases = sum(len(op['cases']) for op in catalog['operators'].values())
        fields = ("op", "case", "workload", "library", "latency_us", "measurement_id", "protocol",
                  "tileops_latency_us", "tileops_measurement_id", "tileops_commit", "ratio")
        current = dict(source_commit=catalog['source_commit'], manifest_cases=manifest_cases,
                       baseline_release=data.get('baseline_release'), full_nightly=data.get('full_nightly'),
                       rows=[{k: row[k] for k in fields if k in row} for row in rows])
        (out / 'current-results.json').write_text(
            json.dumps(current, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    baseline_cases = {(r['op'], r['case']) for r in rows if r['library'] is not None}
    baseline_count = sum(r['library'] is not None for r in rows)
    # This view reports cached baselines. The official matched-comparison renderer
    # retains its own admission rules; no synthetic TileOPs measurements are made.
    for path in out.glob('*.md'):
        path.unlink()
    cases = {(r['op'], r['case']) for r in rows}
    tileops_cases = {(r['op'], r['case']) for r in rows if r['tileops_latency_us'] is not None}
    tileops_ops = {op for op, _ in tileops_cases}
    ops = {r['op'] for r in rows}
    intro = ('Baseline cache progress · Ascend 950DT · snapshot ' + data['frozen_at'] + '\n\n'
             'Latencies are measured results on Ascend 950DT with 32 AI Cores. '
             'Ratio is the fastest listed baseline time divided by TileOPs time. '
             'A ratio requires a matching baseline and a verified TileOPs time. '
             'Gray ratios use torch-eager as their fastest listed alternative.\n\n'
             'Times are in milliseconds. '
             'Platform default clocks; 3 warmups, 15 samples and 1 GiB cache eviction. '
             'Only cache records with complete successful correctness and guard receipts are included. '
             'The most recent eligible measurement per baseline / case is shown.\n\n'
             + ('[Download current benchmark results](current-results.json).\n\n' if catalog_path.exists() else '')
             + '[Contribute an Ascend baseline / 提交性能对照](../adding-ascend-baseline.md).\n\n'
             + '[Download the measurement archive (includes historical names)](baseline-cache.json).\n\n')
    if data.get('publication_notes'):
        intro += '**Measurement update**\n\n' + ''.join(
            '- ' + cell(note) + '\n' for note in data['publication_notes']
        ) + '\n'
    index = ['# Benchmarks\n\n', intro,
             f"**{len(ops)} operators · {len(baseline_cases)} / {manifest_cases} workloads with a baseline · "
             f"{baseline_count} baseline measurements.**\n\n",
             f"**Verified TileOPs results: {len(tileops_ops)} operators · {len(tileops_cases)} workloads.**\n\n",
             'Coverage is partial: a measured workload can still have other baselines pending. '
             'These are recorded results, not a claim that an operator is fully covered.\n\n',
             '## Baseline coverage\n\n| Baseline | Measurements |\n| --- | ---: |\n']
    for lib in sorted({r['library'] for r in rows if r['library'] is not None}):
        count = sum(r['library'] == lib for r in rows)
        index.append('| ' + cell(lib) + ' | ' + str(count) + ' |\n')
    index.append('\n## Data\n\n| Page | Operators | Workloads | Baseline measurements |\n| --- | ---: | ---: | ---: |\n')
    (out / 'method.md').write_text('# How these numbers are taken\n\n' + intro +
        'The shared measurement workflow supplies baseline latencies. The downloadable '
        'snapshot retains a measurement identifier for every result.\n\n'
        'Ratio, TileOPs device time, throughput, SOL and bound remain unavailable when '
        'the corresponding TileOPs measurement or roofline calibration is absent.\n')
    order = {}
    for api in sorted((ROOT / 'docs/api').glob('*.md')):
        for name in re.findall(r'^::: tileops\.(?:\w+\.)+(\w+)\s*$', api.read_text(), re.MULTILINE):
            order.setdefault(name.removesuffix('Op'), len(order))
    def page_family(row):
        family = row['workload'].get('family', 'other')
        return _MANIFEST_FAMILY.get(family, family)

    assigned = set()
    for slug, title, families in DATA_PAGES:
        selected = [r for r in rows if page_family(r) in families]
        if slug == 'other':
            selected += [r for r in rows if page_family(r) not in
                         {f for _, _, fs in DATA_PAGES for f in fs}]
        if not selected:
            continue
        text = [f'# {title}\n\n',
                f"{len({r['op'] for r in selected})} ops, "
                f"{len({(r['op'], r['case']) for r in selected})} workloads.\n\n",
                'One table per op, one row per workload and dtype. '
                'Times are in ms. Ratio compares the fastest listed baseline with the verified TileOPs result. '
                '[How these numbers are taken](method.md).\n\n']
        grouped = defaultdict(list)
        for row in selected:
            grouped[row['op']].append(row)
            assigned.add((row['library'], row['op'], row['case']))
        for op, values in sorted(grouped.items(), key=lambda x: (order.get(x[0].removesuffix('Op'), 10000), x[0])):
            text.append(f'## {cell(op.removesuffix("Op"))}\n\n')
            specs = {}
            for row in values:
                label, dtype = label_dtype(row['case'])
                shapes = '; '.join(f'{name}: {tensor[0]}' for name, tensor in
                                   row['workload'].get('tensors', {}).items())
                specs.setdefault(label, (shapes, set()))[1].add(dtype)
            text.append('<div class="wl-key"><ul class="wl-rows">\n')
            for label, (shapes, dtypes) in sorted(specs.items()):
                text.append(f'<li><code class="wl-id">{_label_html(label)}</code>'
                            f'<span class="wl-delta">{cell(shapes)} · dtype={cell(", ".join(sorted(dtypes)))}</span></li>\n')
            text.append('</ul></div>\n\n')
            workloads = defaultdict(list)
            for row in values:
                workloads[row['case']].append(row)
            text.append('\n'.join(DETAIL_HEADER) + '\n')
            groups = defaultdict(list)
            for case, measures in workloads.items():
                label, dtype = label_dtype(case)
                groups[label].append((dtype, measures))
            for label, dtype_rows in sorted(groups.items()):
                for number, (dtype, measures) in enumerate(sorted(dtype_rows)):
                    measures.sort(key=lambda r: (r['latency_us'] if r['latency_us'] is not None else math.inf, r['library'] or ''))
                    names = _stack([f"<code>{cell(r['library'])}</code>" if r['library'] is not None else '—' for r in measures])
                    times = _stack([_sig_ms(r['latency_us'] / 1000) if r['latency_us'] is not None else '—' for r in measures])
                    name = (f'<td class="wl-name" rowspan="{len(dtype_rows)}">'
                            f'<code>{_label_html(label)}</code></td>') if number == 0 else ''
                    tile = measures[0]['tileops_latency_us']
                    ratio_text = 'NaN' if tile is None or measures[0]['latency_us'] is None else _ratio_cell(
                        measures[0]['latency_us'] / tile,
                        rated=measures[0]['library'] != 'torch-eager')
                    if catalog_path.exists() and tile is None:
                        ratio_text = "Pending TileOPs measurement"
                    elif catalog_path.exists() and measures[0]['latency_us'] is None:
                        ratio_text = "Pending baseline"
                    tile_text = '—' if tile is None else _sig_ms(tile / 1000)
                    text.append(f'<tr>{name}<td class="colsep">{cell(dtype)}</td>'
                                f'<td>{ratio_text}</td><td>{tile_text}</td><td>{names}</td><td>{times}</td>'
                                '<td>·</td><td>·</td><td>·</td></tr>\n')
            text.append('\n'.join(DETAIL_FOOTER) + '\n\n')
        (out / (slug + '.md')).write_text(''.join(text))
        index.append(f'| [{title}]({slug}.md) | {len(grouped)} | '
                     f"{len({(r['op'], r['case']) for r in selected})} | {sum(r['library'] is not None for r in selected)} |\n")
    assert len(assigned) == len(rows), 'Every published measurement must appear in a family table'
    (out / 'index.md').write_text(''.join(index))
    from render_partial_nightly import render_progress
    render_progress(data, out, visible_ops=ops)
    print(f'Baseline snapshot: {len(rows)} measurements, {len(cases)} workloads, {len(ops)} operators')


if __name__ == '__main__':
    render()
