#!/usr/bin/env python3
"""Audit frozen puzzle evaluation coverage without selecting retries or modifying raw data."""
import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError('Blank JSONL record: {}:{}'.format(path, line_no))
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Expected JSON object: {}:{}'.format(path, line_no))
            yield line_no, row


def score(expected_path, raw_paths, max_turns, expected_count=500, bootstrap_samples=2000, seed=42):
    if type(max_turns) is not int or max_turns < 1:
        raise ValueError('max_turns must be a positive integer')
    expected_path = Path(expected_path)
    expected_hash = digest(expected_path)
    expected = {}
    for line_no, row in read_rows(expected_path):
        task_id = row['task_id']
        if not isinstance(task_id, str) or not task_id or task_id in expected:
            raise ValueError('Invalid/duplicate expected task_id at line {}'.format(line_no))
        if row.get('split') != 'test':
            raise ValueError('Expected manifest must contain only explicit test split records')
        expected[task_id] = row
    if digest(expected_path) != expected_hash:
        raise ValueError('Expected manifest changed while reading')
    if len(expected) != expected_count or expected_count < 1:
        raise ValueError('Expected {} frozen tasks; found {}'.format(expected_count, len(expected)))
    raw_paths = sorted({Path(p).resolve() for p in raw_paths}, key=str)
    # An empty run still has the full frozen denominator: every task is absent.
    requests = collections.defaultdict(list)
    malformed = []
    raw_metadata = []
    for path in raw_paths:
        before = digest(path)
        count = 0
        for line_no, row in read_rows(path):
            count += 1
            request_id = row.get('request_id')
            if not isinstance(request_id, str) or not request_id:
                malformed.append({'path': str(path), 'line': line_no, 'reason': 'missing_request_id'})
                continue
            requests[request_id].append(row)
        if digest(path) != before:
            raise ValueError('Raw file changed while reading: {}'.format(path))
        raw_metadata.append({'path': str(path), 'sha256': before, 'records': count})
    by_task = collections.defaultdict(list)
    unknown_requests = []
    for request_id, events in sorted(requests.items()):
        task_ids = {e.get('task_id') for e in events}
        starts = [e for e in events if e.get('event') == 'start']
        terminals = [e for e in events if e.get('event') in ('end', 'infrastructure_error')]
        issues = []
        if len(task_ids) != 1 or None in task_ids:
            issues.append('inconsistent_or_missing_task_id')
        if len(starts) != 1:
            issues.append('start_count_{}'.format(len(starts)))
        if any(type(start.get('max_turns')) is not int or start['max_turns'] != max_turns for start in starts):
            issues.append('missing_or_mismatched_max_turns')
        if len(terminals) != 1:
            issues.append('terminal_count_{}'.format(len(terminals)))
        if not events or events[0].get('event') != 'start' or events[-1].get('event') not in ('end', 'infrastructure_error'):
            issues.append('invalid_event_order')
        task_id = next(iter(task_ids)) if len(task_ids) == 1 else None
        item = {'request_id': request_id, 'task_id': task_id, 'issues': issues, 'event_count': len(events)}
        if task_id not in expected:
            item['issues'].append('unknown_task_id')
            unknown_requests.append(item)
        # Associate inconsistent requests with every affected known task; never hide them.
        for affected_id in task_ids:
            if affected_id in expected:
                by_task[affected_id].append(item)
        if len(starts) == 1 and task_id in expected:
            instance = starts[0].get('instance', {})
            for key in ('task_id', 'map_hash', 'seed', 'kind', 'config', 'observation', 'source_group'):
                if key not in expected[task_id] or instance.get(key) != expected[task_id][key]:
                    issues.append('instance_mismatch_' + key)
        if len(terminals) == 1:
            terminal = terminals[0]
            item['terminal_event'] = terminal['event']
            if terminal['event'] == 'infrastructure_error':
                issues.append('infrastructure_error')
                item['error'] = terminal.get('error')
            else:
                success, reward, reason = terminal.get('success'), terminal.get('reward'), terminal.get('reason')
                item.update(success=success, reward=reward, reason=reason)
                if type(success) is not bool or type(reward) not in (int, float) or not math.isfinite(reward) or reward != float(success):
                    issues.append('invalid_terminal_reward')
                if reason not in ('success', 'environment_terminal_failure', 'turn_limit', 'token_limit', 'invalid_action') or (success is True) != (reason == 'success'):
                    issues.append('invalid_terminal_reason')
    tasks = []
    resolved = []
    for task_id, source in expected.items():
        attempts = by_task[task_id]
        issues = []
        if not attempts:
            issues.append('absent')
        elif len(attempts) != 1:
            issues.append('multiple_requests_unresolved')
        elif attempts[0]['issues']:
            issues.extend(attempts[0]['issues'])
        status = 'unresolved' if issues else 'resolved'
        item = {'task_id': task_id, 'source_group': source.get('source_group'), 'status': status,
                'issues': issues, 'requests': attempts}
        tasks.append(item)
        if status == 'resolved':
            resolved.append((source.get('source_group'), int(attempts[0]['success'])))
    n = len(expected)
    successes = sum(value for group, value in resolved)
    unresolved = n - len(resolved)
    clean = not malformed and not unknown_requests
    complete = clean and unresolved == 0
    result = {'schema_version': 1, 'status': 'complete' if complete else 'incomplete',
              'split': 'test', 'max_turns': max_turns, 'denominator': n, 'resolved': len(resolved), 'unresolved': unresolved,
              'resolved_successes': successes, 'resolved_failures': len(resolved) - successes,
              'success_lower_bound': successes / n, 'success_upper_bound': (successes + unresolved) / n,
              'success_rate': successes / n if complete else None,
              'unknown_requests': unknown_requests, 'malformed_events': malformed,
              'tasks': tasks, 'expected_input': {'path': str(expected_path.resolve()), 'sha256': expected_hash},
              'raw_inputs': raw_metadata,
              'policy': 'Exactly one consistent start/end request per expected task; retries and duplicates unresolved; infrastructure errors unresolved. Bounds apply to expected tasks only. Unexpected/malformed records invalidate completion.',
              'bootstrap': None}
    if complete and all(isinstance(group, str) and group for group, value in resolved):
        groups = collections.defaultdict(list)
        for group, value in resolved:
            groups[group].append(value)
        if len(groups) >= 2 and bootstrap_samples >= 2:
            rng = random.Random(seed)
            grouped = list(groups.values())
            estimates = []
            for _ in range(bootstrap_samples):
                drawn = [grouped[rng.randrange(len(grouped))] for _ in grouped]
                estimates.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
            estimates.sort()
            result['bootstrap'] = {'method': 'source_group cluster percentile bootstrap; item-weighted success rate',
                'samples': bootstrap_samples, 'seed': seed, 'groups': len(groups), 'confidence': 0.95,
                'lower': estimates[int(0.025 * (bootstrap_samples - 1))],
                'upper': estimates[int(0.975 * (bootstrap_samples - 1))]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected', required=True, type=Path)
    parser.add_argument('--raw', required=True, type=Path, nargs='+', help='Explicit files or run-specific directories; recursive JSONL discovery')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-turns', required=True, type=int, help='Required evaluation horizon; must match every raw start event')
    parser.add_argument('--expected-count', type=int, default=500)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    paths = []
    for path in args.raw:
        if path.is_dir():
            paths.extend(path.rglob('*.jsonl'))
        else:
            paths.append(path)
    result = score(args.expected, paths, args.max_turns, args.expected_count, args.bootstrap_samples, args.seed)
    result['scorer_sha256'] = digest(__file__)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'denominator', 'resolved', 'unresolved', 'success_lower_bound', 'success_upper_bound')}))
    return 0 if result['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
