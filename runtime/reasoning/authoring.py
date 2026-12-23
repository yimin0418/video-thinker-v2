"""Derive immutable facts and keys in Python; use the VLM only for wording and contrasts."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from runtime.models.model_calls import digest
from runtime.reasoning.graph_builder import certified_evidence_spans
from runtime.reasoning.relations import _independent, _order
from runtime.video.extraction import _prompt, _text
from runtime.video.grounding import _normalize

FAMILY = {'action': 'temporal_order', 'state': 'state_change', 'location': 'object_tracking',
          'attempt': 'attempt_comparison'}
_INTERNAL = re.compile(r'\b(?:seg(?:ment)?|ev|frame|entity|image|slot|record)[ _#-]*\d+\b|'
                       r'\b\d+:\d+|\b\d+(?:\.\d+)?\s*(?:s|seconds?)\b|'
                       r'\b(?:answer|option|choice)\s+[a-d]\b|\([a-d]\)', re.I)
_EXTREMES = re.compile(r'\b(first|last|second|final|initial|earliest|latest)\b', re.I)


def _facts(graph, rows):
    """A comparison never crosses independently verified tracks or overlapping evidence."""
    nodes = graph['canonical_nodes']
    slots = {sid: n['id'] for n in nodes for sid in n['member_segments']}
    start = {n['id']: n['bounding_interval'][0] for n in nodes}
    spans = certified_evidence_spans(graph, list(start))
    tracks = defaultdict(list)
    for r in rows:
        key = (r['entity_id'], r['track'], r['attribute'], r['aspect'].casefold())
        tracks[key].append(dict(r, slot=slots[r['segment_id']]))
    for (_, _, attr, _), group in tracks.items():
        n = 3 if attr == 'action' else 2
        if len(set(r['slot'] for r in group)) != len(group):
            continue
        group.sort(key=lambda r: start[r['slot']])
        frequency = Counter(_normalize(r['value']) for r in group)
        if n == 3:
            # A repeating action is ambiguous even if only one occurrence is selected.
            group = [r for r in group if frequency[_normalize(r['value'])] == 1]
        valid = []
        for pick in combinations(group, n):
            if len({_normalize(r['value']) for r in pick}) < n:
                continue
            if not _independent([r['slot'] for r in pick], spans, graph['duration_sec']):
                continue
            valid.append(pick)
        if valid:
            # Prefer well-separated events. Scores from answering never enter selection.
            def spacing(p):
                gaps = [start[b['slot']] - start[a['slot']] for a, b in zip(p, p[1:])]
                return min(gaps), sum(gaps)
            yield max(valid, key=spacing)


def _draft_schema(result):
    if (not isinstance(result, dict) or set(result) != {'question', 'foils'}
            or not isinstance(result['question'], str) or not isinstance(result['foils'], list)
            or not all(_text(v) for v in result['foils'])):
        raise ValueError('expected a question and a list of alternatives only')


def _review_schema(result):
    flags = ('grounded', 'distinct', 'faithful')
    if (not isinstance(result, dict) or set(result) != {*flags, 'reason'}
            or not _text(result['reason']) or any(type(result[f]) is not bool for f in flags)):
        raise ValueError('expected visual checks and a reason')


def _compile(pick, draft, rng):
    """Never accept an answer, mapping, or evidence span from the writer."""
    q = draft['question'].strip()
    if (not q.endswith('?') or len(q) > 420 or q.count('?') != 1 or '\n' in q
            or _INTERNAL.search(q) or _EXTREMES.search(q)):
        return None
    first = pick[0]
    attr = first['attribute']
    values = [r['value'] for r in pick]
    slots = [r['slot'] for r in pick]
    if any(_INTERNAL.search(v) for v in values):
        return None
    foils = [s.strip().rstrip('.') for s in draft['foils']]
    if attr == 'action':
        if foils:
            return None
        task = _order(first['subject'], values, slots, rng)
        if task is None:
            return None
        # Preserve the randomized label-to-event mapping, never expose the time order.
        idx = dict(zip(task['answer'].split(','), values))
        choices = ' '.join(f'({k}) {idx[k]}.' for k in 'ABC')
        task['question'] = f'{q} {choices} Give the three letters in chronological order, separated by commas.'
    else:
        if len(foils) != 2 or any(not _normalize(v) or _INTERNAL.search(v) or len(v)>180 for v in foils):
            return None
        if any(_normalize(v) == _normalize(f) for v, f in zip(values, foils)):
            return None
        if any(_normalize(v) in _normalize(q) for v in values if len(_normalize(v)) >= 7):
            return None
        pairs = list(product(*zip(values, foils)))
        rng.shuffle(pairs)
        options = {k: ' → '.join(pair) for k, pair in zip('ABCD', pairs)}
        if len({_normalize(v) for v in options.values()}) != 4:
            return None
        task = dict(family=FAMILY[attr],task_type='mcq',question=q,options=options,
                    answer='ABCD'[pairs.index(tuple(values))],slot_ids=slots,rationale=' → '.join(values)+'.')
    task['relation'] = dict(subject=first['subject'], entity_id=first['entity_id'], track=first['track'],
                            attribute=attr, aspect=first['aspect'], slot_values=dict(zip(slots, values)),
                            source_frames=[r['frame'] for r in pick])
    return task


def author_candidates(annotation, graph, ask, cfg, *, seen_questions=None):
    """Create a bounded draft set and keep the pre-audit rejection reasons for inspection."""
    # One video can be authored in several family-specific calls.
    if seen_questions is None:
        seen_questions = set()
    segments = {s['id']: s for s in annotation['segments']}
    frames = [Path(f['path']) for s in annotation['segments'] for f in s['frames']]
    counts, log, tasks = Counter(), [], []
    for pick in _facts(graph, annotation['observations']):
        head = pick[0]
        family = FAMILY[head['attribute']]
        if family not in cfg['families'] or counts[family] >= cfg['max_per_family']:
            continue
        slots = [r['slot'] for r in pick]
        key = digest([graph['video_id'],family,head['entity_id'],head['track'],slots])[:16]
        facts = [dict(value=r['value'],anchor=r['anchor']) for r in pick]
        packet = dict(subject=head['subject'],aspect=head['aspect'],attribute=head['attribute'],
                      kind='ordering' if len(pick)==3 else 'mcq',records=facts)
        entry = dict(id=key,slots=slots,**packet)
        log.append(entry)
        refs = [frames[r['frame'] - 1] for r in pick]
        draft = ask('author_'+key, _prompt('author',packet), refs, _draft_schema)
        entry['draft'] = draft
        task = _compile(pick,draft,random.Random(f"{cfg['seed']}:{key}"))
        if not task:
            entry['reason'] = 'abstained' if not draft['question'].strip() else 'invalid_wording_or_options'
            continue
        images, groups = [], []
        for r in pick:
            samples = [Path(f['path']) for f in segments[r['segment_id']]['frames']]
            groups.append(dict(length=len(samples),reference=samples.index(frames[r['frame']-1])+1))
            images.extend(samples)
        check = ask('verify_'+key, _prompt('verify_question', dict(**packet,**draft,groups=groups)),
                    images, _review_schema)
        entry['review'] = check
        if not all(check[k] for k in ('grounded','distinct','faithful')):
            entry['reason'] = 'visual_review'
            continue
        question = _normalize(task['question'])
        if question in seen_questions:
            entry['reason'] = 'duplicate_question'
            continue
        seen_questions.add(question)
        entry['reason'] = 'sent_to_audit'
        counts[family] += 1
        tasks.append(task)
    return tasks,log
