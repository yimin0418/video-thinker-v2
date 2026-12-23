"""Bind observations to the same visible object without collapsing evidence spans."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from runtime.reasoning.relations import validate_observations
from runtime.video.extraction import _prompt, _text, _validate_segments


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _phrase(value):
    return _text(value) and len(value) <= 360 and value.strip().casefold() not in {
        "unknown", "unclear", "n/a", "none", "null", "ambiguous", "unseen"
    }


def _validate_inventory(result, count):
    _require(isinstance(result, dict), "expected entity inventory")
    entities, tracks = result.get("entities"), result.get("tracks")
    _require(isinstance(entities, list) and isinstance(tracks, list), "missing entities or tracks")
    ids = set()
    for e in entities:
        _require(isinstance(e, dict) and all(_phrase(e.get(k)) for k in ("id", "name", "identity_evidence")),
                 "each entity needs a name, id and visual identity evidence")
        _require(re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", e["id"]) and e["id"].casefold() not in ids,
                 "invalid or duplicate entity id")
        ids.add(e["id"].casefold())
        _require(isinstance(e.get("aliases"), list) and all(_phrase(a) for a in e["aliases"]), "invalid aliases")
    references = {e["id"] for e in entities}
    for tr in tracks:
        _require(isinstance(tr, dict) and _text(tr.get("entity_id")) and tr["entity_id"] in references,
                 "unknown entity reference")
        _require(tr.get("attribute") in ("action", "state", "location", "attempt") and _phrase(tr.get("aspect")),
                 "invalid comparison dimension")
        _require(isinstance(tr.get("events"), list) and tr["events"], "missing events")
        for ev in tr["events"]:
            _require(isinstance(ev, dict) and type(ev.get("frame")) is int and 1 <= ev["frame"] <= count,
                     "image reference out of bounds")
            _require(_phrase(ev.get("value")) and _phrase(ev.get("anchor")), "ungrounded event")


def _validate_checks(result, tracks):
    checks = result.get("checks") if isinstance(result, dict) else None
    _require(isinstance(checks, list) and len(checks) == len(tracks), "expected one check per track")
    seen = set()
    for c in checks:
        n = c.get("track") if isinstance(c, dict) else None
        _require(type(n) is int and 1 <= n <= len(tracks) and n not in seen, "invalid check reference")
        seen.add(n)
        _require(type(c.get("same_entity")) is bool and _phrase(c.get("reason")), "invalid identity check")
        _require(c.get("change") in ("visible", "moved", "static", "uncertain"), "invalid change")
        values = c.get("values")
        _require(isinstance(values, list) and len(values) == len(tracks[n - 1]["events"])
                 and all(v is None or _phrase(v) for v in values), "semantic check must preserve event references")


def _normalize(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def resolve_events(segments, inventory, review):
    """IDs are local to one video. Alias overlap never implies an identity link."""
    frame_segments = [s['id'] for s in segments for _ in s['frames']]
    _validate_inventory(inventory, len(frame_segments))
    tracks = inventory['tracks']
    _validate_checks(review, tracks)
    entities = {e['id']: e for e in inventory['entities']}
    names = Counter(_normalize(e['name']) for e in entities.values())
    grouped = []
    decisions = []
    checks = {c['track']: c for c in review['checks']}
    for i, track in enumerate(tracks, 1):
        entity = entities[track['entity_id']]
        attr = track['attribute']
        check = checks[i]
        reason = None
        if not check['same_entity'] or names[_normalize(entity['name'])] != 1:
            reason = 'ambiguous_identity'
        elif attr == 'location' and check['change'] != 'moved':
            reason = 'no_verified_motion'
        elif attr != 'location' and check['change'] != 'visible':
            reason = 'no_verified_difference'
        observations = []
        for event, value in zip(track['events'], check['values']):
            if value is None:
                continue
            f = event['frame']
            observations.append(dict(segment_id=frame_segments[f-1], entity_id=entity['id'],
                                     subject=entity['name'], attribute=attr, aspect=track['aspect'],
                                     value=value, raw_value=event['value'], anchor=event['anchor'],
                                     frame=f, track=i, complete=False))
        # Repeated claims in a single segment cannot establish two separate events.
        by_segment = defaultdict(set)
        for obs in observations:
            by_segment[obs['segment_id']].add(_normalize(obs['value']))
        conflicts = {seg for seg, values in by_segment.items() if len(values) > 1}
        observations = [o for o in observations if o['segment_id'] not in conflicts]
        if len(by_segment) - len(conflicts) < 2:
            reason = reason or ('conflicting_segment' if conflicts else 'insufficient_segments')
        if len({_normalize(o['value']) for o in observations}) < 2:
            reason = reason or 'same_meaning'
        decisions.append({**check, 'rejected': reason, 'excluded_segments': sorted(conflicts)})
        if not reason:
            # Do not bridge independently reviewed tracks by string similarity.
            grouped.append(observations)
    rows = []
    for observations in grouped:
        used = set()
        for obs in sorted(observations, key=lambda o: o['frame']):
            if obs['segment_id'] not in used:
                rows.append(obs)
                used.add(obs['segment_id'])
    return validate_observations(segments, rows), decisions


def ground_annotation(annotation, ask):
    """Read all sampled images jointly, then independently reconcile each proposed track."""
    _validate_segments(annotation)
    segments = annotation['segments']
    images, context = [], []
    for s in segments:
        _require(isinstance(s.get('frames'), list) and s['frames'] and all(
            isinstance(f, dict) and _text(f.get('path')) for f in s['frames']
        ), "grounding requires sampled images for every segment")
        first = len(images) + 1
        images.extend(Path(f['path']) for f in s['frames'])
        context.append(dict(segment=s['id'], images=list(range(first, len(images)+1)), caption=s['caption']))
    inv = ask("entities", _prompt("entities", {"segments": context}), images,
              lambda r: _validate_inventory(r, len(images)))
    _validate_inventory(inv, len(images))
    numbered = [dict(t, track=i) for i, t in enumerate(inv['tracks'], 1)]
    review = {"checks": []}
    if numbered:
        data = dict(entities=inv['entities'], tracks=numbered)
        review = ask("semantics", _prompt("semantics", data), images,
                     lambda r: _validate_checks(r, numbered))
    rows, decisions = resolve_events(segments, inv, review)
    return dict(annotation, entities=inv['entities'], tracks=inv['tracks'], semantic_checks=decisions,
                observations=rows, entailment_edges=[])
