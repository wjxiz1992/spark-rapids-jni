#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize v3/v4/v5 stream markers in ONE JVM's ordered, decompressed stderr. Only report whitelisted data."""
import argparse
from collections import Counter
import json
import re
import sys

MARK = re.compile(r'\b(PQA|WRITER_AUDIT_V1)\s+([A-Z_]+)\b')
PHASES = "create open hasNext readChunk readParquet close entry write finish init writeChunk begin end after_write callback jni_return".split()
DIRS = "H2D D2H INPUT OUTPUT PRE_H2D CALLBACK DRAIN FILL_TO_INPUT".split()
FIELDS = "offset len copy seq vma_offset transfer_offset transfer_len segment".split()
OPTIONAL = ('pre_callback', 'at_callback', 'submitted')
METRICS = 'copies bytes callbacks linked linked_bytes native_mismatch native_incomplete'.split()


def number(v, key, default=None):
    s = v.get(key, '')
    return int(s) if re.fullmatch(r'-?\d{1,20}', s) else default


def location(v):
    loc = {k: number(v, k) for k in FIELDS if number(v, k) is not None}
    loc['dir'] = v['dir'] if v.get('dir') in DIRS else 'unknown'
    if 'phase' in v:
        loc['phase'] = v['phase'] if v['phase'] in PHASES else 'other'
    return loc


def forensic(v, issue):
    """Keep only known offsets, statuses and (at most) one byte per observation."""
    f = location(v)
    statuses = ('ok', 'unavailable', 'source_changed', 'snapshot_changed',
                'recopy_failed', 'no_byte_diff')
    f['status'] = v['status'] if v.get('status') in statuses else 'unknown'
    for k in ('relative', 'input_offset', 'chunk_offset', 'chunk_len',
              'source_stable', 'snapshot_stable', 'recopy_diff', 'code'):
        if number(v, k) is not None:
            f[k] = number(v, k)
    for k in ('cpu', 'gpu', 'recopy'):
        if re.fullmatch(r'[a-fA-F0-9]{2}', v.get(k, '')):
            f[k] = v[k].lower()
    for a,b in (('cpu','gpu'), ('cpu','recopy'), ('gpu','recopy')):
        if a in f and b in f:
            f[a+'_eq_'+b] = f[a] == f[b]
    if f['status'] != 'ok':
        issue('forensic_incomplete')
        return f

    # "ok" describes collection, never the result of the original transfer.
    off, size = f.get('offset', -1), f.get('len', -1)
    rel, retry = f.get('relative', -1), f.get('recopy_diff', -2)
    start, length = f.get('chunk_offset', -1), f.get('chunk_len', -1)
    if (off < 0 or not 0 <= start <= rel < start+length <= size
            or f.get('input_offset') != off + rel
            or f.get('code') != 0 or f.get('source_stable') != 1
            or f.get('snapshot_stable') != 1 or f.get('cpu_eq_gpu') is not False
            or 'recopy' not in f or not (retry == -1 or start <= retry < start+length)
            or (retry == rel and f.get('cpu_eq_recopy'))
            or ((retry == -1 or retry > rel) and not f.get('cpu_eq_recopy'))):
        issue('invalid_forensic')
    return f


def run(lines, tid=None):
    sessions, gaps, pids, runs, counts = {}, Counter(), set(), set(), Counter()
    sampled = set()
    total = None
    ready = gpu_ready = 0
    v5 = saw_h2d_mismatch = False
    captures = 0
    for line in lines:
        if 'PQA ' not in line and 'WRITER_AUDIT_V1 ' not in line:
            continue
        matches = list(MARK.finditer(line))
        if len(matches) != 1:
            gaps['damaged_marker'] += 1
            continue
        m = matches[0]
        writer, ev = m[1] != 'PQA', m[2]
        pairs = re.findall(r'\b(\w+)=([^\s]+)', line[m.end():])
        v = dict(pairs)
        if len(pairs) != len(v):
            gaps['duplicate_field'] += 1
        if 'pid' in v:
            pids.add(number(v, 'pid'))
        if not writer and ev == 'READY':
            ready += 1
            v5 |= v.get('v') == '5'
            if v.get('v') not in ('3','4','5') or v.get('mode') != 'stream':
                gaps['unexpected_version'] += 1
            continue
        if not writer and ev == 'GPU_READY':
            gpu_ready += 1
            continue
        if not writer and ev == 'TOTAL':
            if total is not None:
                gaps['duplicate_total'] += 1
            total = v
            continue
        i = number(v, 'id')
        if writer:
            w = re.fullmatch(r'([0-9a-fA-F]{32})-(\d{1,20})', v.get('writer',''))
            if not w:
                gaps['invalid_writer'] += 1
                continue
            runs.add(w[1])
            i = int(w[2])
        if i is None or i <= 0:
            gaps['unassigned_marker'] += 1
            continue
        if i not in sessions:
            sessions[i] = dict(id=i, tid=None, gaps=set(), mismatches=0, native_seen=0)
        s = sessions[i]
        issue = s['gaps'].add
        if writer or ev == 'BEGIN':
            if v.get('context') != 'absent' and v.get('tid') != 'unknown':
                for name in ('tid','stage','sat','part','attempt'):
                    n = number(v, name)
                    if n is None:
                        if name == 'tid':
                            issue('invalid_task')
                        continue
                    if s.get(name) not in (None, n):
                        issue('task_conflict')
                    s[name] = n
        if writer:
            if ev == 'ERROR':
                issue('writer_error')
            elif ev in ('SEG','END'):
                if 'terminal' in s:
                    issue('after_writer_end')
                seq, off, size = (number(v,k,-1) for k in ('seq','offset','len'))
                if min(seq,off,size)<0:
                    issue('invalid_segment')
                if ev == 'END':
                    s['terminal'] = (seq, off)
                    if size != 0:
                        issue('invalid_writer_end')
                else:
                    seg = s.setdefault('segments',{})
                    if seq in seg:
                        issue('duplicate_segment')
                    if seq != len(seg) or off != s.get('writer_bytes',0):
                        issue('segment_gap')
                    seg[seq] = (off,size)
                    s['writer_bytes'] = off+size
            else:
                issue('unknown_writer_marker')
        elif ev in ('BEGIN','END','INPUT'):
            key = ev.lower()
            if key in s:
                issue('duplicate_'+key)
            if ev == 'INPUT':
                s['input'] = number(v,'bytes',-1)
                s['fill_bytes'] = number(v,'fill_bytes',-1)
                if 'sha256' in v and not re.fullmatch(r'[0-9a-fA-F]{64}', v['sha256']):
                    issue('incomplete_input_digest')
                if not 0 <= s['fill_bytes'] <= s['input']:
                    issue('invalid_fill_coverage')
            else:
                s[key] = v.get('path') if v.get('path') in ('READ','WRITE') else 'unknown'
                if ev == 'END':
                    s['jni_ok'] = number(v,'jni_ok')
                    for k in METRICS:
                        s[k] = number(v,k,-1)
                    for k in OPTIONAL:
                        if k in v:
                            s[k] = number(v,k,-1)
                            if s[k] < 0:
                                issue('invalid_end')
                    if s['jni_ok'] not in (0,1) or min(s[k] for k in METRICS)<0:
                        issue('invalid_end')
        elif ev == 'INCOMPLETE':
            issue('probe_incomplete')
            incomplete = location(v)
            if v.get('op') in ('event_not_ready','not_ready','event_query','missing_callback',
                               'unmapped_input','fill_history_limit','nonsequential_drain'):
                incomplete['op'] = v['op']
            if v.get('op') == 'fill_history_limit':
                s['fill_history_limit'] = True
            if 'code' in v:
                incomplete['code'] = number(v,'code')
            s.setdefault('first_incomplete',incomplete)
        elif ev == 'FORENSIC':
            captures += 1
            if captures > 1:
                gaps['duplicate_forensic'] += 1
                issue('duplicate_forensic')
            s.setdefault('forensic', forensic(v, issue))
        elif ev == 'NATIVE_FAILURE':
            s.setdefault('native_failure',location(v))
        elif ev == 'LINK':
            links = s.setdefault('links',{})
            k = number(v,'copy')
            off, length = number(v,'offset',-1), number(v,'len',-1)
            if k is None or k in links or off < 0 or length <= 0 or v.get('dir') != 'D2H':
                issue('invalid_link')
            links[k] = (off,length)
        elif ev in ('MISMATCH','CHANGE','OK'):
            d = v.get('dir')
            if d not in DIRS:
                issue('invalid_direction')
            if d in ('H2D','D2H'):
                key = (d,number(v,'copy'))
                if key in sampled or key[1] is None or number(v,'pid') is None:
                    issue('duplicate_or_invalid_copy')
                sampled.add(key)
                phase = v.get('phase')
                if ((d == 'D2H' and phase not in ('callback','after_write')) or
                        (d == 'H2D' and phase != 'jni_return')):
                    issue('unexpected_copy_phase')
                if number(v,'len',-1) <= 0 or number(v,'offset') is None:
                    issue('invalid_copy_range')
            if d == 'DRAIN':
                drain = s.setdefault('drain',{})
                k = number(v,'seq')
                if k is None or k in drain:
                    issue('duplicate_or_invalid_drain')
                drain[k] = (number(v,'offset'),number(v,'len'))
            if d == 'FILL_TO_INPUT' and ev != 'OK':
                s['fill_changes'] = s.get('fill_changes',0)+1
                s.setdefault('first_fill_change',location(v))
            elif ev == 'MISMATCH':
                s['mismatches'] += 1
                s.setdefault('first_mismatch',location(v))
                if d in ('PRE_H2D','H2D','D2H','CALLBACK'):
                    s['native_seen'] += 1
                if d == 'H2D':
                    saw_h2d_mismatch = True
                    s.setdefault('h2d_diffs', {})[number(v,'copy')] = location(v)
                if d == 'D2H':
                    s.setdefault('diff_copies',{})[number(v,'copy')] = number(v,'len')
                    s.setdefault('first_d2h_mismatch',location(v))
                if d == 'CALLBACK':
                    s.setdefault('first_callback_change',location(v))
            elif ev == 'CHANGE':
                issue('unknown_change')
        else:
            issue('unknown_marker')

    if v5 and saw_h2d_mismatch and not captures:
        gaps['missing_forensic'] += 1
    if captures and not v5:
        gaps['unexpected_forensic'] += 1
    if gpu_ready != 1:
        gaps['missing_or_duplicate_gpu_ready'] += 1
    if ready != 1:
        gaps['missing_or_duplicate_ready'] += 1
    if len(pids)>1 or None in pids or len(runs)>1:
        gaps['mixed_or_invalid_process'] += 1
    if sessions and max(sessions) != len(sessions):
        gaps['missing_ids'] += 1
    native = Counter()
    flags = Counter()
    details = []
    for s in sessions.values():
        issue = s['gaps'].add
        path = s.get('begin',s.get('end','unknown'))
        s['path'] = path
        if 'begin' not in s:
            issue('missing_begin')
        if 'end' not in s:
            issue('missing_end')
        else:
            if path != s['end'] or path == 'unknown':
                issue('path_conflict')
            if 'submitted' in s and s['submitted'] != s['copies']:
                issue('submitted_copy_count_disagrees')
            if 'pre_callback' in s or 'at_callback' in s:
                if ('pre_callback' not in s or 'at_callback' not in s or
                        s['pre_callback'] + s['at_callback'] != (s['copies'] if path=='WRITE' else 0)):
                    issue('callback_phase_counts_disagree')
            if s['copies']<=0 or s['bytes']<=0:
                issue('no_verified_copy')
            if s['native_incomplete'] or s['native_seen'] != s['native_mismatch']:
                issue('incomplete_native_records')
            d = 'H2D' if path=='READ' else 'D2H'
            native[d] += s['copies']
            native[d+'_bytes'] += s['bytes']
            native['native_mismatch'] += s['native_mismatch']
        if path=='READ' and 'input' not in s:
            issue('missing_input')
        if path=='READ' and any(k in s for k in ('segments','terminal','drain')):
            issue('unexpected_writer')
        if path=='WRITE':
            seg = s.pop('segments',{})
            drains = s.pop('drain',{})
            need = {k:r for k,r in seg.items() if r[1]>0}
            matched = [r[1] for k,r in need.items() if drains.get(k) == r]
            s['drained_segments'] = len(matched)
            s['drained_bytes'] = sum(matched)
            s['missing_drains'] = len(need.keys()-drains.keys())
            if need != drains:
                issue('missing_or_invalid_drain')
            if not seg or s.get('terminal') != (len(seg),s.get('writer_bytes')):
                issue('missing_or_invalid_writer_end')
            if (s.get('callbacks') != len(seg) or s.get('linked') != s.get('copies')
                    or s.get('linked_bytes') != s.get('bytes')):
                issue('incomplete_callback_links')
        h2d = s.pop('h2d_diffs', {})
        f = s.get('forensic')
        if f:
            # The first fault claimed on GPU can be logged after another stream's mismatch.
            orig = h2d.get(f.get('copy'))
            f['linked'] = bool(orig and path == 'READ' and f.get('dir') == 'H2D'
                               and f.get('copy', -1) > 0 and f.get('offset', -1) >= 0
                               and f.get('len', -1) > 0 and f.get('offset') == orig.get('offset')
                               and f.get('len') == orig.get('len'))
            if not f['linked']:
                issue('unlinked_forensic')
            elif (f.get('status') == 'ok' and orig.get('vma_offset', -1) >= 0
                  and f.get('vma_offset', -1) >= 0
                  and f['vma_offset'] != orig['vma_offset'] + f.get('relative', -1)):
                issue('invalid_forensic')
        links = s.pop('links',{})
        diffs = s.pop('diff_copies',{})
        if set(diffs) != set(links) or any(links[k][1] != diffs[k] for k in links.keys() & diffs.keys()):
            issue('incomplete_mismatch_links')
        for k in ('first_mismatch','first_d2h_mismatch'):
            loc = s.get(k,{})
            if loc.get('dir')=='D2H' and loc.get('copy') in links:
                offset, length = links[loc['copy']]
                if offset >= 0 and loc.get('len') == length:
                    loc['file_range_start'] = offset
                    loc['file_range_end_exclusive'] = offset+length
        for k in ('begin','end','terminal','segments','drain','native_seen'):
            s.pop(k,None)
        s['gaps'] = sorted(s['gaps'])
        flags.update(s['gaps'])
        if tid is not None and s['tid']!=tid:
            continue
        if f:
            counts['forensic_ids'] += 1
        counts['ids'] += 1
        counts[path] += 1
        if path in ('READ','WRITE'):
            direction = 'H2D' if path=='READ' else 'D2H'
            counts[direction] += max(0,s.get('copies',0))
            counts[direction+'_bytes'] += max(0,s.get('bytes',0))
        if 'native_mismatch' in s:
            counts['native_mismatch'] += max(0,s['native_mismatch'])
        for k in OPTIONAL:
            if k in s:
                counts[k] += max(0,s[k])
                counts[k+'_ids'] += 1
        for k in ('copies','bytes','linked','linked_bytes','input','fill_bytes','mismatches','fill_changes',
                  'callbacks','writer_bytes','drained_segments','drained_bytes','missing_drains'):
            counts[k] += max(s.get(k,0),0)
        if path == 'READ':
            filled, size = s.get('fill_bytes',-1), s.get('input',-1)
            if s.get('fill_history_limit'):
                counts['fill_history_limit_reads'] += 1
            if 0 <= filled <= size and size > 0 and 'duplicate_input' not in s['gaps']:
                counts['fill_complete_reads' if filled == size else 'fill_partial_reads'] += 1
                counts['fill_missing_bytes'] += size - filled
                counts['fill_known_input_bytes'] += size
                counts['fill_checked_bytes'] += filled
            else:
                counts['fill_unknown_reads'] += 1
        failed = 'native_failure' in s or s.get('jni_ok')==0
        bad = bool(s['mismatches'] or s.get('native_mismatch',0)>0)
        if failed:
            counts['native_failure_ids'] += 1
            if not bad:
                counts['native_failure_without_observed_mismatch'] += 1
        if s['gaps']:
            counts['incomplete_ids'] += 1
        if bad or failed or f or s.get('fill_changes') or tid is not None or (s['gaps'] and len(details)<25):
            details.append(s)
    if total is not None:
        if any(number(total,k) != native[k] for k in ('H2D','H2D_bytes','D2H','D2H_bytes','native_mismatch')):
            gaps['total_disagrees'] += 1
        if number(total,'native_incomplete',-1)!=0:
            gaps['native_incomplete'] += 1
    if not counts['ids']:
        gaps['no_matching_ids'] += 1
    if counts['READ']:
        for name in ('fill_history_limit_reads','fill_complete_reads','fill_partial_reads','fill_unknown_reads'):
            counts.setdefault(name,0)
        if counts['fill_known_input_bytes']:
            counts['fill_coverage_pct'] = 100.0 * counts['fill_checked_bytes'] / counts['fill_known_input_bytes']
    forensic_note = ('FORENSIC status=ok means the diagnostic completed on a mismatched H2D copy. '
                     'relative and recopy_diff are copy-relative byte offsets. recopy_diff=-1 applies '
                     'only to the captured chunk. input_offset indexes the logical input. '
                     'Other offsets below refer to MISMATCH markers. '
                     if v5 else '')
    return dict(mode='stream',tid_filter=tid,ready=ready,gpu_ready=gpu_ready, total_present=total is not None, jvm_gaps=gaps,
                jvm_id_gap_counts=flags, selected=counts, details=details,
                note=forensic_note+'First mismatch per ID in supplied log order only. Offsets denote ranges, not individual differing bytes. '
                     'after_write samples before callback, callback samples at callback. CALLBACK denotes a later change. '
                     'No observed mismatch does not prove correctness. Fill changes may be legitimate. '
                     'Up to 25 gap-only examples unless filtered.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tid', type=int)
    p.add_argument('logs',nargs='*',help='Oldest first, default stdin')
    args = p.parse_args()
    def stream():
        if not args.logs:
            yield from sys.stdin
        for file in args.logs:
            with open(file,encoding='utf8',errors='replace') as f:
                yield from f
    try:
        print(json.dumps(run(stream(),args.tid),indent=2))
    except (OSError,ValueError):
        sys.exit('Failed to read ordered input.')
