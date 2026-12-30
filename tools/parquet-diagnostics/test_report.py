# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from report import run

READ = """PQA READY v=3 mode=stream jni=1a3e5eaf cudf=15243b16 cuda=12
PQA GPU_READY pid=99
PQA BEGIN id=1 path=READ tid=777
PQA INPUT id=1 bytes=99 fill_bytes=43
PQA OK dir=H2D id=1 pid=99 copy=8 phase=jni_return offset=4 len=9
PQA END id=1 path=READ jni_ok=1 copies=3 bytes=9 callbacks=0 linked=0 linked_bytes=0 native_mismatch=0 native_incomplete=0 submitted=3 pre_callback=0 at_callback=0
"""
W = 'writer='+'a'*32+'-2 tid=555 stage=218 sat=0 part=84 attempt=0'
WRITE = f"""PQA BEGIN id=2 path=WRITE tid=555
PQA MISMATCH id=2 dir=D2H copy=23 phase=after_write pid=99 len=10 offset=-1
PQA LINK id=2 dir=D2H copy=23 offset=8 len=10
WRITER_AUDIT_V1 SEG {W} seq=0 offset=0 len=31 sha256={'a9'*32}
WRITER_AUDIT_V1 END {W} seq=1 offset=31 len=0 sha256=-
PQA END id=2 path=WRITE jni_ok=1 copies=1 bytes=10 callbacks=1 linked=1 linked_bytes=10 native_mismatch=1 native_incomplete=0 pre_callback=1 at_callback=0 submitted=1
PQA OK dir=DRAIN id=2 seq=0 offset=0 len=31
"""


V5 = READ.replace('v=3', 'v=5')
V5_BAD = (V5.replace('PQA OK', 'PQA MISMATCH vma_offset=100')
          .replace('native_mismatch=0', 'native_mismatch=1'))
PROBE = 'PQA FORENSIC dir=H2D id=1 copy=8 offset=4 len=9 '
CAPTURE = (PROBE + 'status=ok relative=7 input_offset=11 vma_offset=107 '
           'chunk_offset=5 chunk_len=4 cpu=ab gpu=AC recopy=ab '
           'source_stable=1 snapshot_stable=1 recopy_diff=-1 code=0\n')


class StreamReport(unittest.TestCase):
    def test_forensic(self):
        d = run((V5_BAD + CAPTURE).splitlines())
        self.assertFalse(d['jvm_gaps'] or d['jvm_id_gap_counts'])
        self.assertEqual(d['selected']['mismatches'], 1)
        self.assertEqual(d['selected']['forensic_ids'], 1)
        f = d['details'][0]['forensic']
        self.assertTrue(f['linked'])
        self.assertEqual((f['relative'], f['input_offset'], f['vma_offset']), (7, 11, 107))
        self.assertEqual((f['cpu'], f['gpu'], f['recopy']), ('ab', 'ac', 'ab'))
        self.assertEqual((f['cpu_eq_gpu'], f['cpu_eq_recopy'], f['gpu_eq_recopy']),
                         (False, True, False))
        for same_as_gpu, retry in ((True, 'ac'), (False, '80')):
            log = V5_BAD + CAPTURE.replace('recopy=ab', 'recopy='+retry).replace('diff=-1','diff=7')
            d = run(log.splitlines())
            self.assertFalse(d['jvm_gaps'] or d['jvm_id_gap_counts'])
            self.assertEqual(d['details'][0]['forensic']['gpu_eq_recopy'], same_as_gpu)

    def test_forensic_once_per_process(self):
        bad2 = V5_BAD[V5_BAD.index('PQA BEGIN'):].replace('id=1 ', 'id=2 ').replace(
            'tid=777', 'tid=888').replace('copy=8', 'copy=9')
        for log in (V5, V5+WRITE, V5_BAD.replace('dir=H2D', 'dir=PRE_H2D'),
                    V5_BAD.replace('v=5','v=4')):
            d = run(log.splitlines())
            self.assertFalse(d['jvm_gaps'] or d['jvm_id_gap_counts'])
        self.assertIn('missing_forensic', run(V5_BAD.splitlines())['jvm_gaps'])
        d = run((V5_BAD + bad2 + CAPTURE).splitlines(), 888)
        self.assertFalse(d['jvm_gaps'] or d['jvm_id_gap_counts'])
        self.assertEqual(d['selected']['mismatches'], 1)
        self.assertNotIn('forensic', d['details'][0])
        d = run((V5_BAD + bad2 + CAPTURE*2).splitlines())
        self.assertIn('duplicate_forensic', d['jvm_gaps'])
        self.assertEqual(d['selected']['mismatches'], 2)

    def test_forensic_unavailable(self):
        for status in ('recopy_failed', 'source_changed', 'snapshot_changed',
                       'no_byte_diff', 'unavailable', 'private'):
            log = V5_BAD + PROBE + 'status='+status+' code=700 cpu=secret recopy=na extra=private'
            d = run(log.splitlines())
            self.assertIn('forensic_incomplete', d['jvm_id_gap_counts'])
            self.assertEqual(d['selected']['mismatches'], 1)
            f = d['details'][0]['forensic']
            self.assertTrue(f['linked'])
            self.assertEqual(f['code'], 700)
            self.assertNotIn('secret', json.dumps(d))
            self.assertNotIn('private', json.dumps(d))
            self.assertNotIn('cpu_eq_recopy', f)

    def test_forensic_bad_link(self):
        for original, replacement in (('copy=8','copy=7'), ('len=9','len=10'),
                                      ('offset=4','offset=5'), ('dir=H2D','dir=D2H')):
            d = run((V5_BAD + CAPTURE.replace(original, replacement)).splitlines())
            self.assertIn('unlinked_forensic', d['jvm_id_gap_counts'])
            self.assertFalse(d['details'][0]['forensic']['linked'])
        self.assertIn('unlinked_forensic', run((V5+CAPTURE).splitlines())['jvm_id_gap_counts'])

    def test_forensic_invalid_byte(self):
        for original, replacement in (('cpu=ab','cpu=secret'), ('gpu=AC','gpu=ab'),
                                      ('recopy=ab','recopy=ac'), ('relative=7','relative=9'),
                                      ('input_offset=11','input_offset=12'),
                                      ('vma_offset=107','vma_offset=100'),
                                      ('chunk_len=4','chunk_len=5'), ('diff=-1','diff=4'),
                                      ('source_stable=1','source_stable=0')):
            d = run((V5_BAD + CAPTURE.replace(original, replacement)).splitlines())
            self.assertIn('invalid_forensic', d['jvm_id_gap_counts'])
            self.assertNotIn('secret', json.dumps(d))

    def test_normal(self):
        s = READ.replace(' submitted=3 pre_callback=0 at_callback=0','')
        d = run(s.splitlines())
        self.assertFalse(d['details'] or d['jvm_id_gap_counts'] or d['jvm_gaps'])
        self.assertEqual(d['selected']['fill_bytes'],43)
        self.assertNotIn('submitted', d['selected'])

    def test_fragmentation(self):
        log = READ.replace("v=3","v=4") + ("PQA INCOMPLETE id=1 op=fill_history_limit\n"*5)
        d = run(log.splitlines())
        self.assertFalse(d["jvm_gaps"])
        a = d["selected"]
        self.assertEqual((a["fill_history_limit_reads"],a["fill_partial_reads"],a["fill_missing_bytes"]),(1,1,56))
        self.assertAlmostEqual(a["fill_coverage_pct"],4300/99)
        d = run(READ.replace("fill_bytes=43","fill_bytes=99 fill_missing_bytes=0 fill_ranges=4").splitlines())
        self.assertEqual(d["selected"]["fill_complete_reads"],1)
        self.assertEqual(d["selected"]["fill_coverage_pct"],100)
        d = run([line for line in READ.splitlines() if not line.startswith("PQA INPUT")])
        self.assertEqual(d["selected"]["fill_unknown_reads"],1)
        self.assertNotIn("fill_coverage_pct",d["selected"])

    def test_after_write(self):
        d = run((READ+WRITE).splitlines(),555)
        self.assertFalse(d['jvm_id_gap_counts'] or d['jvm_gaps'])
        self.assertEqual(d['selected']['ids'],1)
        self.assertEqual(d['selected']['pre_callback'],1)
        m = d['details'][0]['first_mismatch']
        self.assertEqual(m['phase'],'after_write')
        self.assertEqual((m['file_range_start'],m['file_range_end_exclusive']),(8,18))
        self.assertNotIn('first',m)
        self.assertNotIn('a9'*32,json.dumps(d))

    def test_at_callback(self):
        s = WRITE.replace('after_write','callback').replace('pre_callback=1 at_callback=0','pre_callback=0 at_callback=1')
        d = run((READ+s).splitlines())
        self.assertFalse(d['jvm_id_gap_counts'] or d['jvm_gaps'])
        self.assertEqual(d['details'][0]['first_d2h_mismatch']['phase'],'callback')
        self.assertEqual(d['selected']['at_callback'],1)

    def test_callback_change(self):
        s = WRITE.replace('PQA MISMATCH','PQA OK').replace('PQA LINK id=2 dir=D2H','PQA MISMATCH id=2 dir=CALLBACK')
        d = run((READ+s).splitlines())
        self.assertFalse(d['jvm_id_gap_counts'] or d['jvm_gaps'])
        self.assertEqual(d['details'][0]['first_mismatch']['dir'],'CALLBACK')
        self.assertEqual(d['details'][0]['first_callback_change']['offset'],8)

    def test_native_failure(self):
        log = READ+'PQA CHANGE dir=FILL_TO_INPUT id=1 offset=20 len=3\nPQA NATIVE_FAILURE id=1 dir=INPUT phase=readChunk'
        d = run(log.splitlines())
        self.assertEqual(d['selected']['native_failure_without_observed_mismatch'],1)
        self.assertEqual(d['selected']['fill_changes'],1)

    def test_incomplete(self):
        s = READ.replace('submitted=3','submitted=4')+'PQA INCOMPLETE id=1 op=event_not_ready code=600\n'
        d = run((s+WRITE.replace('at_callback=0','at_callback=1')).splitlines())
        self.assertTrue({'probe_incomplete','submitted_copy_count_disagrees','callback_phase_counts_disagree'} <= d['jvm_id_gap_counts'].keys())
        self.assertEqual(d['details'][0]['first_incomplete']['code'],600)

    def test_gaps(self):
        d = run((READ.replace('copies=3','copies=0')+WRITE.replace('linked=1','linked=0')).splitlines()[:-1])
        self.assertTrue({'no_verified_copy','incomplete_callback_links','missing_or_invalid_drain'} <= d['jvm_id_gap_counts'].keys())
        self.assertEqual(d['selected']['missing_drains'],1)

    def test_gpu_ready(self):
        for s in (READ.replace('PQA GPU_READY pid=99',''),READ+'PQA GPU_READY pid=99'):
            self.assertIn('missing_or_duplicate_gpu_ready',run(s.splitlines())['jvm_gaps'])

    def test_duplicate(self):
        d = run((READ+READ.replace('pid=99','pid=22')).splitlines())
        self.assertIn('duplicate_begin',d['jvm_id_gap_counts'])
        self.assertIn('mixed_or_invalid_process',d['jvm_gaps'])

    def test_total(self):
        d = run((READ+'PQA TOTAL H2D=2 D2H=0 H2D_bytes=9 D2H_bytes=0 native_mismatch=0 native_incomplete=0').splitlines())
        self.assertIn('total_disagrees',d['jvm_gaps'])
        self.assertEqual(d['selected']['H2D'],3)
        self.assertIn('no_matching_ids',run([])['jvm_gaps'])

    def test_broken(self):
        d = run(('PQA BEGIN id=1 path=private tid=999\nPQA INCOMPLETE id=1 op=secret\nPQA MISMATCH id=1 dir=secret phase=secret').splitlines())
        self.assertIn('missing_end',d['jvm_id_gap_counts'])
        self.assertNotIn('secret',json.dumps(d))
        self.assertNotIn('private',json.dumps(d))


if __name__=='__main__':
    unittest.main()
