import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from score_puzzle_episodes_v2 import score

class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.expected = self.root / 'test.jsonl'
        self.rows = [dict(task_id='task'+str(i), split='test', source_group='group'+str(i),
                          map_hash='map'+str(i), seed=i, kind='frozen_lake', config={}, observation='map') for i in range(4)]
        self.write(self.expected, self.rows)
        self.events = sum([self.attempt(i, 'r'+str(i), i%2==0) for i in range(4)], [])
        self.raw = self.root / 'worker.jsonl'
    def write(self, path, rows):
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def attempt(self, i, rid, success):
        base = dict(request_id=rid,task_id='task'+str(i))
        return [dict(base,event='start',instance=copy.deepcopy(self.rows[i]),max_turns=10),
                dict(base,event='end',success=success,reward=float(success),reason='success' if success else 'invalid_action')]
    def run_score(self, events=None):
        self.write(self.raw, self.events if events is None else events)
        return score(self.expected, [self.raw], max_turns=10, expected_count=4, bootstrap_samples=100)
    def test_complete(self):
        result=self.run_score()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['success_rate'],.5)
        self.assertEqual(result['bootstrap']['groups'],4)
        self.assertEqual(len(result['raw_inputs'][0]['sha256']),64)
    def test_missing_fixed_denominator(self):
        result=self.run_score(self.events[:-2])
        self.assertEqual((result['denominator'],result['unresolved']),(4,1))
        self.assertEqual((result['success_lower_bound'],result['success_upper_bound']),(.5,.75))
        self.assertIsNone(result['success_rate']);self.assertIsNone(result['bootstrap'])
    def test_retry_not_selected(self):
        result=self.run_score(self.events+self.attempt(0,'retry',False))
        self.assertEqual(result['tasks'][0]['issues'],['multiple_requests_unresolved'])
        self.assertEqual((result['success_lower_bound'],result['success_upper_bound']),(.25,.5))
    def test_infrastructure_error(self):
        events=copy.deepcopy(self.events)
        events[-1]={'event':'infrastructure_error','task_id':'task3','request_id':'r3','error':'backend failed'}
        result=self.run_score(events)
        self.assertEqual(result['unresolved'],1)
        self.assertIn('infrastructure_error',result['tasks'][3]['issues'])
    def test_missing_terminal(self):
        result=self.run_score(self.events[:-1])
        self.assertIn('terminal_count_0',result['tasks'][3]['issues'])
    def test_frozen_instance_mismatch(self):
        events=copy.deepcopy(self.events);events[0]['instance']['map_hash']='wrong'
        self.assertIn('instance_mismatch_map_hash',self.run_score(events)['tasks'][0]['issues'])
    def test_invalid_reward(self):
        events=copy.deepcopy(self.events);events[1]['reward']=0
        self.assertIn('invalid_terminal_reward',self.run_score(events)['tasks'][0]['issues'])
    def test_unknown_and_missing_request(self):
        events=self.events+[dict(event='end',task_id='alien',request_id='alien'),dict(event='start',task_id='task0')]
        result=self.run_score(events)
        self.assertEqual(result['status'],'incomplete')
        self.assertEqual(len(result['unknown_requests']),1)
        self.assertEqual(len(result['malformed_events']),1)
        self.assertIsNone(result['success_rate'])
    def test_duplicate_expected_rejected(self):
        self.write(self.expected,self.rows+[self.rows[0]])
        with self.assertRaises(ValueError): self.run_score()
    def test_wrong_count_or_split_rejected(self):
        self.write(self.raw,self.events)
        with self.assertRaises(ValueError): score(self.expected,[self.raw],max_turns=10)
        self.rows[0]['split']='dev';self.write(self.expected,self.rows)
        with self.assertRaises(ValueError): self.run_score()
    def test_duplicate_terminal_unresolved(self):
        result=self.run_score(self.events+[self.events[1]])
        self.assertIn('terminal_count_2',result['tasks'][0]['issues'])
    def test_wrong_or_missing_horizon(self):
        for horizon in (40, None, True):
            events=copy.deepcopy(self.events)
            if horizon is None:
                del events[0]['max_turns']
            else:
                events[0]['max_turns']=horizon
            result=self.run_score(events)
            self.assertEqual(result['max_turns'],10)
            self.assertIn('missing_or_mismatched_max_turns',result['tasks'][0]['issues'])
            self.assertEqual(result['status'],'incomplete')
    def test_invalid_horizon_argument(self):
        self.write(self.raw,self.events)
        for horizon in (0,-1,True,10.0,None):
            with self.assertRaises(ValueError):
                score(self.expected,[self.raw],max_turns=horizon,expected_count=4)
    def test_invented_terminal_reason(self):
        events=copy.deepcopy(self.events)
        events[3]['reason']='invented_failure'
        result=self.run_score(events)
        self.assertIn('invalid_terminal_reason',result['tasks'][1]['issues'])
        self.assertEqual(result['status'],'incomplete')
    def test_cli_exclusive_output(self):
        self.write(self.raw,self.events)
        output=self.root/'score.json'
        command=[sys.executable,str(Path(__file__).with_name('score_puzzle_episodes_v2.py')),'--expected',str(self.expected),'--raw',str(self.raw),'--output',str(output),'--max-turns','10','--expected-count','4','--bootstrap-samples','20']
        first=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertEqual(first.returncode,0,first.stderr)
        saved=output.read_bytes()
        second=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertNotEqual(second.returncode,0)
        self.assertEqual(saved,output.read_bytes())

    def test_no_raw_logs_counts_every_expected_task(self):
        result=score(self.expected, [], max_turns=10, expected_count=4)
        self.assertEqual((result['status'],result['denominator'],result['unresolved']),('incomplete',4,4))
        self.assertEqual((result['success_lower_bound'],result['success_upper_bound']),(0.0,1.0))
        self.assertTrue(all(item['issues']==['absent'] for item in result['tasks']))
        self.assertIsNone(result['success_rate'])
    def test_empty_raw_directory_cli(self):
        raw=self.root/'empty_raw';raw.mkdir()
        output=self.root/'absent.json'
        command=[sys.executable,str(Path(__file__).with_name('score_puzzle_episodes_v2.py')),'--expected',str(self.expected),'--raw',str(raw),'--output',str(output),'--max-turns','10','--expected-count','4']
        run=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertEqual(run.returncode,2,run.stderr)
        self.assertEqual(json.loads(output.read_text())['unresolved'],4)

if __name__=='__main__': unittest.main()
