"""Deterministic trust-boundary properties; no provider/media calls or new dependency."""
import copy
import itertools
import json
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import selection_specs as spec

class SelectorContractTests(unittest.TestCase):
    def candidate(self,**values):return dict(start=0,end=200,reason='Complete explanation.',**values)
    def response(self,value):return types.SimpleNamespace(json=lambda:value)
    def envelope(self,value):return {'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]}
    def test_numeric_missingness_aliases_and_idempotence(self):
        for raw,state,available in (({},'missing',False),({'score':None},'null',False),({'score':0},'available',True),({'score_total':'92'},'available',True)):
            with self.subTest(raw=raw):
                original={'clips':[self.candidate(**raw)]};before=copy.deepcopy(original)
                result=spec.selector_result(original);clip=result['segments'][0]
                self.assertEqual(clip['score_state'],state);self.assertEqual(clip['ai_score_available'],available)
                self.assertEqual(result,spec.selector_result(result));self.assertEqual(original,before)
                self.assertEqual(clip['score'],float(raw.get('score',raw.get('score_total'))) if available else None)
    def test_adversarial_fields_preserve_valid_siblings_and_coverage(self):
        invalid=[None,[],{},True,False,'', 'private words', float('nan'),float('inf'),-1]
        for field,value in itertools.product(('start','end','score'),invalid):
            bad=self.candidate();bad[field]=value
            # Null/missing score is permitted; start0 valid, end must exceed start.
            valid=field=='score' and value is None
            with self.subTest(field=field,value=repr(value)):
                if valid:continue
                result=spec.selector_result({'segments':[self.candidate(score=88),bad]})
                self.assertEqual(len(result['segments']),1)
                self.assertFalse(result['discovery_complete']);self.assertEqual(len(result['candidate_errors']),1)
                self.assertEqual(result,spec.selector_result(result))
                self.assertNotIn('private words',json.dumps(result['candidate_errors']))
    def test_collection_corruption_cannot_be_editorial_empty(self):
        for value in (None,[],{},False,{'segments':None},{'clips':{}},{'segments':'[]'}):
            with self.subTest(value=value),self.assertRaises(spec.SelectorValidationError):spec.selector_result(value)
        result=spec.selector_result({'segments':[]});self.assertTrue(result['discovery_complete']);self.assertEqual(result['segments'],[])
    def test_identity_conflict_invalidates_entire_operation(self):
        with self.assertRaises(spec.SelectorValidationError) as error:
            spec.selector_result({'segments':[self.candidate(),self.candidate(source_video_id='other')]},expected_identity={'source_video_id':'expected'})
        self.assertEqual(error.exception.diagnostics['category'],'SOURCE_IDENTITY_MISMATCH')
    def test_timing_precision_duration_and_no_unit_guessing(self):
        result=spec.selector_result({'segments':[dict(start='1.0000226757369615',duration='0.02',score=None)]})
        clip=result['segments'][0];self.assertEqual(clip['start'],1.0000226757369615)
        self.assertEqual(clip['end'],clip['start']+.02)
        with self.assertRaises(spec.SelectorValidationError):spec.selector_result({'segments':[self.candidate(timestamp_unit='milliseconds')]})
        with self.assertRaises(spec.SelectorValidationError):spec.selector_result({'segments':[dict(start=5,end=5)]})
    def test_unknown_semantic_reference_is_not_invented(self):
        result=spec.selector_result({'segments':[self.candidate(setup_units=[0],payoff_units=[1]),self.candidate(payoff_units=[99])]},known_references={0,1})
        self.assertEqual(len(result['segments']),1);self.assertEqual(result['candidate_errors'][0]['category'],'SEMANTIC_EVIDENCE_REFERENCE_INVALID')
    def test_provider_envelope_matrix_retains_evidence_before_failure(self):
        evidence=[]
        ledger=types.SimpleNamespace(record=lambda kind,key,payload:evidence.append((kind,key,payload)))
        cases=[None,[],{}, {'choices':[]},{'choices':[None]},{'choices':[{'message':None}]},
            {'choices':[{'message':{'content':None}}]}, {'choices':[{'message':{'content':'{'}}]},
            {'choices':[{'message':{'refusal':'private refusal'}}]},
            {'choices':[{'message':{'content':'{}'},'finish_reason':'length'}]}]
        with patch.dict(sys.modules,{'production_intelligence':ledger}):
            for envelope in cases:
                with self.subTest(envelope=envelope),self.assertRaises(spec.SelectorValidationError) as error:
                    spec.provider_payload(self.response(envelope),'fixture')
                self.assertTrue(error.exception.diagnostics['response_evidence_id'].startswith('provider-response:'))
            self.assertEqual(len(evidence),len(cases))
    def test_success_and_repeated_evidence_are_deduplicated_and_redacted(self):
        ledger=Mock();raw={'api_key':'secret-value','choices':[{'message':{'content':json.dumps({'segments':[],'access_token':'private-token'})}}]}
        with patch.dict(sys.modules,{'production_intelligence':types.SimpleNamespace(record=ledger)}):
            a=spec.provider_payload(self.response(raw),'fixture');b=spec.provider_payload(self.response(raw),'fixture')
        self.assertEqual(a[0]['segments'],[]);self.assertEqual(a[2],b[2])
        private=json.dumps(ledger.call_args.args[2]);self.assertNotIn('secret-value',private);self.assertNotIn('private-token',private)
    def test_oversized_responses_are_bounded_without_claiming_complete_capture(self):
        ledger=Mock()
        with patch.dict(sys.modules,{'production_intelligence':types.SimpleNamespace(record=ledger)}):
            spec.provider_evidence({'choices':[{'message':{'content':'x'*200000}}]},'fixture')
        payload=ledger.call_args.args[2];self.assertTrue(payload['truncated']);self.assertLess(len(json.dumps(payload).encode()),65536)
    def test_historical_nullable_score_response_replay(self):
        result=spec.selector_result({'segments':[dict(start=0,end=200,score=None),dict(start=250,end=450,score=None),dict(start=500,end=700,score=92)]})
        self.assertEqual([x['score'] for x in result['segments']],[None,None,92]);self.assertTrue(result['discovery_complete'])

    def test_optional_usage_shape_cannot_destroy_successful_content(self):
        import production_intelligence as pi
        for details in (None, [], 'invalid', True, {'cached_tokens':False}, {'cached_tokens':-1}, {'cached_tokens':float('nan')}):
            with self.subTest(details=repr(details)):
                result=pi.prompt_evidence('existing','prompt','16:9',usage={'prompt_tokens':12,'prompt_tokens_details':details})
                self.assertEqual(result['provider_usage'],{'prompt_tokens':12})

    def test_source_identity_is_supplied_without_degrading_transcript(self):
        speech=[{'start':0,'end':20,'text':'Complete.','words':[{'word':'Complete.','start':0,'end':20}],'speaker':'A'}]
        original=copy.deepcopy(speech)
        values=spec.source_selector_segments(speech,{'source_video_id':'actual-source'})
        self.assertEqual(speech,original);self.assertEqual(values[0],{**original[0],'video_id':'actual-source'})
        with self.assertRaises(spec.SelectorValidationError):spec.source_selector_segments([{**speech[0],'video_id':'other'}],{'source_video_id':'actual-source'})

if __name__=='__main__':unittest.main()
