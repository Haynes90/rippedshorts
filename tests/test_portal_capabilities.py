"""Keep the portal register discoverable and its component/test links valid."""
import json
from pathlib import Path


def test_portal_capability_register_links_existing_contracts_and_tests():
    root=Path(__file__).resolve().parents[1]
    register=json.loads((root/'docs/portal/capabilities.json').read_text())
    assert register['schema_version']==1
    capabilities=register['capabilities'];assert len(capabilities)>=20
    assert len({c['id'] for c in capabilities})==len(capabilities)
    for capability in capabilities:
        assert all(capability.get(k) for k in ('id','capability','intended_behavior','implementation','upstream','downstream','acceptance_criteria','tests','last_verified_deployment','verification_status','limitations'))
        for path in capability['implementation']+capability['tests']:
            assert (root/path).is_file(),(capability['id'],path)
    required={'P03','P04','P06','P08','P09','P12','P18','P21','P22','P23'}
    assert required <= {c['id'] for c in capabilities if c.get('change_impact') and 'tests/test_portal_studio.py' in c['tests']}
    assert 'docs/portal' in (root/'AGENTS.md').read_text()
    assert 'portal-browser' in (root/'.github/workflows/portal-regression.yml').read_text()
