"""Preview approvals identify exact verified media; legacy sessions stay explicit."""
import copy

import pytest
from fastapi.testclient import TestClient
import render_recovery as recovery
from test_boundary_specification import passage
from test_preview_vertical_slice import previews


@pytest.mark.parametrize('lane', ['short', 'highlight'])
@pytest.mark.parametrize('supplied', [{}, {'media_revision': None}, {'media_revision': ''}])
def test_preview_approval_requires_revision_without_owner_writes(previews, lane, supplied):
    p = previews
    recovery.generate_preview('request', lane, 0, p['source'])
    base = '/api/ripped-shorts/review/' + p['token']
    with TestClient(p['app']) as client:
        item = client.get(base).json()['clips'][0]
        before = copy.deepcopy(p['read']())
        response = client.post(base + '/clip/' + item['asset_id'], json={
            'choice': 'approve', 'version': 0, 'playback_verified': True,
            'framing_verified': True, **supplied})
        assert response.status_code == 409
        assert 'revision' in response.json()['detail'].lower()
        assert p['read']() == before


@pytest.mark.parametrize('lane', ['short', 'highlight'])
def test_preview_current_revision_succeeds_but_stale_revision_preserves_state(previews, lane):
    p = previews
    recovery.generate_preview('request', lane, 0, p['source'])
    base = '/api/ripped-shorts/review/' + p['token']
    with TestClient(p['app']) as client:
        item = client.get(base).json()['clips'][0]
        body = dict(choice='approve', version=0, playback_verified=True, framing_verified=True)
        before = copy.deepcopy(p['read']())
        assert client.post(base + '/clip/' + item['asset_id'], json={
            **body, 'media_revision': 'previous-render'}).status_code == 409
        assert p['read']() == before
        response = client.post(base + '/clip/' + item['asset_id'], json={
            **body, 'media_revision': item['media_revision']})
        assert response.status_code == 200, response.text
        saved = p['read']()['website_clip_reviews'][item['asset_id']]
        assert saved['media_revision'] == item['media_revision']
        assert not p['read']().get('schedule_requested_at')
