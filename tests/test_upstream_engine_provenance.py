"""Verify exact pinned sources before engine integration; this is not runtime acceptance."""
import hashlib,json
from pathlib import Path

def test_direct_engine_sources_match_the_reviewed_pin():
    root=Path(__file__).resolve().parents[1]/'autoclip_components/upstream_studio'
    manifest=json.loads((root/'PROVENANCE.json').read_text(encoding='utf-8'))
    assert manifest['commit']=='45eea05a804e602d0da72098438de5039577762a'
    assert len(manifest['files'])>=20
    for entry in manifest['files']:
        assert hashlib.sha256((root/entry['file']).read_bytes()).hexdigest()==entry['sha256'],entry['file']
    assert (root/'LICENSE').is_file()
