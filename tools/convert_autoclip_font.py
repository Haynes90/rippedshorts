"""Reproduce the committed font from pinned AutoClip subsets; build-only tool.

Requires the separately authorized fonttools==4.69.1 and brotli==1.2.1.
Neither is a production dependency. Does not fetch files or install anything.
"""
import argparse,hashlib,json,tempfile
from pathlib import Path

def convert(source_root,manifest_path,output):
    import fontTools,brotli
    from fontTools.ttLib import TTFont
    from fontTools.merge import Merger
    if fontTools.__version__!='4.69.1' or brotli.__version__!='1.2.1':raise ValueError('Use the reviewed isolated build-tool versions')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'));asset=manifest['derived_assets'][0]
    if asset['pin']!=manifest['commit']:raise ValueError('Font pin differs from engine pin')
    with tempfile.TemporaryDirectory(prefix='autoclip-font-build-') as scratch:
        paths=[]
        for index,entry in enumerate(asset['sources']):
            source=(source_root/entry['source']).resolve();source.relative_to(source_root.resolve())
            if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Pinned font subset identity changed')
            font=TTFont(source,recalcTimestamp=False)
            if 'fvar' in font or font['OS/2'].usWeightClass!=900:raise ValueError('Pinned font contract changed')
            font.flavor=None;path=Path(scratch)/(str(index)+'.ttf');font.save(path);paths.append(str(path))
        merged=Merger().merge(paths);merged.recalcTimestamp=False
        # Merger assigns wall-clock head dates; preserve the reviewed font metadata.
        merged['head'].created=asset['head']['created'];merged['head'].modified=asset['head']['modified']
        built=Path(scratch)/'serif.ttf';merged.save(built)
        if hashlib.sha256(built.read_bytes()).hexdigest()!=asset['sha256']:raise ValueError('Converted font is not byte-identical to the reviewed asset')
        output.write_bytes(built.read_bytes())
    return asset['sha256']

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source-root',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();manifest=Path(__file__).resolve().parents[1]/'autoclip_components/upstream_studio/PROVENANCE.json'
    print(convert(args.source_root,manifest,args.output))
