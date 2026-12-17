"""Namespaced, manifest-checked imports of the pinned AutoClip engine.

Only absolute import names are adapted. No top-level `backend` alias, upstream
application startup, project database, installer or publishing service is loaded.
"""
import ast,hashlib,importlib.abc,importlib.util,json,sys
from pathlib import Path
PREFIX='autoclip_components.upstream_studio.backend'
ROOT=Path(__file__).parent/'upstream_studio'
ADAPTERS=Path(__file__).parent/'engine_adapters'
class _Imports(ast.NodeTransformer):
 def visit_ImportFrom(self,node):
  if node.module=='backend' or (node.module or '').startswith('backend.'):
   node.module=PREFIX+node.module[len('backend'):]
  return node
 def visit_Import(self,node):
  for alias in node.names:
   if alias.name.startswith('backend.'):
    if not alias.asname:raise ImportError('Unadapted bare backend import: '+alias.name)
    alias.name=PREFIX+alias.name[len('backend'):]
  return node
class _Loader(importlib.abc.Loader):
 def __init__(self,path,digest=None):self.path,self.digest=path,digest
 def create_module(self,spec):return None
 def exec_module(self,module):
  data=self.path.read_bytes()
  if self.digest and hashlib.sha256(data).hexdigest()!=self.digest:raise ImportError('Pinned engine source integrity mismatch')
  module.__file__=str(self.path)
  tree=ast.parse(data,filename=str(self.path));tree=ast.fix_missing_locations(_Imports().visit(tree))
  exec(compile(tree,str(self.path),'exec'),module.__dict__)
class _Finder(importlib.abc.MetaPathFinder):
 def __init__(self):self.files={e['file']:e['sha256'] for e in json.loads((ROOT/'PROVENANCE.json').read_text())['files']}
 def find_spec(self,fullname,path=None,target=None):
  if fullname!=PREFIX and not fullname.startswith(PREFIX+'.'):return None
  rel=fullname[len(PREFIX):].lstrip('.').replace('.','/')
  if rel=='services/original_publish_export':
   key='backend/services/publish_export.py'
   return importlib.util.spec_from_loader(fullname,_Loader(ROOT/key,self.files[key]))
  if rel=='services/studio/original_audio':
   key='backend/services/studio/audio.py'
   return importlib.util.spec_from_loader(fullname,_Loader(ROOT/key,self.files[key]))
  if rel=='services/studio/original_caption_appearance':
   key='backend/services/studio/caption_appearance.py'
   return importlib.util.spec_from_loader(fullname,_Loader(ROOT/key,self.files[key]))
  if rel=='services/studio/original_packaging_render':
   key='backend/services/studio/packaging_render.py'
   return importlib.util.spec_from_loader(fullname,_Loader(ROOT/key,self.files[key]))
  if rel=='services/studio/framing_parts/original_speaker_tracking':
   key='backend/services/studio/framing_parts/speaker_tracking.py'
   return importlib.util.spec_from_loader(fullname,_Loader(ROOT/key,self.files[key]))
  adapter=ADAPTERS/(rel+'.py');original=ROOT/'backend'/(rel+'.py')
  if rel and adapter.is_file():return importlib.util.spec_from_loader(fullname,_Loader(adapter))
  key='backend/'+rel+'.py'
  if key in self.files:return importlib.util.spec_from_loader(fullname,_Loader(original,self.files[key]))
  folder=ROOT/'backend'/rel
  if folder.is_dir() or (ADAPTERS/rel).is_dir():
   spec=importlib.util.spec_from_loader(fullname,loader=None,is_package=True);spec.submodule_search_locations=[];return spec
  raise ImportError('AutoClip application dependency is outside the engine boundary: '+rel)
def install():
 if not any(isinstance(x,_Finder) for x in sys.meta_path):sys.meta_path.insert(0,_Finder())
