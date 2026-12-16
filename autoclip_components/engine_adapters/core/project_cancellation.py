import subprocess
from autoclip_components.engine_context import current
class JobStopped(RuntimeError):pass
class ProjectDeleted(JobStopped):pass
class ServiceRestarted(JobStopped):pass
def checkpoint(project_id):
 if project_id!='asset':raise ValueError('Render source identity mismatch')
 current().checkpoint()
def run(command,**kwargs):
 checkpoint('asset');kwargs.pop('progress_path',None)
 result=subprocess.run(command,**kwargs)
 if result.returncode and str(command[0])==current().ffmpeg:
  detail=result.stderr or '';detail=detail.decode('utf-8',errors='replace') if isinstance(detail,bytes) else str(detail)
  current().diagnostics.update(code=result.returncode,stderr=detail.strip()[-2000:])
 checkpoint('asset');return result
