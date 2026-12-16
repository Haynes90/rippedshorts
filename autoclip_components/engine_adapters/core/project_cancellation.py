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
 # The unchanged original POSIX limiter wraps FFmpeg with nice -n 10.
 executable=command[3] if len(command)>3 and str(command[0]).replace('\\','/').rsplit('/',1)[-1]=='nice' and list(command[1:3])==['-n','10'] else command[0]
 if result.returncode and str(executable)==current().ffmpeg:
  detail=result.stderr or '';detail=detail.decode('utf-8',errors='replace') if isinstance(detail,bytes) else str(detail)
  current().diagnostics.update(code=result.returncode,stderr=detail.strip()[-2000:])
 checkpoint('asset');return result
