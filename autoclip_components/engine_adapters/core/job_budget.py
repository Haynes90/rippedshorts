from contextlib import nullcontext
class JobDurationExceeded(RuntimeError):pass
def pause_clip_job_budget():return nullcontext()
def budget_expired():return False
def clip_job_active():return False
def clip_job_read_timeout(*args):return None
def clip_step_budget(*args,**kwargs):raise RuntimeError('Provider operations are not permitted in the visual engine')
