import math
def validate_scenes(scenes,duration):
 if not scenes:raise ValueError('No validated scenes')
 for scene in scenes:
  if not all(math.isfinite(x) for x in (scene.start,scene.end,duration)) or not 0<=scene.start<scene.end<=duration:raise ValueError('Scene exceeds verified source timing')
def text_json(*args,**kwargs):raise RuntimeError('Rendering cannot invoke editorial or transcript providers')
