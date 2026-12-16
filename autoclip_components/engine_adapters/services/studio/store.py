from autoclip_components.engine_context import current
def directory(project_id):
 if project_id!='asset':raise ValueError('Render source identity mismatch')
 return current().directory
def read(project_id):raise RuntimeError('Use the Ripped SQLite revision ledger')
def change(*args,**kwargs):raise RuntimeError('Use the Ripped SQLite revision ledger')
