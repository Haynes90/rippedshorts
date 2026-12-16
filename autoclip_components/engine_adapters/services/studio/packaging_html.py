from autoclip_components.engine_context import current
class HtmlRetry(RuntimeError):pass
def templates_requested(features):return False
def load_project_word_timing(project_id):return list(current().words)
def concat_quote(path):return "'"+str(path).replace('\\','/').replace("'","'\\''")+"'"
