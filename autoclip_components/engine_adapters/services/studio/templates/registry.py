def is_html_template(value):return False
def is_valid_style(value):return value=='classic'
def get(*args):raise ValueError('Remote and HTML templates are not enabled')
def get_loaded(*args):raise ValueError('Remote and HTML templates are not enabled')
