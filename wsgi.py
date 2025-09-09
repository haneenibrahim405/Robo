import os
from django.core.wsgi import get_wsgi_application
from server import settings 

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "main")
application = get_wsgi_application()
