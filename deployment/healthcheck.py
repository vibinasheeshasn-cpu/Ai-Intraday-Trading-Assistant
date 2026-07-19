import sys
import urllib.request
import urllib.error

try:
    response = urllib.request.urlopen("http://localhost:8000/health", timeout=3)
    if response.status == 200:
        sys.exit(0)
    else:
        sys.exit(1)
except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
    sys.exit(1)
