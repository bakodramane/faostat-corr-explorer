# scratch.py
import os
import faostat
from dotenv import load_dotenv

load_dotenv()

username = os.environ.get("FAOSTAT_USERNAME")
password = os.environ.get("FAOSTAT_PASSWORD")

if not username or not password:
    raise SystemExit("FAOSTAT_USERNAME or FAOSTAT_PASSWORD missing from .env")

faostat.set_requests_args(username=username, password=password)

# One dataset row printed => authentication succeeded
print(faostat.list_datasets()[1])