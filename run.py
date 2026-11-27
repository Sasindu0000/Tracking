"""Smart Security - start the whole system:

    python run.py

The application itself is the smart_security package (smart_security/app.py). Runtime data
(database, keys, photos, videos, backups) lives in instance/ - see README.md.
"""
from smart_security.app import main

if __name__ == "__main__":
    main()
