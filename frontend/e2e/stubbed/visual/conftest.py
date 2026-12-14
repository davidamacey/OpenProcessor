"""Visual tests borrow the stubs of the behaviour tests beside them, so the folders of those stubs go on the path."""

import sys
from pathlib import Path


STUBBED = Path(__file__).resolve().parents[1]
for folder in (STUBBED, STUBBED / 'library'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
