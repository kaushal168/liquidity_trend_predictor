import os, sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(CURRENT_DIR))
from api.__init__ import (
    __version__,
    __appname__,
    __email__,
    __author__,
)

from models import PredictionApiResponse, PredictionQueryRequest