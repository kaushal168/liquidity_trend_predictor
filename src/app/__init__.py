"""Top-level package for liquidity_trend_predictor."""
import os, sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(CURRENT_DIR))

from base.api_caller import ApiCaller

__author__ = (
    """Kaushal Baid,..."""
)
__appname__ = "liquidity_trend_predictor"
__email__ = "<kaushalbaid16@gmail.com>"
__version__ = "0.1.0"


__all__ = [__version__, __appname__, __email__, "ApiCaller"]