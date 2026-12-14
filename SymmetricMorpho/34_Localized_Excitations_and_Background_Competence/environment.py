# -*- coding: utf-8 -*-
"""Record actual local analysis dependencies without scientific execution."""
import platform
import numpy
import scipy
import torch
import matplotlib
from common import write


if __name__=='__main__':
  write('analysis_environment.json',dict(python=platform.python_version(),numpy=numpy.__version__,
    scipy=scipy.__version__,torch=torch.__version__,matplotlib=matplotlib.__version__,platform=platform.platform()))
