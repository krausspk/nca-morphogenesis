"""Record actual simulation or analysis library environment."""
import argparse
import platform
import sys
import numpy
import matplotlib
import torch
from prepare import write

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--name',required=True);args=p.parse_args()
  write(args.name,dict(python=sys.version,platform=platform.platform(),numpy=numpy.__version__,matplotlib=matplotlib.__version__,torch=torch.__version__))
