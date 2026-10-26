"""Regenerate grouped Method 2 results or resume the original lambda sweep."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sweep',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args(); root=Path(__file__).resolve().parent/'results'
    if args.sweep:
        from week2.kl_sweep import main as sweep
        sys.argv=[sys.argv[0],'--root',str(root),'--resume','--workers',str(args.workers)]
        sweep()
    else:
        from week2.plotting import plot_and_report
        plot_and_report(root)


if __name__=='__main__': main()
