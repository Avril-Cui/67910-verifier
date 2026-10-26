"""Compatibility launcher; method-specific entry points own active experiments."""
import argparse


def main():
    p=argparse.ArgumentParser(description='Use week2.method1.run for selection; this launcher renders Method 2.')
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--resume',action='store_true',help='Compatibility flag; saved Method 2 data are rendered.')
    p.parse_args()
    from week2.method2.run import main as render
    import sys
    sys.argv=[sys.argv[0]]
    render()


if __name__=='__main__': main()
