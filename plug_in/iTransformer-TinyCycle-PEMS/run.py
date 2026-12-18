"""Command-line entry point for TinyCycle-plug on PEMS."""
import sys

from tinycycle_plug.__main__ import main


if __name__ == '__main__':
    argv = sys.argv[1:]
    if argv[:1] == ['tinycycle-phase']:
        argv = argv[1:]
    main(argv)
