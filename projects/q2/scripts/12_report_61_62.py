"""Generate the focused 6.1–6.2 delivery from completed Q2 stages 01–04."""
from _bootstrap import main_for  # sets src/ on sys.path and numerical thread defaults

if __name__ == '__main__':
    from q2.phase61_62 import main
    raise SystemExit(main())
