"""只检查，不训练。--mode raw 检查从头复现；--mode snapshot 检查现有报告。"""
import _bootstrap
from q1.preflight import main

if __name__ == "__main__":
    raise SystemExit(main())
