"""只用随包 A4–A15 审计配比/Loss，生成可重新拟合配比模型的配对表。"""
import _bootstrap
import argparse
from q1 import runtime as rt
from q1.audit import audit_mixtures

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='real_attachments/A_data_value')
    parser.add_argument('--output-dir', default='runs/mixture_reproduction')
    args = parser.parse_args()
    rt.configure(data_dir=args.data_dir, output_dir=args.output_dir)
    rt.prepare_output()
    pairs = audit_mixtures()
    print('Prepared mixture/Loss pairs:', ', '.join(pairs))
    print('This is the mixture branch only; quality-text audit was not run.')
