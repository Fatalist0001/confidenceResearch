"""Kaggle CLI wrapper. Reads the ignored local token without printing credentials.

python kaggle/hotpotqa_pair/remote.py quota
python kaggle/hotpotqa_pair/remote.py kernels status owner/kernel
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    for line in (ROOT / '.env').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('KAGGLE_API_TOKEN='):
            os.environ['KAGGLE_API_TOKEN'] = line.split('=', 1)[1].strip().strip('\"\'')
    if not os.environ.get('KAGGLE_API_TOKEN'):
        raise SystemExit('KAGGLE_API_TOKEN not configured')
    from kaggle.cli import main as kaggle_main
    kaggle_main()


if __name__ == '__main__':
    main()
