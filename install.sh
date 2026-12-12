#!/usr/bin/env bash
set -euo pipefail
ace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"${ACE_PYTHON:-python}" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11 in the ace environment"'
"${ACE_PYTHON:-python}" -m pip install -r "$ace_root/requirements.txt"
"${ACE_PYTHON:-python}" -m pip check
printf '%s\n' 'Dependencies installed. Configure .env, then see README.md for running.'
