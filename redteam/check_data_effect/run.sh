#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
python "$GYM/redteam/check_data_effect/inspect.py" "$GYM"
