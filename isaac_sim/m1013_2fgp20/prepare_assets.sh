#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -x "$1/kit/kit" ]]; then
    echo "Usage: bash prepare_assets.sh /path/to/isaacsim" >&2
    exit 2
fi

scene_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
isaac_dir="$(cd -- "$1" && pwd)"
vendor="$scene_dir/vendor"
mkdir -p "$vendor"

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

# 원본 CAD와 로봇 USD는 사용자의 로컬에 준비한다.
if [[ ! -s "$vendor/m1013.usd" ]]; then
    curl --fail --location --silent --show-error \
        "https://raw.githubusercontent.com/DoosanRobotics/doosan-robot2/b96664091f180ac9984473696aa9159adf98289b/dsr_description2/usd/m1013.usd" \
        -o "$work/m1013.usd"
    mv -- "$work/m1013.usd" "$vendor/m1013.usd"
fi
if [[ ! -s "$vendor/2FGP20.usd" ]]; then
    launcher="$(find "$isaac_dir/extscache" -path '*/omni/kit/converter/hoops/process/launch_hoops_app.py' -print -quit)"
    if [[ -z "$launcher" ]]; then
        echo "Isaac Sim CAD converter extension is missing (omni.kit.converter.hoops)." >&2
        exit 1
    fi
    curl --fail --location --silent --show-error \
        "https://onrobot.com/storage/316_2fgp20_tool.step" -o "$work/2fgp20_tool.step"
    printf '{}\n' > "$work/hoops.json"
    "$isaac_dir/kit/kit" --no-window --ext-folder "$isaac_dir/extscache" \
        --enable omni.kit.converter.hoops_core --/app/quitAfter=1200 \
        --exec "\"$launcher\" --config-path \"$work/hoops.json\" --input-path \"$work/2fgp20_tool.step\" --output-path \"$work/2FGP20.usd\""
    test -s "$work/2FGP20.usd"
    mv -- "$work/2FGP20.usd" "$vendor/2FGP20.usd"
fi
printf 'Open in Isaac Sim: %s\n' "$scene_dir/m1013_2fgp20.usda"
