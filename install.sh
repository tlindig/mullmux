#!/usr/bin/env bash
# Render the systemd user unit for this checkout and (re)start the service.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unit_src="$project_dir/mullmux.service"
unit_dst="$HOME/.config/systemd/user/mullmux.service"
bin_dir="$HOME/.local/bin"
link="$bin_dir/mullmux"

test -f "$project_dir/mullmux.py" || {
    echo "mullmux.py not found next to install.sh" >&2
    exit 1
}
command -v python3 >/dev/null || {
    echo "python3 not found" >&2
    exit 1
}

chmod +x "$project_dir/mullmux.py"
mkdir -p "$bin_dir"
if [ -e "$link" ] && [ ! -L "$link" ]; then
    echo "warning: $link exists and is not a symlink; leaving it unchanged" >&2
else
    ln -sfn "$project_dir/mullmux.py" "$link"
fi

mkdir -p "$(dirname "$unit_dst")"
sed "s|__PROJECT_DIR__|$project_dir|g" "$unit_src" >"$unit_dst"

systemctl --user daemon-reload
systemctl --user enable mullmux.service
systemctl --user restart mullmux.service
systemctl --user --no-pager status mullmux.service
