#!/bin/bash
# Installs a verified ntransformer binary at the stable path the on-demand server unit runs
# (~/.config/systemd/user/qwen38-ntransformer.service: ExecStart=%h/.local/lib/ntransformer/ntransformer).
#
# usage: scripts/deploy.sh <binary> <sha256>
#   <sha256>: the full sha256 (or a prefix of >= 16 hex) of the binary you verified (tests, logits
#   shas, serve E2E). The copy is refused when the binary's bytes are not those, when the worktree it
#   was built from has uncommitted changes, or when the target dir is not writable.
#   NT_DEPLOY_DIR overrides the target dir (default ~/.local/lib/ntransformer).
#
# The copy is atomic (written next to the target, then renamed), so a running server keeps its old
# inode; it takes the new binary at its next start. The previous binary stays as ntransformer.prev.
# Records ntransformer.sha256 (sha256sum format) and appends a line to deploy.log: time, sha256, the
# worktree's HEAD and branch at deploy time (the tree is clean then), the source binary.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <binary> <sha256>" >&2; exit 2; }
bin=$(readlink -f "$1")
want=$2
dir=${NT_DEPLOY_DIR:-$HOME/.local/lib/ntransformer}
[ -x "$bin" ] || { echo "deploy: $bin is not an executable" >&2; exit 2; }
[ ${#want} -ge 16 ] || { echo "deploy: give at least 16 hex of the verified sha256" >&2; exit 2; }
have=$(sha256sum "$bin" | cut -d' ' -f1)
[ "${have#"$want"}" != "$have" ] || { echo "deploy: $bin is $have, not the verified $want" >&2; exit 1; }
src=$(cd "$(dirname "$bin")" && git rev-parse --show-toplevel 2>/dev/null) || { echo "deploy: $bin is not inside a git worktree" >&2; exit 1; }
if [ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]; then
    echo "deploy: $src has uncommitted changes; commit them first" >&2
    exit 1
fi
commit=$(git -C "$src" rev-parse HEAD)
branch=$(git -C "$src" rev-parse --abbrev-ref HEAD)
mkdir -p "$dir"
tmp=$(mktemp "$dir/.ntransformer.XXXXXX")
trap 'rm -f "$tmp"' EXIT
cp "$bin" "$tmp"
chmod 755 "$tmp"
[ "$(sha256sum "$tmp" | cut -d' ' -f1)" = "$have" ] || { echo "deploy: copy differs from $bin" >&2; exit 1; }
[ -e "$dir/ntransformer" ] && ln -f "$dir/ntransformer" "$dir/ntransformer.prev"
mv -f "$tmp" "$dir/ntransformer"
trap - EXIT
echo "$have  ntransformer" > "$dir/ntransformer.sha256"
echo "$(date -Is) $have $commit $branch $bin" >> "$dir/deploy.log"
echo "deployed $dir/ntransformer sha256 $have (commit $commit, $branch)"
