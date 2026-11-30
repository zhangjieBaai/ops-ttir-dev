#!/usr/bin/env bash
# Expose the historical paths recorded in frozen manifests to a single command.
set -euo pipefail
if (($# == 0)); then
    echo "Usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd -P)
flags=(--mount --propagation private)
if ((EUID != 0)); then flags+=(--user --map-root-user); fi

# All mounts and mountpoints below are created inside the private namespace.
exec unshare "${flags[@]}" bash -c '
    set -euo pipefail
    cd "$1"
    shift
    root=$PWD
    scratch=$(mktemp -d)
    cleanup() {
        umount -l "$scratch" 2>/dev/null || true
        rmdir "$scratch"
    }
    trap cleanup EXIT
    mount --bind "$root" "$scratch"
    has_backward_dx=0
    for archive in "$scratch"/*/tmp; do
        [[ -f "$archive/representative.md.in" ]] || continue
        name=$(basename "$(dirname "$archive")")
        target="$root/$name"
        if [[ $name == layer_norm_backward_dx ]]; then has_backward_dx=1; fi
        mount -t tmpfs tmpfs "$target"
        for item in "$archive"/{scripts,manifests,history}/* "$archive"/* "$archive"/.gitignore; do
            [[ -e "$item" ]] || continue
            case "$item" in
                "$archive"/scripts|"$archive"/manifests|"$archive"/history|"$archive"/representative.md.in|"$archive"/__pycache__) continue ;;
            esac
            dest="$target/${item##*/}"
            if [[ -d "$item" ]]; then mkdir "$dest"; else touch "$dest"; fi
            mount --bind "$item" "$dest"
        done
        if [[ -d "$archive/.original-docs" ]]; then
            while IFS= read -r -d "" doc; do
                mount --bind "$doc" "$target/${doc#"$archive/.original-docs/"}"
            done < <(find "$archive/.original-docs" -type f -print0)
        fi
    done
    if ((has_backward_dx)); then
        mkdir "$root/layer_norm/backward_dx"
        mount --rbind "$root/layer_norm_backward_dx" "$root/layer_norm/backward_dx"
    fi
    export GIT_DISCOVERY_ACROSS_FILESYSTEM=1
    "$@"
' replay "$root" "$@"
