#!/usr/bin/env bash
set -euo pipefail

stage() {
  printf '\n\033[1;34m==> [%s] %s\033[0m\n' "$(date +'\%H:\%M:\%S')" "$*"
}

info() {
  printf '  \033[0;36m[INFO]\033[0m %s\n' "$*"
}

ok() {
  printf '  \033[0;32m[ OK ]\033[0m %s\n' "$*"
}

warn() {
  printf '  \033[1;33m[WARN]\033[0m %s\n' "$*" >&2
}

run() {
  info "Executing: $*"
  "$@"
}

# ensure_line <line> <file>
ensure_line() {
  local line="$1"
  local file="$2"
  mkdir -p "$(dirname "$file")"
  touch "$file"
  if grep -Fxq -- "$line" "$file"; then
    info "Line already present in $file"
  else
    printf '%s\n' "$line" >> "$file"
    ok "Appended line to $file"
  fi
}