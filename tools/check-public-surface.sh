#!/usr/bin/env bash
# check-public-surface.sh: refuse to publish internal process references.
#
# Usage:
#   tools/check-public-surface.sh repo     <base> [<head>]      this repository's
#                                                               history
#   tools/check-public-surface.sh external <base> [<head>]      a fork, or any
#                                                               branch headed upstream
#   tools/check-public-surface.sh external --files <path>...    pull request drafts
#   tools/check-public-surface.sh refs     <ref>...             ref names before a push
#
# repo     scans commit messages in <base>..<head> for process vocabulary and
#          task ids, and the added lines for task ids, tool names and local paths.
#          Spikes and milestones are this repository's own vocabulary and pass.
# external is everything headed to another repository: repo, plus any trace of
#          this project (its name, spike numbers and directories, milestones).
# refs     refuses ref names that carry a task id or a worktree-branch prefix.
# Exit 0 when clean, 1 with the offending lines on stdout, 2 on misuse.
set -u

MSG_CI='board\b|agent\b|scheduler\b|coordinator\b|\bmust-?fix|\bshould-?fix|\bre-?review|\breview rounds?|\breviewed tip|\breview merge|\bslices? [0-9]+|\bslice-[0-9]|\bwaves? [0-9]+|\bwave[-_][0-9]+|\bcards?\b|\btickets?\b|board name|project board|\bverdict\b|\bruling\b|\bthe owner\b|per owner|owner'"'"'?s? (go|decision|ruling)|\bcoder\b|\bplanner\b|bug-?hunter|\bworkers?\b|\.checkouts/|/work/|wire-[a-z0-9-]+\.py'
MSG_CS='t_[0-9a-f]{8}'
CONTENT_CI='board|agent|scheduler|coordinator|must-?fix|should-?fix|re-?review|review passes?|reviewed head|review landing|task ids?|task rule|the task|this task|every task|board name|project board|/work/board|\.checkouts/|/work/|wire-[a-z0-9-]+\.py'
CONTENT_CS='t_[0-9a-f]{8}'
EXTERNAL_CI='colcheia|spikes?/|\bspikes?\b|perf gate|\bdecision [0-9]+\b|\broadmap\b|\bverdict\b|\bthe owner (decides|decided|reviews|reviewed|approved|ruled)\b|\bper owner\b|\bowner ruling\b|\bruled\b|\breviewers?\b|\bboard\b|\btickets?\b|\bcards?\b|\bslices? [0-9]+|\bslice-[0-9]|\bwaves? [0-9]+|\bwave[-_][0-9]+'
EXTERNAL_CS='\bM[0-9]+(\.[0-9]+)?\b'
EXCLUDES=('AGENTS.md' '.gitignore' '.dockerignore' 'tools/check-public-surface.sh' 'tools/hooks/pre-push')

fails=0

hits() { # $1 label, $2 case-insensitive pattern, $3 case-sensitive pattern, stdin text
  local label=$1 ci=$2 cs=$3 text out
  text=$(cat)
  out=$({ printf '%s\n' "$text" | grep -n -i -E "$ci"; printf '%s\n' "$text" | grep -n -E "$cs"; } 2>/dev/null | awk '!seen[$0]++')
  [ -n "$out" ] && printf '%s\n' "$out" | sed "s|^|$label:|"
  [ -z "$out" ]
}

scan_text() { # $1 label, $2 message|content (which pattern set), $3 mode, stdin text
  local kind=$2 mode=$3 ci cs
  if [ "$kind" = message ]; then ci=$MSG_CI; cs=$MSG_CS; else ci=$CONTENT_CI; cs=$CONTENT_CS; fi
  if [ "$mode" = external ]; then ci="$ci|$EXTERNAL_CI"; cs="$cs|$EXTERNAL_CS"; fi
  hits "$1" "$ci" "$cs"
}

added_lines() { # base head -> "file:line: text" for every added line, minus the excluded files
  local path_args=() x
  for x in "${EXCLUDES[@]}"; do path_args+=(":(exclude)$x"); done
  git diff -U0 "$1".."$2" -- . "${path_args[@]}" | awk '
    /^\+\+\+ b\// { f = substr($0, 7); next }
    /^@@/ { split($3, a, ","); n = substr(a[1], 2) + 0; next }
    /^\+\+\+/ { next }
    /^\+/ { print f ":" n ": " substr($0, 2); n++; next }
    /^-/ { next }
    { n++ }'
}

range_args() { # $1 base (or ROOT for the whole history including the root commit), $2 head-or-empty
  BASE=$1
  HEAD=${2:-HEAD}
  if [ "$BASE" = ROOT ]; then
    BASE=$(git hash-object -t tree /dev/null)
    ROOT_FLAG=--root
  else
    ROOT_FLAG=
    git rev-parse --verify -q "$BASE^{commit}" >/dev/null || { echo "unknown base ref: $BASE" >&2; exit 2; }
  fi
  git rev-parse --verify -q "$HEAD^{commit}" >/dev/null || { echo "unknown head ref: $HEAD" >&2; exit 2; }
}

case "${1:-}" in
  repo|external)
    mode=$1; shift
    if [ "$mode" = external ] && [ "${1:-}" = "--files" ]; then
      shift
      [ $# -gt 0 ] || { sed -n '2,17p' "$0"; exit 2; }
      for f in "$@"; do
        [ -f "$f" ] || { echo "not a file: $f" >&2; exit 2; }
        scan_text "$f" content external < "$f" || fails=$((fails + 1))
      done
    else
      [ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '2,17p' "$0"; exit 2; }
      range_args "$@"
      if [ -n "$ROOT_FLAG" ]; then list=$(git rev-list --root "$HEAD"); else list=$(git rev-list "$BASE".."$HEAD"); fi
      for c in $list; do
        git log -1 --format=%B "$c" | scan_text "message ${c:0:9}" message "$mode" || fails=$((fails + 1))
      done
      added_lines "$BASE" "$HEAD" | scan_text "content" content "$mode" || fails=$((fails + 1))
    fi
    ;;
  refs)
    shift
    [ $# -gt 0 ] || { sed -n '2,17p' "$0"; exit 2; }
    for r in "$@"; do
      if printf '%s\n' "$r" | grep -q -E 't_[0-9a-f]{8}|^p_[0-9a-f]{7}/|^wt/'; then
        echo "ref name carries a task id or worktree prefix: $r"; fails=$((fails + 1))
      fi
    done
    ;;
  *)
    sed -n '2,17p' "$0"; exit 2
    ;;
esac

if [ "$fails" -gt 0 ]; then
  echo "public-surface check FAILED ($fails source(s)); rewrite the text, not the check."
  exit 1
fi
echo "public-surface check passed"
