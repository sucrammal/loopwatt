# Take /tmp/lw_gpu.lock, the repo-wide "one GPU workload at a time" lock (CLAUDE.md).
# Source this, then call `take_gpu_lock`. It exits 1 with a specific reason on failure.
#
# WHY THIS IS A SHARED FILE AND NOT THREE COPIES. Every caller used `exec 9>"$LOCK"`, and that
# fails for ROOT with EACCES whenever the lock file belongs to another user:
#
#   `fs.protected_regular` (on by default) makes the kernel refuse an O_CREAT open of a file in a
#   sticky, world-writable directory when the file's owner is neither the opener nor the
#   directory's owner. /tmp is root-owned, the lock file is created by whoever benchmarks first
#   (normally the unprivileged user), so a sudo script sees uid 0 != dpsh and is denied. Root is
#   NOT exempt: the check compares fsuids with no capability override.
#
# flock does not need a writable fd, so opening READ-ONLY sidesteps it -- there is no O_CREAT, so
# there is no protected_regular check, whatever the file's owner.
#
# This bit on 2026-12-01: `sudo bash bench/emc_probe.sh` died with "Permission denied" on the lock
# and then reported "another GPU measurement holds the lock", because `flock -n 9` on an fd that
# never opened returns non-zero exactly like a held lock. The two failures are now distinct, which
# matters -- the old message sends you hunting for a process that does not exist.
GPU_LOCK=${GPU_LOCK:-/tmp/lw_gpu.lock}

take_gpu_lock() {
  # Create it only if absent. 666 so either user can flock it later; ownership is what
  # protected_regular cares about, and the read-only open below makes ownership irrelevant.
  if [ ! -e "$GPU_LOCK" ]; then
    : > "$GPU_LOCK" 2>/dev/null && chmod 666 "$GPU_LOCK" 2>/dev/null
  fi
  if ! exec 9<"$GPU_LOCK" 2>/dev/null; then
    echo "cannot open $GPU_LOCK for locking (not a held lock -- an open failure)." >&2
    echo "  ls -la $GPU_LOCK   # check it exists and is readable" >&2
    return 1
  fi
  if ! flock -n 9; then
    echo "another GPU measurement holds $GPU_LOCK; not starting." >&2
    command -v fuser >/dev/null && fuser -v "$GPU_LOCK" 2>&1 | sed 's/^/  /' >&2
    return 1
  fi
  return 0
}
