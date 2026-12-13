#!/bin/sh
# Run one long-context measurement (docs/LONG_CONTEXT_BENCH.md) as the only large job on the
# machine, and record its conditions. It waits while another large model process runs (a 30B
# model, any target/*/examples binary, mlx_lm, llama-*) and takes a lock directory holding its
# PID, so two copies never measure at once. A lock whose PID is dead is stale and is broken. It
# gives up after LONG_CONTEXT_MAX_WAIT seconds (default 21600) with exit status 75. Then it logs
# the free memory, runs the command under `/usr/bin/time -l` (the command's own output passes
# through unchanged) and prints its peak memory footprint and max RSS.
#
#   scripts/long_context_run.sh <command> [args...]
#
# e.g. scripts/long_context_run.sh target/release/examples/long_context bench "$RUSTMLX_GGUF" 32768
#      scripts/long_context_run.sh llama-bench -m "$RUSTMLX_GGUF" -p 0 -n 128 -d 32768 -fa 1
set -eu
lock="${TMPDIR:-/tmp}/rustmlx-long-context.lock"
max_wait="${LONG_CONTEXT_MAX_WAIT:-21600}"
report=$(mktemp)
held=0
cleanup() {
	rm -f "$report"
	if [ "$held" = 1 ]; then rm -rf "$lock"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
busy() {
	ps -Ao pid=,rss=,command= |
		grep -E '30B|target/[^ ]*/examples/|mlx_lm|llama-(bench|cli|completion|perplexity|server)' |
		grep -v -e grep -e long_context_run.sh || true
}
# take the lock: mkdir is atomic; the PID inside tells a live holder from a stale one
take_lock() {
	if mkdir "$lock" 2>/dev/null; then
		echo $$ >"$lock/pid"
		held=1
		return 0
	fi
	holder=$(cat "$lock/pid" 2>/dev/null || true)
	if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then
		# rename it away atomically, then check it is still the dead holder's: another waiter may
		# have broken it and taken a fresh lock since we read the PID (then put that one back)
		stale="$lock.stale.$$"
		if mv "$lock" "$stale" 2>/dev/null; then
			if [ "$(cat "$stale/pid" 2>/dev/null || true)" = "$holder" ]; then
				echo "breaking a stale lock of dead PID $holder" >&2
				rm -rf "$stale"
			else
				mv "$stale" "$lock" 2>/dev/null || echo "lock moved to $stale: a newer lock exists, leaving both" >&2
			fi
		fi
	fi
	return 1
}
start=$(date +%s)
while :; do
	if [ -z "$(busy)" ] && take_lock; then
		break
	fi
	if [ $(($(date +%s) - start)) -ge "$max_wait" ]; then
		echo "gave up after ${max_wait}s waiting for the machine" >&2
		exit 75
	fi
	echo "waiting: another large model job is running (or holds $lock):" >&2
	busy >&2
	sleep 60
done
page=$(sysctl -n hw.pagesize)
free=$(vm_stat | awk '/Pages free/ {gsub("\\.", "", $3); print $3}')
echo "conditions: $(date '+%Y-%m-%d %H:%M'), free $(echo "$free * $page / 1000000000" | bc) GB, load $(sysctl -n vm.loadavg)"
status=0
/usr/bin/time -l -o "$report" "$@" || status=$?
awk '/maximum resident set size/ {printf "max RSS %.2f GB\n", $1 / 1e9} /peak memory footprint/ {printf "peak footprint %.2f GB\n", $1 / 1e9}' "$report"
exit "$status"
