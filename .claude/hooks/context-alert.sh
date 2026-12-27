#!/usr/bin/env bash
# Reminds the model to save its state before auto-compaction; after-compact.sh is the pair.

set -u

WINDOW_TOKENS=1000000
THRESHOLD_PCT=95
STATE_DIR="$HOME/.claude/state/context-alert"

# Runs on every tool call: without jq or GNU tac it stays silent instead of erroring each time.
command -v jq >/dev/null && command -v tac >/dev/null || exit 0

input=$(cat)
event=$(jq -r '.hook_event_name // empty' <<<"$input")
session=$(jq -r '.session_id // empty' <<<"$input")
transcript=$(jq -r '.transcript_path // empty' <<<"$input")
agent=$(jq -r '.agent_id // empty' <<<"$input")

# Subagents fire the hook with the main transcript's path; only agent_id tells them apart.
if [ -n "$agent" ] || [ -z "$event" ] || [ -z "$session" ] || [ ! -f "$transcript" ]; then
  exit 0
fi

# A hook is not given the fill, so it is read from the transcript's end: the size at the last answer,
# or nothing when the context was cleaned after it. fromjson? skips a line still being written.
used=$(tac "$transcript" | grep -m 20 -e '"usage":{' -e '"subtype":"compact_boundary"' | jq -rR '
  fromjson?
  | if .subtype == "compact_boundary" then 0
    else select(.type == "assistant" and (.isSidechain | not))
      | .message.usage
      | (.input_tokens // 0) + (.cache_creation_input_tokens // 0) + (.cache_read_input_tokens // 0)
      | select(. > 0)
    end' | head -n 1)
[ -n "$used" ] || exit 0

pct=$((used * 100 / WINDOW_TOKENS))
marker="$STATE_DIR/$session"

if [ "$pct" -lt "$THRESHOLD_PCT" ]; then
  rm -f "$marker"
  exit 0
fi

mkdir -p "$STATE_DIR"
# noclobber: a batch of parallel tool calls reminds once.
(set -o noclobber; : >"$marker") 2>/dev/null || exit 0

if [ "${CLAUDE_CODE_REMOTE:-}" = "true" ]; then
  reminder="Context is ${pct}% full: auto-compaction is near, and this session's details will be lost. There is no long memory in the cloud: commit what is finished, and write into the PR description where you stopped and what comes next. Then carry on."
else
  reminder="Context is ${pct}% full: auto-compaction is near, and this session's details will be lost. Save now, in long memory: rewrite the named note tapeback:state-of-work whole (the date, the task, what is done and how it was checked, what is left, the next step), and write each user decision or working recipe of this session as its own named note tapeback:<topic>, which the state only points to. The workspace id comes from memory_workspaces; AGENTS.md, \"Long memory\", has the rest. Then carry on."
fi

jq -n --arg event "$event" --arg context "$reminder" \
  --arg notice "Context ${pct}%: the model was reminded to save its state before compaction." \
  '{systemMessage: $notice, hookSpecificOutput: {hookEventName: $event, additionalContext: $context}}'
