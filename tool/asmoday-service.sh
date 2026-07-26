#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${ASMODAY_RUNTIME_DIR:-"$ROOT_DIR/data/runtime"}"
PID_FILE="${ASMODAY_PID_FILE:-"$RUNTIME_DIR/vision-service.pid"}"
LOG_FILE="${ASMODAY_LOG_FILE:-"$RUNTIME_DIR/vision-service.log"}"
HOST="${VISION_SERVICE_HOST:-${ASMODAY_HOST:-0.0.0.0}}"
PORT="${VISION_SERVICE_PORT:-${ASMODAY_PORT:-8081}}"
CONTROL_WS_PATH="${VISION_SERVICE_CONTROL_WS_PATH:-${ASMODAY_CONTROL_WS_PATH:-/ws/control}}"
STOP_TIMEOUT_SECONDS="${ASMODAY_STOP_TIMEOUT_SECONDS:-20}"
START_TIMEOUT_SECONDS="${ASMODAY_START_TIMEOUT_SECONDS:-30}"
UV_BIN="${ASMODAY_UV_BIN:-uv}"
LAUNCHD_LABEL="${ASMODAY_LAUNCHD_LABEL:-com.asmoday.vision-service}"

mkdir -p "$RUNTIME_DIR"

pid_exists() {
  local pid="$1"
  [[ -n "$pid" ]] || return 1
  if kill -0 "$pid" >/dev/null 2>&1; then
    return 0
  fi
  lsof -a -p "$pid" >/dev/null 2>&1
}

process_command() {
  local pid="$1"
  ps -p "$pid" -o command= 2>/dev/null || true
}

listener_command() {
  local pid="$1"
  lsof -nP -a -p "$pid" -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null \
    | sed -n '2{s/[[:space:]].*//;p;}' || true
}

process_cwd() {
  local pid="$1"
  lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' | head -n 1 || true
}

process_summary() {
  local pid="$1"
  local command
  command="$(process_command "$pid")"
  if [[ -n "$command" ]]; then
    printf '%s\n' "$command"
    return 0
  fi

  local listener_name
  local cwd
  listener_name="$(listener_command "$pid")"
  cwd="$(process_cwd "$pid")"
  printf '%s cwd=%s\n' "${listener_name:-unknown}" "${cwd:-unknown}"
}

uv_command() {
  command -v "$UV_BIN" 2>/dev/null || true
}

start_env_args() {
  if [[ -n "${VISION_SERVICE_HOST:-}" || -n "${ASMODAY_HOST:-}" ]]; then
    printf '%s\n' "VISION_SERVICE_HOST=$HOST"
  fi
  if [[ -n "${VISION_SERVICE_PORT:-}" || -n "${ASMODAY_PORT:-}" ]]; then
    printf '%s\n' "VISION_SERVICE_PORT=$PORT"
  fi
  if [[ -n "${VISION_SERVICE_CONTROL_WS_PATH:-}" || -n "${ASMODAY_CONTROL_WS_PATH:-}" ]]; then
    printf '%s\n' "VISION_SERVICE_CONTROL_WS_PATH=$CONTROL_WS_PATH"
  fi
}

start_env_shell() {
  local name
  local value
  while IFS='=' read -r name value; do
    [[ -n "$name" ]] || continue
    printf ' %s=%q' "$name" "$value"
  done < <(start_env_args)
}

pid_is_asmoday() {
  local pid="$1"
  local command
  command="$(process_command "$pid")"
  if [[ -n "$command" ]]; then
    case "$command" in
      *vision-service* | *vision_service.app* | *vision_service*)
        return 0
        ;;
    esac
  fi

  local cwd
  cwd="$(process_cwd "$pid")"
  if [[ "$cwd" == "$ROOT_DIR" || "$cwd" == "$ROOT_DIR"/* ]]; then
    case "$(listener_command "$pid")" in
      Python | python | python[0-9]* | uvicorn | uv)
        return 0
        ;;
    esac
  fi

  return 1
}

port_listener_pids() {
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | sort -u || true
}

asmoday_listener_pid() {
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if pid_is_asmoday "$pid"; then
      printf '%s\n' "$pid"
      return 0
    fi
  done < <(port_listener_pids)
  return 1
}

port_listener_summary() {
  local pid
  local found=0
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    found=1
    printf 'pid=%s command=%s\n' "$pid" "$(process_summary "$pid")"
  done < <(port_listener_pids)
  [[ "$found" -eq 1 ]]
}

running_pid() {
  local pid
  if [[ -f "$PID_FILE" ]]; then
    pid="$(tr -cd '0-9' <"$PID_FILE" || true)"
    if pid_exists "$pid" && pid_is_asmoday "$pid"; then
      printf '%s\n' "$pid"
      return 0
    fi
    rm -f "$PID_FILE"
  fi
  if pid="$(asmoday_listener_pid)"; then
    printf '%s\n' "$pid"
    return 0
  fi
  return 1
}

wait_for_pid_exit() {
  local pid="$1"
  local deadline=$((SECONDS + STOP_TIMEOUT_SECONDS))
  while pid_exists "$pid"; do
    if ((SECONDS >= deadline)); then
      return 1
    fi
    sleep 1
  done
  return 0
}

stop_pid() {
  local pid="$1"
  if ! kill "$pid" 2>/dev/null; then
    return 1
  fi
  if wait_for_pid_exit "$pid"; then
    return 0
  fi
  if ! kill -KILL "$pid" 2>/dev/null; then
    return 1
  fi
  wait_for_pid_exit "$pid"
}

start_with_nohup() {
  local uv_cmd
  uv_cmd="$(uv_command)"
  [[ -n "$uv_cmd" ]] || return 1

  local start_env=(env)
  local env_arg
  while IFS= read -r env_arg; do
    [[ -n "$env_arg" ]] || continue
    start_env+=("$env_arg")
  done < <(start_env_args)

  (
    cd "$ROOT_DIR"
    nohup "${start_env[@]}" "$uv_cmd" run vision-service >>"$LOG_FILE" 2>&1 < /dev/null &
    printf '%s\n' "$!" >"$PID_FILE"
  )
}

start_with_launchctl() {
  if [[ "$(uname -s 2>/dev/null || true)" != "Darwin" ]] || ! command -v launchctl >/dev/null 2>&1; then
    return 2
  fi

  local uv_cmd
  local env_shell
  uv_cmd="$(uv_command)"
  [[ -n "$uv_cmd" ]] || return 1
  env_shell="$(start_env_shell)"

  launchctl remove "$LAUNCHD_LABEL" >/dev/null 2>&1 || true
  launchctl submit \
    -l "$LAUNCHD_LABEL" \
    -o "$LOG_FILE" \
    -e "$LOG_FILE" \
    -- /bin/bash -lc "cd $(printf '%q' "$ROOT_DIR") && exec env$env_shell $(printf '%q' "$uv_cmd") run vision-service"
}

wait_for_service_start() {
  local pid
  local deadline=$((SECONDS + START_TIMEOUT_SECONDS))
  while ((SECONDS < deadline)); do
    if pid="$(asmoday_listener_pid)"; then
      printf '%s\n' "$pid" >"$PID_FILE"
      printf '%s\n' "$pid"
      return 0
    fi
    sleep 1
  done
  return 1
}

start_service() {
  local pid
  local listener
  if pid="$(running_pid)"; then
    printf 'already_running pid=%s port=%s log=%s\n' "$pid" "$PORT" "$LOG_FILE"
    return 0
  fi
  if listener="$(port_listener_summary)"; then
    printf 'port_in_use port=%s\n%s\n' "$PORT" "$listener" >&2
    return 1
  fi
  if ! command -v "$UV_BIN" >/dev/null 2>&1; then
    printf 'uv binary not found: %s\n' "$UV_BIN" >&2
    return 1
  fi

  {
    printf '\n[%s] starting asmoday host=%s port=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$HOST" "$PORT"
  } >>"$LOG_FILE"
  if ! start_with_launchctl; then
    start_with_nohup
  fi
  if ! pid="$(wait_for_service_start)"; then
    printf 'asmoday did not start listening on port=%s log=%s\n' "$PORT" "$LOG_FILE" >&2
    return 1
  fi
  printf 'started pid=%s host=%s port=%s ws=ws://127.0.0.1:%s%s log=%s\n' "$pid" "$HOST" "$PORT" "$PORT" "$CONTROL_WS_PATH" "$LOG_FILE"
}

stop_service() {
  local pid
  local listener
  if ! pid="$(running_pid)"; then
    if listener="$(port_listener_summary)"; then
      printf 'port_in_use port=%s\n%s\n' "$PORT" "$listener" >&2
      return 1
    fi
    printf 'stopped host=%s port=%s log=%s\n' "$HOST" "$PORT" "$LOG_FILE"
    return 0
  fi

  if ! stop_pid "$pid"; then
    printf 'failed_to_stop pid=%s log=%s\n' "$pid" "$LOG_FILE" >&2
    return 1
  fi
  rm -f "$PID_FILE"
  launchctl remove "$LAUNCHD_LABEL" >/dev/null 2>&1 || true
  while listener="$(asmoday_listener_pid)"; do
    [[ "$listener" != "$pid" ]] || break
    if ! stop_pid "$listener"; then
      printf 'failed_to_stop listener_pid=%s log=%s\n' "$listener" "$LOG_FILE" >&2
      return 1
    fi
  done
  printf 'stopped pid=%s log=%s\n' "$pid" "$LOG_FILE"
}

restart_service() {
  stop_service
  start_service
}

status_service() {
  local pid
  local listener
  if pid="$(running_pid)"; then
    printf 'running pid=%s host=%s port=%s ws=ws://127.0.0.1:%s%s log=%s\n' "$pid" "$HOST" "$PORT" "$PORT" "$CONTROL_WS_PATH" "$LOG_FILE"
  elif listener="$(port_listener_summary)"; then
    printf 'port_in_use port=%s\n%s\nlog=%s\n' "$PORT" "$listener" "$LOG_FILE"
  else
    printf 'stopped host=%s port=%s log=%s\n' "$HOST" "$PORT" "$LOG_FILE"
  fi
}

logs_service() {
  local lines="${1:-120}"
  if [[ ! -f "$LOG_FILE" ]]; then
    printf 'log file does not exist: %s\n' "$LOG_FILE"
    return 0
  fi
  tail -n "$lines" "$LOG_FILE"
}

usage() {
  printf 'usage: %s {start|stop|restart|redeploy|status|logs [lines]}\n' "$0" >&2
}

case "${1:-status}" in
  start)
    start_service
    ;;
  stop)
    stop_service
    ;;
  restart | redeploy)
    restart_service
    ;;
  status)
    status_service
    ;;
  logs)
    logs_service "${2:-120}"
    ;;
  *)
    usage
    exit 2
    ;;
esac
