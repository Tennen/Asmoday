# Vision Service

Python Vision Service for Gateway-controlled RTSP recognition.

## Scope

The service:

- exposes a single Gateway WebSocket session endpoint
- accepts model queries, model selection, and desired-state sync over that session
- reads RTSP streams directly only while the Gateway session is connected
- detects entities with Ultralytics YOLO
- tracks them with ByteTrack through supervision
- emits runtime status, rule events, and evidence back to Gateway over the same WebSocket session

The service is intentionally stateless with respect to Gateway configuration:

- it does not persist synced rules locally
- it does not buffer evidence for later delivery after Gateway disconnects
- when the Gateway WebSocket disconnects, the service stops RTSP ingestion, recognition workers, and telemetry delivery immediately
- when Gateway reconnects, it must resend model selection and `sync_config`

The integration contract is documented in [vision-service-contract.md](./vision-service-contract.md).

## Quick Start

```bash
uv sync --extra dev
cp .env.example .env
uv run vision-service
```

Environment variables use the `VISION_SERVICE_` prefix.

For background local service management:

```bash
tool/asmoday-service.sh restart
tool/asmoday-service.sh status
tool/asmoday-service.sh logs
```

The script defaults to port `8081`, stores PID and log files under
`data/runtime/`, and refuses to kill unrelated processes that happen to occupy
the configured port.

## Environment Management

The service already loads environment files automatically through Pydantic Settings:

- `.env`
  Project-local defaults you want the app to read without `export`.
- `.env.local`
  Machine-specific overrides. This is useful when your personal RTSP endpoints, ports, or debug settings differ from the shared default file.
- Real environment variables
  Still take precedence over values from `.env` files when you need a one-off override.

Recommended workflow:

1. Copy `.env.example` to `.env`.
2. Put safe shared local defaults in `.env`.
3. Put personal overrides in `.env.local`.
4. Run `uv run vision-service` directly without extra `export` commands.

## Important Settings

- `VISION_SERVICE_CONTROL_WS_PATH`
  WebSocket control route exposed to Gateway. Defaults to `/ws/control`.
- `VISION_SERVICE_STATUS_INTERVAL_SECONDS`
  Periodic runtime status push interval while a Gateway session is connected.
- `VISION_SERVICE_WEBSOCKET_MAX_MESSAGE_BYTES`
  Maximum WebSocket message size accepted by Uvicorn. This matters because evidence is sent inline as base64 JPEG payloads.
- `VISION_SERVICE_MODEL_DIRECTORY`
  Model directory. If unset, the service uses `./models`.
- `VISION_SERVICE_MODEL_DEVICE`
  Device passed to Ultralytics. Defaults to `cpu`.
- `VISION_SERVICE_ROI_ENABLED`
  Enables ROI occupancy detection alongside the existing YOLO pipeline. Defaults to `false`.
- `VISION_SERVICE_YOLO_RUN_MODE`
  Controls how YOLO is scheduled when ROI is enabled. `always` keeps current behavior. `roi_triggered` keeps ROI resident and only requests shared YOLO inference while ROI occupancy is active.
- `VISION_SERVICE_SEMANTIC_CHECKER_BASE_URL`
  Optional OpenAI-compatible local VLM endpoint. When unset, ROI/VLM semantic fallback stays disabled and rule-level `key_entities` matching cannot run.
- `VISION_SERVICE_SEMANTIC_CHECKER_MODEL_NAME`
  Model name sent to the semantic checker `chat/completions` request.
- `VISION_SERVICE_SEMANTIC_CHECKER_TIMEOUT_SECONDS`
  Timeout for local VLM `chat/completions` calls. Defaults to `20`.
- `VISION_SERVICE_SEMANTIC_CHECKER_CONSECUTIVE_YOLO_FAILURES`
  Consecutive in-zone YOLO misses required before the service asks the VLM to re-check an occupied ROI.
- `VISION_SERVICE_RTSP_TRANSPORT`
  RTSP lower transport for OpenCV FFmpeg capture. Defaults to `tcp`.
- `VISION_SERVICE_RTSP_OPEN_TIMEOUT_MSEC`
  Open timeout passed to `cv2.VideoCapture(...)`.
- `VISION_SERVICE_RTSP_READ_TIMEOUT_MSEC`
  Read timeout passed to `cv2.VideoCapture(...)`.
- `VISION_SERVICE_MINUTE_SNAPSHOT_SOURCE`
  Optional RTSP address for one active stream, written without credentials. When a snapshot directory is configured, Asmoday saves the first available frame per minute from its existing capture.
- `VISION_SERVICE_MINUTE_SNAPSHOT_DIRECTORY`
  Local JPEG spool. Files are grouped by local date, and filenames include the time and UTC offset.
- `VISION_SERVICE_MINUTE_SNAPSHOT_ARCHIVE_DIRECTORY`
  Optional directory on a mounted macOS volume. Asmoday moves completed snapshots here on startup and at the top of each hour.
- `VISION_SERVICE_MINUTE_SNAPSHOT_ARCHIVE_VOLUME_UUID`
  Expected UUID of the archive volume. Asmoday keeps snapshots in the local spool when the configured disk is unavailable.
- `VISION_SERVICE_MINUTE_SNAPSHOT_ARCHIVE_KEEP_DAYS`
  Number of local calendar days to retain in the local spool and archive, including today. Defaults to `7`. Local cleanup runs on startup and each hour, even if archive access stalls.
- `VISION_SERVICE_PORT`
  HTTP listen port for the service.

## WebSocket Session

Gateway connects to:

```text
ws://{vision-service-host}:{port}/ws/control
```

The server accepts one Gateway session at a time. On connect it sends:

1. `hello`
2. `runtime_status`

Gateway can then send:

- `get_models`
- `select_model`
- `get_entities`
- `sync_config`

The service may asynchronously send:

- `runtime_status`
- `rule_events`
- `evidence`
- `error`

`sync_config` is the full latest desired state. Missing rules are removed from runtime. If the connection drops, runtime is torn down and Gateway must reconnect and resend state.

## Runtime Model

- Gateway remains the source of truth for desired configuration.
- Enabled rules still run as independent dwell workers, but rules that share the same `rtsp_source.url` reuse a single RTSP capture task.
- Each worker consumes the latest shared frame and can optionally run an ROI occupancy detector over its configured zone.
- With `VISION_SERVICE_ROI_ENABLED=false`, workers keep the original behavior: shared YOLO inference runs on every frame, then ByteTrack tracking and zone filtering drive dwell.
- With `VISION_SERVICE_ROI_ENABLED=true` and `VISION_SERVICE_YOLO_RUN_MODE=always`, ROI runs in parallel as an occupancy signal but does not silently extend YOLO episodes on its own.
- With `VISION_SERVICE_ROI_ENABLED=true` and `VISION_SERVICE_YOLO_RUN_MODE=roi_triggered`, ROI stays resident and shared YOLO inference is requested only while ROI occupancy is active.
- When ROI remains occupied but YOLO keeps missing and the semantic checker is configured, the worker can ask the local VLM to re-check cropped zone keyframes using the rule's entity plus optional behavior text.
- `threshold_met` is emitted once after a dwell episode ends and exceeded the configured threshold.
- Evidence is sampled at `stay_threshold_seconds / 3` intervals and sent as raw JPEG frames plus structured YOLO detections over the WebSocket session. The first retained capture uses phase `start`, the final retained capture uses `end`, and any intermediate captures use numbered phases such as `sample_002`.
- ROI/VLM fallback crops the configured zone only for the semantic checker input; emitted evidence remains full-frame raw JPEG so Gateway/Admin can show where the episode occurred.
- When a YOLO dwell event includes `key_entities`, the worker crops the triggering tracked entity from the event evidence samples, runs pairwise VLM matching against each candidate, aggregates the per-frame votes, and includes the winning `key_entity_id` in the emitted event when available. ROI-only semantic fallback does not run key entity matching.

## Validation

Validation completed with:

- `python3 -m compileall src tests`
- `uv run pytest`

## Delayed Hikvision recognition

On the same host as Celestia, set these variables in `.env.local` to use
camera recordings for one configured rule:

- `VISION_SERVICE_RECORDING_RULE_ID` and `VISION_SERVICE_RECORDING_CAMERA_DEVICE_ID` select the rule and camera.
- `VISION_SERVICE_RECORDING_SPOOL_DIRECTORY` points to Celestia's private `data/hikvision-media` directory.
- `VISION_SERVICE_RECORDING_START_AT` sets the initial cutover time as RFC 3339 with a time zone.
- `VISION_SERVICE_MINUTE_SNAPSHOT_DIRECTORY` receives one SDK JPEG per minute.
- `VISION_SERVICE_RECORDING_GATEWAY_URL` defaults to `http://127.0.0.1:8080`.

Each hour the worker lists recordings and selects those that ended by the
previous hour boundary. Recordings spanning that boundary are processed in the
next eligible batch. Recordings longer than the SDK export limit are downloaded
in overlapping pieces.
YOLO samples at most two frames per second. After analysis, Asmoday removes the
downloaded recording and any temporary repair copy. Files left by a crash are
cleaned from the media spool once expired. A confirmed entry or exit can
count as a visit, with successive crossings up to five minutes apart grouped
together. The worker saves progress for each clip and waits for Celestia to acknowledge
the event and evidence before advancing. For clips shorter than eight seconds,
the worker requests extra footage for decoding and reports crossings within the
original time range. Empty exports and clips that fail to decode are recorded as
gaps after three attempts so later clips can continue. The runtime reports the
gap count and the most recent failed time ranges. Gateway or camera outages back
off and resume from the pending clip.

Set `VISION_SERVICE_RECORDING_PAUSED=true` and restart Asmoday to pause
recording analysis while keeping SDK minute snapshots running.

To switch back to RTSP, unset `VISION_SERVICE_RECORDING_RULE_ID` and restart
Asmoday. Keep the original `VISION_SERVICE_MINUTE_SNAPSHOT_SOURCE` set to
resume RTSP screenshots with that mode.
