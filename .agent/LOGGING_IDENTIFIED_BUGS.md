# Logging-identified bugs — whimper

Owner-requested Kino Sys Auditor integration, 2026-11-08. This file documents coverage; it does not install an agent, change this project, or certify security.

| Item | Contract |
| --- | --- |
| Dashboard | http://127.0.0.1:18791 on hino; local-only Vue UI |
| Watcher source | `/home/aoi/projects/kino-sys-auditor` |
| Supervision | hino `kino-log-auditor-web.service`; existing scan/inventory/triage timers; p51 logs read through fixed SSH helper |
| Project identity | `whimper` |
| Coverage | Not instrumented at this snapshot. No mapped/enrolled source; file presence is not monitoring. |
| Privacy | Credentials/body/structured-payload lines withheld; other live text minimized/redacted in memory; no raw archive or third-party telemetry |
| Inference | d1 sees fixed diagnostic classes only, not raw rows; bounded shared budget, uncertainty and fallback shown |
| Security signals | PHP runtime/stack errors, webshell/probe/traversal patterns, repeated recent security rows; suspected activity, never automatic proof |
| Actions | Read-only; no exploit, request injection, automatic patch/block/restart or model training |

## Mapped sources

| Host | Source | Kind | Monitoring |
| --- | --- | --- | --- |
| — | No mapped source | — | Not instrumented |

## Enrollment and gaps

For a running server, supply its exact journal unit, container identity, or an explicitly reviewed local `.log` path and project owner in the auditor host configuration. Do not add credentials, `.env`, full request bodies, prompts, conversations, recordings, or screenshots. Do not broaden permissions to force access.

The viewer discovers `.log` files only at the project root and conventional `logs/`, `log/`, `var/log/` locations. Private-looking names and symlinks are excluded. Discovered files are watched only while selected; continuous enrollment is separate. P51 Docker is currently permission-denied. WebSocket updates follow log/file-change notifications; bounded tails, reconnects and rotation can still lose events.

Rows display severity colors and stable source references; displayed row numbers are relative to the visible tail, not absolute file line numbers. Repeated security patterns within five minutes produce a possible-active-probing indicator only when source timestamps support it. Stack highlighting is not full source-code analysis.

## Operations and rollback

See `/home/aoi/projects/kino-sys-auditor/docs/DASHBOARD.md` for operations, limits and rollback. This project has no watcher process installed by this note. Removing this newly created document changes documentation only; service rollback is owned by the auditor. Preserve all unrelated project files and changes.

## Identified failures and repair workers

Automated entries will appear here when an eligible failure is routed to Kino Agent. Worker completion alone does not prove the issue is fixed; retain verification and test evidence.

<!-- kino-log-auditor:bugs begin -->
No repair workers have been dispatched for this project by this integration yet.
<!-- kino-log-auditor:bugs end -->
