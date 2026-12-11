# Chapter 8 tool-system browser guide

Automated coverage is in `tests/integration/test_ch08_acceptance.py`. This
manual guide covers the live Compose smoke path.

## Start services

```powershell
# The app runs inside Docker, so a model endpoint on the host uses
# host.docker.internal. Override these values for your local model gateway.
$env:OPENAI_API_BASE='http://host.docker.internal:9999/v1'
$env:OPENAI_API_KEY='test-key'
$env:MODEL_NAME='test-model'
docker compose up -d mysql etcd minio milvus-standalone logistics-mcp after-sales-mcp app
docker compose ps
```

The app is `http://127.0.0.1:8000`; logistics MCP is
`http://127.0.0.1:9101/mcp`; after-sales MCP is
`http://127.0.0.1:9102/mcp`. If Docker or the external model is unavailable,
run the SQLite/fake acceptance suite and record the limitation.

The Compose app is configured with the container DNS URLs
`http://logistics-mcp:9101/mcp` and `http://after-sales-mcp:9102/mcp`.
Check both MCP endpoints directly (GET returns 405 when the service is
healthy):

```powershell
curl.exe -i http://127.0.0.1:9101/mcp
curl.exe -i http://127.0.0.1:9102/mcp
```

## Chat SSE and logistics MCP

```powershell
curl.exe http://127.0.0.1:8000/
curl.exe -N -X POST http://127.0.0.1:8000/api/chat/stream `
  -H 'Content-Type: application/json' `
  -d '{"session_id":"ch08-demo","message":"Order ORD001 logistics status","visitor_id":"demo"}'
```

Open `http://127.0.0.1:8000/static/chat.html`, send the same question, and
check for a `tool_call`/`tool_result` for `query_logistics`. The tool should be
discovered from MCP and have source `mcp`.

## Ticket preview, confirm, and cancel

Send a ticket request in the browser and wait for `ticket_preview`. Use the
card buttons or the equivalent endpoint:

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/api/chat/ticket-resume `
  -H 'Content-Type: application/json' `
  -d '{"session_id":"ch08-demo","decision":"confirm","tool_call_id":"<id-from-preview>"}'

curl.exe -N -X POST http://127.0.0.1:8000/api/chat/ticket-resume `
  -H 'Content-Type: application/json' `
  -d '{"session_id":"ch08-demo","decision":"cancel","tool_call_id":"<id-from-a-new-preview>"}'
```

Confirm should stream a ticket number. Cancel should return permission denial,
create no ticket, and reject replay or a different tool call id. Start a new
ticket message in the same `ch08-demo` session to obtain the cancel preview;
the decision must use that preview's id and session.

## SQL audit checks

```powershell
docker compose exec mysql mysql -umewhelp_user -pmewhelp_pass mewhelp -e `
  "SELECT ticket_no,conversation_id,status FROM tickets ORDER BY id DESC LIMIT 5;"
docker compose exec mysql mysql -umewhelp_user -pmewhelp_pass mewhelp -e `
  "SELECT tool_call_id,tool_name,tool_source,mcp_server,status,retry_count,duration_ms,arguments FROM tool_audit_logs ORDER BY id DESC LIMIT 20;"
```

The logistics audit row must show `tool_source=mcp` and
`mcp_server=logistics`. Confirm creates one ticket; cancel creates none and
records a permission-denied audit.
