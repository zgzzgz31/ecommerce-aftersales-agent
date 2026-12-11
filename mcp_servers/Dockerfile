FROM python:3.11-slim

WORKDIR /app

COPY mcp_servers/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY mcp_servers ./mcp_servers

EXPOSE 9101 9102

CMD ["python", "-m", "mcp_servers.logistics_server"]
