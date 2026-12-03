# The visitor-game collector and the play API (spec §5.6). Built from the repo root (see compose.yml)
# so it can copy the engine: games.py replays every record with the same rules training uses, and
# play.py plays them. Only engine.py and the package's __init__.py (which imports nothing) come
# along, so the image has no torch; the play API runs the site's ONNX models with onnxruntime.
FROM python:3.12-slim

WORKDIR /app
COPY collector/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/othello_rl/__init__.py src/othello_rl/engine.py othello_rl/
COPY collector/app.py collector/games.py collector/play.py collector/play_openings_8x8.json ./

USER nobody
EXPOSE 8000
# Only Caddy can reach the container (no published ports), so the forwarded client address is
# trusted from any peer; the rate limiter uses it, in memory. No access log: it would write every
# visitor's IP address to the container's logs. app.py logs each game without one.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header", "--no-access-log"]
