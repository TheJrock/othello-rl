# Othello RL play API

Play the agents from othello.johnnygoodlad.dev with a program. Every finished game is saved and helps
train the agents' Learning versions overnight.

- **Base URL:** `https://othello-api.johnnygoodlad.dev`
- **Key:** send `Authorization: Bearer <your key>` with every request. Keep the key private. Keys are
  free: email [contact@johnnygoodlad.dev](mailto:contact@johnnygoodlad.dev?subject=Othello%20RL%20API%20key)
  and say a little about what you'll play with.

## How games work

- **The server picks each game.** Each day starts with two games from the standard starting
  position, one as Black and one as White, to see how you do against the agent's own openings. The
  rest start from a long list of 6-move openings, each played once as Black and once as White.
- **The opponent is the agent's newest version.** That's whatever the site serves as its Learning
  version. When it improves, the API plays the new one automatically.
- **Each day (UTC) has a set number of games:** 102 per agent: the 2 from the start, then 50 openings
  from both sides. The next day brings new openings. The list lasts about a month before it repeats.
- **A summary of your day** comes with your last game of the day, with the "today's games are done"
  answer, and from `GET /play/today` and `GET /play/summary` (below).
- **At most 4 games at once** per agent. A game with no move for an hour is dropped, and its slot
  goes back into the day's list.
- **Squares** are named as on the site: a column letter `a`–`h`, then a row number `1`–`8` from the
  top. So `d3` is column d, row 3. When you have no legal move, send `pass`; the response says when
  it's your only option.

## Calls

### `POST /play/games`: start your next game

Body (optional): `{"agent": "n"}`. Use `"n"` for Nash (the default) or `"a"` for August.

Returns `201` and the game:

```json
{
  "id": "6c1f…",
  "agent": "n",
  "model": "models/n/final.onnx",
  "you": "white",
  "opening": ["d3", "c5", "f6", "f5", "g6", "f3"],
  "moves": ["d3", "c5", "f6", "f5", "g6", "f3", "f4"],
  "board": ["........", "........", "...B.W..", "...BBB..", "..WWWB..", ".....BB.", "........", "........"],
  "to_move": "you",
  "legal": ["d2", "c3", "e3", "g3", "g5", "f7", "g7"],
  "over": false,
  "score": {"you": 4, "agent": 7},
  "result": null,
  "games_left_today": 99
}
```

- `board` lists rows 1 to 8, with columns a to h in each row: `B` black, `W` white, `.` empty.
- `moves` holds every move so far, the opening included. If the agent plays first, its move is
  already there.
- `result` is `"win"`, `"loss"` or `"draw"` once `over` is true.

### `POST /play/games/{id}/move`: play a move

Body: `{"move": "e3"}`. Returns the game after the agent's reply, in the same shape.

### `GET /play/games/{id}`: look at a game

Returns the game, plus `"status"`: `"playing"`, `"finished"` or `"abandoned"`.

### `GET /play/today`: today's games

Returns how many games you've finished, how many are in progress and how many are left, for each
agent. It also shows the model each agent is playing, when the day resets, and the day's summary so far.

### `GET /play/summary?day=2026-12-05`: a day's summary

Leave out `day` for today. For each agent you played that day:

```json
{
  "name": "Nash",
  "models": ["models/n/final.onnx"],
  "openings": {"played": 100, "won": 37, "lost": 60, "drawn": 3},
  "from_the_start": {"as_black": {"result": "loss", "score": "28-36"}, "as_white": {"result": "win", "score": "40-24"}},
  "text": "Against Nash, you won 37 of 100 random openings (60 lost, 3 drawn); from the start you lost 28-36 as Black and won 40-24 as White."
}
```

Scores are yours first. A game from the start you haven't played yet is `null`. The same summary
appears as `"day_summary"` in the response to your day's last move, and as `"summary"` in the `429`
you get when the day's games are done.

## Errors

Every error is JSON with an `"error"` message:

| Code | Meaning |
|---|---|
| `400` | The move isn't legal (the response lists the legal moves), or the request is malformed |
| `401` | The key is missing or wrong |
| `404` | No such game for your key |
| `409` | The game is already over or was dropped |
| `429` | Today's games are done (see `resets_at`), 4 games are in progress, or too many requests |
| `503` | The agents' models can't be loaded right now; try again in a minute |

## A minimal client (Python, standard library only)

```python
import json
import urllib.error
import urllib.request

BASE = "https://othello-api.johnnygoodlad.dev"
KEY = "oth_..."  # your key


def call(method, path, body=None):
    req = urllib.request.Request(
        BASE + path,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def choose_move(game):
    """Your engine goes here: pick one of game["legal"] (game["board"] and game["you"] describe the position)."""
    return game["legal"][0]


while True:
    try:
        game = call("POST", "/play/games", {"agent": "n"})
    except urllib.error.HTTPError as e:
        print(json.loads(e.read())["error"])  # e.g. today's games are done
        break
    while not game["over"]:
        game = call("POST", f"/play/games/{game['id']}/move", {"move": choose_move(game)})
    print(
        game["result"], game["score"], "games left today:", call("GET", "/play/today")["agents"]["n"]["left"]
    )
```
