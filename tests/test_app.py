"""The advisor web app, driven through its HTTP API."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from dominoes.agents import AttCnnLineValueAgent, LineValueAgent
from dominoes.app import create_app
from dominoes.app.__main__ import DEFAULT_AGENT, ROOT


class TestApp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.games = Path(self.tmp.name) / "games"
        # a freshly initialised line value agent, plus a copy saved as if before the Dec 2026
        # line feature change, which the app should leave out
        agents_dir = Path(self.tmp.name) / "agents"
        agents_dir.mkdir()
        torch.manual_seed(0)
        path = LineValueAgent(4, 9).save(agents_dir / "lineValueAgent")
        saved = torch.load(path, weights_only=False)
        del saved["parameters"]["line_feature_version"]
        torch.save(saved, agents_dir / "oldLineValueAgent.pt")
        self.client = TestClient(create_app(agents_dir, self.games))

    def test_offers_only_loadable_agents(self):
        config = self.client.get("/api/config").json()
        self.assertEqual([a["name"] for a in config["trained_agents"]], ["lineValueAgent"])

    def test_variable_player_agent(self):
        # an AttCnn agent is offered for every table size up to its max_players, and advises at any of them
        agents_dir = Path(self.tmp.name) / "attAgents"
        agents_dir.mkdir()
        torch.manual_seed(0)
        AttCnnLineValueAgent(4, 9, max_players=5).save(agents_dir / "attCnnLineValueAgent")
        client = TestClient(create_app(agents_dir, self.games))
        (offered,) = client.get("/api/config").json()["trained_agents"]
        self.assertEqual((offered["min_players"], offered["max_players"]), (2, 5))
        self.assertEqual((offered["min_highest"], offered["max_highest"]), (9, 9))

        # seat 1 holds 9|9 and plays 3|9 on its line; at 5 players seat 2 plays 5|9 and seats 3, 4 pass
        hand = [
            [9, 4],
            [4, 4],
            [4, 7],
            [7, 2],
            [2, 0],
            [9, 1],
            [1, 5],
            [5, 5],
            [3, 8],
            [6, 6],
            [0, 0],
            [8, 8],
            [2, 6],
            [3, 3],
            [1, 1],
            [2, 2],
            [0, 1],
            [1, 2],
        ]
        tables = {
            3: ([18, 19, 18], [("play", [3, 9], 1), ("play", [5, 9], 2)]),
            5: ([11, 12, 11, 11, 10], [("play", [3, 9], 1), ("play", [5, 9], 2), ("pass",), ("pass",)]),
        }
        for n, (sizes, moves) in tables.items():
            with self.subTest(players=n):
                body = dict(highest=9, players=[f"P{i}" for i in range(n)], my_seat=0, start_value=9, first_player=1, hand_sizes=sizes)
                res = client.post("/api/hand", json=dict(body, my_hand=hand[: sizes[0]], agent="attCnnLineValueAgent"))
                self.assertEqual(res.status_code, 200, res.text)
                for move in moves:
                    res = client.post("/api/play", json=dict(domino=move[1], line=move[2])) if move[0] == "play" else client.post("/api/pass")
                    self.assertEqual(res.status_code, 200, res.text)
                self.assertTrue(res.json()["my_turn"])
                self.assertTrue(res.json()["advice"])

    def tearDown(self):
        self.tmp.cleanup()

    def post(self, path, body=None, status=200):
        res = self.client.post(path, json=body or {})
        self.assertEqual(res.status_code, status, res.text)
        return res.json()

    def start(self, agent):
        # I'm seat 0 with 14 tiles; seat 1 holds 9|9
        hand = [[9, 4], [4, 4], [4, 7], [7, 2], [2, 0], [9, 1], [1, 5], [5, 5], [3, 8], [6, 6], [0, 0], [8, 8], [2, 6], [3, 3]]
        return self.post(
            "/api/hand",
            dict(
                highest=9,
                players=["Me", "B", "C", "D"],
                my_seat=0,
                start_value=9,
                first_player=1,
                hand_sizes=[14, 14, 14, 13],
                my_hand=hand,
                agent=agent,
            ),
        )

    def test_hand_with_every_agent(self):
        config = self.client.get("/api/config").json()
        agents = config["rule_agents"] + [a["name"] for a in config["trained_agents"]]
        for agent in agents:
            with self.subTest(agent=agent):
                view = self.start(agent)
                self.assertEqual(view["current_player"], 1)
                view = self.post("/api/play", dict(domino=[3, 9], line=1))
                view = self.post("/api/pass")
                view = self.post("/api/play", dict(domino=[5, 9], line=3))
                self.assertTrue(view["my_turn"])
                self.assertTrue(view["advice"])
                self.assertEqual(sum(o["recommended"] for o in view["advice"]), 1)
                best = view["advice"][0]
                view = self.post("/api/play", dict(domino=best["domino"], line=best["line"]))
                view = self.post("/api/undo")
                self.assertTrue(view["my_turn"])
                saved = json.loads(Path(view["saved_to"]).read_text())
                self.assertEqual(len(saved["moves"]), 3)

    def test_default_agent(self):
        # offered as the default only when its file is there
        for default, expected in (("lineValueAgent", "lineValueAgent"), ("missingAgent", None)):
            client = TestClient(create_app(Path(self.tmp.name) / "agents", self.games, default_agent=default))
            self.assertEqual(client.get("/api/config").json()["default_agent"], expected)

    def test_other_agents(self):
        # agents in the second folder are marked, so that the page only lists them when asked, and can advise
        agents_dir, others_dir = Path(self.tmp.name) / "agents", Path(self.tmp.name) / "others"
        others_dir.mkdir()
        for name in ("trainValueAgent_a", "trainValueAgent_b", "lineValueAgent", "tiles"):
            LineValueAgent(4, 9).save(others_dir / name)

        def other(**kwargs) -> dict[str, bool]:
            self.client = TestClient(create_app(agents_dir, self.games, **kwargs))
            return {a["name"]: a["other"] for a in self.client.get("/api/config").json()["trained_agents"]}

        self.assertEqual(other(other_agents_dir=Path(self.tmp.name) / "missing"), {"lineValueAgent": False})
        both = dict(other_agents_dir=others_dir, other_agent_pattern="*ValueAgent*.pt")
        self.assertEqual(
            other(default_agent="trainValueAgent_b", **both), {"lineValueAgent": False, "trainValueAgent_a": True, "trainValueAgent_b": False}
        )
        self.assertEqual(self.start("trainValueAgent_a")["agent"], "trainValueAgent_a")

    def test_agent_in_the_repo(self):
        # agents/search.pt, which the app starts on, still loads and gives advice at the tables it is for
        self.client = TestClient(create_app(ROOT / "agents", self.games, DEFAULT_AGENT))
        config = self.client.get("/api/config").json()
        self.assertEqual(config["default_agent"], "search")
        (search,) = (a for a in config["trained_agents"] if a["name"] == "search")
        self.assertEqual([search[k] for k in ("min_players", "max_players", "max_highest", "other")], [2, 8, 12, False])
        self.start("search")
        self.post("/api/play", dict(domino=[3, 9], line=1))
        self.post("/api/pass")
        self.assertTrue(self.post("/api/pass")["advice"])

    def test_view_for_the_page(self):
        view = self.start("greedyAgent")
        self.assertFalse(Path(view["saved_to"]).exists())  # nothing to keep until the first move
        self.assertEqual(len(view["my_dealt"]), 14)
        self.assertFalse(view["goes_again"])
        view = self.post("/api/play", dict(domino=[9, 2], line=1))
        self.assertTrue(Path(view["saved_to"]).exists())
        self.assertEqual(view["lines"][1]["tiles"], [[9, 2]])  # turned so that touching ends match
        view = self.post("/api/pass")
        view = self.post("/api/pass")
        self.assertTrue(view["my_turn"])
        self.assertEqual(view["my_run"][0][0], 9)
        self.post("/api/play", dict(domino=[9, 4], line=0))
        view = self.post("/api/pass")
        # seat 2 passed with only the 9s to play on, so any 9 is ruled out
        self.assertEqual(view["current_player"], 2)
        self.assertEqual({p["ruled_out"] for p in view["legal"] if 9 in p["domino"]}, {True})
        self.assertIn(False, {p["ruled_out"] for p in view["legal"]})

    def test_corrections(self):
        view = self.start("greedyAgent")
        self.post("/api/play", dict(domino=[3, 9], line=1))
        view = self.post("/api/correct", dict(tiles_left=[14, 11, 13, 14]))
        self.assertEqual(view["hand_sizes"], [14, 11, 13, 14])
        hand = [t for t in view["my_dealt"] if t != [0, 0]] + [[0, 1]]
        view = self.post("/api/correct", dict(my_hand=hand))
        self.assertIn([0, 1], view["my_hand"])
        self.assertEqual(len(view["moves"]), 1)
        self.assertIn("9|3", self.post("/api/correct", dict(my_hand=[*hand, [3, 9]]), status=400)["detail"])
        self.assertEqual(self.client.get("/api/state").json()["my_hand"], view["my_hand"])

    def test_rejects_bad_moves(self):
        self.start("greedyAgent")
        res = self.post("/api/play", dict(domino=[9, 4], line=1), status=400)
        self.assertIn("in my hand", res["detail"])
        self.post("/api/play", dict(domino=[3, 9], line=0), status=400)  # my line isn't open to B
        self.post("/api/undo", status=400)


if __name__ == "__main__":
    unittest.main()
