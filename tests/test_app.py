"""The advisor web app, driven through its HTTP API."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from dominoes.agents import LineValueAgent
from dominoes.app import create_app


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
        self.client = TestClient(create_app(agents_dir, "*.pt", self.games))

    def test_offers_only_loadable_agents(self):
        config = self.client.get("/api/config").json()
        self.assertEqual([a["name"] for a in config["trained_agents"]], ["lineValueAgent"])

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

    def test_rejects_bad_moves(self):
        self.start("greedyAgent")
        res = self.post("/api/play", dict(domino=[9, 4], line=1), status=400)
        self.assertIn("in my hand", res["detail"])
        self.post("/api/play", dict(domino=[3, 9], line=0), status=400)  # my line isn't open to B
        self.post("/api/undo", status=400)


if __name__ == "__main__":
    unittest.main()
