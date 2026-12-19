"""Offline checks against the shipped MoBack LiteGraph files, not API substitutes."""

import json
from pathlib import Path
import unittest


FOLDER = Path(__file__).resolve().parents[1] / "examples/workflows/110-moback"


def workflow(mode):
    path, = FOLDER.glob(f"MoBack_{mode}_*.json")
    graph = json.loads(path.read_bytes())
    return graph, {n["id"]: n for n in graph["nodes"]}


def upstream(nodes, graph, destination, port):
    slot, = (i for i, p in enumerate(nodes[destination]["inputs"]) if p["name"] == port)
    link = nodes[destination]["inputs"][slot]["link"]
    if link is None:
        return None
    edge, = (e for e in graph["links"] if e[0] == link)
    return edge[1], edge[2]


class MoBackWorkflows(unittest.TestCase):
    def test_exported_links_and_edit_defaults(self):
        for mode in "ABC":
            with self.subTest(mode=mode):
                graph, nodes = workflow(mode)
                links = graph["links"]
                self.assertEqual(len(links), len({edge[0] for edge in links}))
                self.assertGreaterEqual(graph["last_link_id"], max(edge[0] for edge in links))
                for link, src, out, dst, slot, kind in links:
                    output = nodes[src]["outputs"][out]
                    target = nodes[dst]["inputs"][slot]
                    self.assertIn(link, output["links"])
                    self.assertEqual((target["link"], target["type"], output["type"]), (link, kind, kind))
                self.assertEqual(upstream(nodes, graph, 3, "moback_model"), (1, 0))
                self.assertEqual(upstream(nodes, graph, 3, "video"), (2, 0))
                self.assertIsNone(upstream(nodes, graph, 3, "images"))
                self.assertEqual(upstream(nodes, graph, 3, "reference_images"), None if mode == "A" else (5, 0))
                self.assertEqual(upstream(nodes, graph, 4, "video"), (3, 0))
                values = nodes[3]["widgets_values"]
                self.assertTrue(values[0].startswith(mode))
                self.assertEqual(values[2:7], [42, "fixed", 49, 0, 1])
                self.assertEqual(values[8:14], ["strict", "original", 896, 864, 480, "auto"])
                self.assertEqual(values[14:], ["pytorch" if mode == "A" else "auto", 25.0])

    def test_text_and_single_background_have_no_fixed_frame(self):
        for mode in "AB":
            with self.subTest(mode=mode):
                _, nodes = workflow(mode)
                self.assertEqual(nodes[3]["widgets_values"][7], "")

    def test_edited_frame_uses_extractor_as_only_frame_selector(self):
        graph, nodes = workflow("C")
        self.assertEqual(nodes[6]["type"], "MiniMaxH3MoBackAnchorsT8")
        self.assertEqual(nodes[6]["widgets_values"], ["0"])
        self.assertEqual(upstream(nodes, graph, 6, "video"), (2, 0))
        self.assertEqual(upstream(nodes, graph, 7, "images"), (6, 0))
        self.assertEqual(upstream(nodes, graph, 3, "anchor_frames"), (6, 1))
        widget, = (p for p in nodes[3]["inputs"] if p["name"] == "anchor_frames")
        self.assertEqual(widget["widget"]["name"], "anchor_frames")
        self.assertNotRegex(nodes[3]["widgets_values"][1], r"(?i)\bframe\s+\d+")


if __name__ == "__main__":
    unittest.main()
