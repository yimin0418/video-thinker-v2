"""Exercise the public registration path through the normal CLI and cache."""
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from runtime.models.model_calls import read_json, save_json
from workflows import registry
from workflows.synthesis import DEFAULT_CONFIG, ROOT, configuration, parse_args, run


class ModeRegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.argv = ["--annotation", str(ROOT / "examples/annotations/relations_fixture.json"),
                     "--out-dir", str(self.root)]

    def test_catalog_can_be_queried_without_input(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
            parse_args(["--list-modes"])
        self.assertEqual(exit_code.exception.code, 0)
        catalog = json.loads(output.getvalue())
        self.assertEqual({m["name"]: m["uses_agent"] for m in catalog},
                         {"workflow": False, "hybrid": True, "agent": True})
        for row in catalog:
            mode = registry.get_mode(row["name"])
            self.assertEqual((row["control"], row["version"]), (mode.control, mode.version))

    def test_legacy_imports_share_the_same_controllers_and_registrations(self):
        from workflows import agent_control, base, control, modes

        self.assertIs(control.ControlContext, base.ControlContext)
        self.assertIs(registry.get_mode("workflow").run, modes.workflow)
        self.assertIs(registry.get_mode("hybrid").run, agent_control.hybrid)
        self.assertIs(registry.get_mode("agent").run, agent_control.agent)
        with patch.dict(registry._registry):
            modes.register_mode("legacy", control="workflow", version="1",
                                description="Use the legacy import")(modes.workflow)
            self.assertIs(registry.get_mode("legacy"), modes.get_mode("legacy"))

    def test_registered_controller_uses_shared_tools_and_has_versioned_cache(self):
        def first_state(ctx):
            selected, = ctx.generate("state_change")
            selected["options"].clear()
            selected["answer"] = "tampered"
            ctx.submit(selected["id"])
            ctx.stop("completed")

        keys = []
        for version in ("1", "2"):
            with patch.dict(registry._registry):
                register = registry.register_mode("first_state", control="workflow",
                                                  description="Try a state change", version=version)
                register(first_state)
                with self.assertRaisesRegex(ValueError, "already registered"):
                    register(first_state)
                result = run(parse_args([*self.argv, "--mode", "first_state"]))
                self.assertEqual(result["errors"], 0, result)
                self.assertEqual(result["by_family"], {"state_change": 1})
                self.assertEqual(result["mode_version"], version)
                self.assertEqual(result["model_requests"], 0)
                row = json.loads((self.root / "candidates.jsonl").read_text())
                self.assertEqual(row["options"][row["answer"]], "amber, then green")
                keys.append(result["inputs"][0]["item"])
        self.assertNotEqual(*keys)
        with self.assertRaises(ValueError):
            registry.get_mode("first_state")
        for name, control in [("../bad", "agent"), ("valid", "unknown")]:
            with self.assertRaises(ValueError):
                registry.register_mode(name, control=control, description="invalid", version="1")

    def test_config_and_cli_precedence_and_invalid_modes(self):
        path = self.root / "config.json"
        argv = [*self.argv, "--config", str(path)]
        legacy = read_json(DEFAULT_CONFIG)
        legacy.pop("mode", None)
        save_json(path, legacy)
        self.assertEqual(configuration(parse_args(argv))["mode"], "workflow")
        cfg = dict(read_json(DEFAULT_CONFIG), mode="hybrid", agent_steps=5)
        save_json(path, cfg)
        with self.assertRaisesRegex(ValueError, "requires --backend"):
            configuration(parse_args(argv))
        overridden = configuration(parse_args([*argv, "--mode", "workflow"]))
        self.assertEqual(overridden["mode"], "workflow")
        self.assertNotIn("agent_steps", overridden)
        with self.assertRaisesRegex(ValueError, "requires an agent"):
            configuration(parse_args([*argv, "--mode", "workflow", "--agent-steps", "1"]))
        http = [*argv, "--backend", "http"]
        self.assertEqual(configuration(parse_args(http))["agent_steps"], 5)
        agent = configuration(parse_args([*http, "--mode", "agent", "--agent-steps", "7"]))
        self.assertEqual((agent["mode"], agent["control"], agent["agent_steps"]), ("agent", "agent", 7))
        for change in (dict(agent_steps=True), dict(agent_steps=0), dict(agent_steps=65),
                       dict(mode="importme"), dict(mode="pkg.module:run")):
            save_json(path, dict(cfg, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                configuration(parse_args(http))
