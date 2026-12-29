"""Unit and live stdio integration tests for the agent-tracer MCP server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_tracer.mcp_server import (
    ALLOWED_ROOTS_ENV,
    TOOLS,
    get_allowed_roots,
    handle_request,
    validate_sandboxed_path,
)
from agent_tracer.samples import get_sample_jsonl

SERVER_SCRIPT = (
    Path(__file__).resolve().parents[1] / "src" / "agent_tracer" / "mcp_server.py"
)


def _assert_array_schemas_have_items(node: object, path: str = "root") -> None:
    if isinstance(node, dict):
        if node.get("type") == "array":
            assert "items" in node, f"Array schema at {path} missing 'items'"
        for key, value in node.items():
            _assert_array_schemas_have_items(value, f"{path}.{key}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_array_schemas_have_items(item, f"{path}[{idx}]")


class TestMcpServer(unittest.TestCase):
    def test_all_array_schemas_define_items(self) -> None:
        for tool in TOOLS:
            _assert_array_schemas_have_items(tool["inputSchema"], tool["name"])

    def test_initialize_echoes_supported_versions(self) -> None:
        for version in ("2025-06-18", "2025-03-26", "2024-11-05"):
            resp = handle_request(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": version}}
            )
            assert resp is not None
            self.assertEqual(resp["result"]["protocolVersion"], version)
            self.assertEqual(resp["result"]["serverInfo"]["name"], "agent-tracer")
            self.assertEqual(resp["result"]["serverInfo"]["version"], "1.0.0")

    def test_notifications_without_id_are_ignored(self) -> None:
        self.assertIsNone(
            handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

    def test_ping_and_unknown_method(self) -> None:
        ping = handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping is not None
        self.assertEqual(ping["result"], {})

        missing = handle_request({"jsonrpc": "2.0", "id": 3, "method": "no/suchMethod"})
        assert missing is not None
        self.assertEqual(missing["error"]["code"], -32601)

    def test_live_stdio_mcp_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_out = Path(tmp) / "mcp_waterfall.html"
            requests = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "analyze_trace", "arguments": {"sample": "healthy"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "detect_anomalies", "arguments": {"sample": "loop_storm"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "summarize_session_costs",
                        "arguments": {"samples": ["healthy", "loop_storm"]},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "render_waterfall_html",
                        "arguments": {
                            "sample": "timeout_cascade",
                            "output_path": str(html_out),
                        },
                    },
                },
            ]
            stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
            env = {**os.environ, ALLOWED_ROOTS_ENV: tmp}
            proc = subprocess.run(
                [sys.executable, str(SERVER_SCRIPT)],
                input=stdin_payload,
                text=True,
                capture_output=True,
                check=True,
                env=env,
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            # 7 requests with 'id'; notification must produce zero output lines.
            self.assertEqual(len(lines), 7)
            responses = [json.loads(ln) for ln in lines]
            by_id = {r["id"]: r for r in responses}

            self.assertEqual(by_id[1]["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(by_id[2]["result"], {})
            tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "analyze_trace",
                    "detect_anomalies",
                    "summarize_session_costs",
                    "render_waterfall_html",
                },
            )
            self.assertEqual(by_id[4]["result"]["structuredContent"]["trace_id"], "trace-healthy-001")
            self.assertGreaterEqual(by_id[5]["result"]["structuredContent"]["anomaly_count"], 3)
            self.assertEqual(by_id[6]["result"]["structuredContent"]["trace_count"], 2)
            self.assertTrue(html_out.exists())
            self.assertIn("trace-timeout-cascade-003", html_out.read_text(encoding="utf-8"))
            self.assertIn("Starting agent-tracer stdio MCP server", proc.stderr)

    def test_sandbox_allows_valid_paths_within_configured_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            trace_file = root / "traces" / "healthy.jsonl"
            trace_file.parent.mkdir(parents=True)
            trace_file.write_text(get_sample_jsonl("healthy"), encoding="utf-8")
            out_file = root / "reports" / "out.html"

            with patch.dict(os.environ, {ALLOWED_ROOTS_ENV: str(root)}):
                resp = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "analyze_trace",
                            "arguments": {"file_path": str(trace_file)},
                        },
                    }
                )
                assert resp is not None
                self.assertFalse(resp["result"].get("isError", False))
                self.assertEqual(
                    resp["result"]["structuredContent"]["trace_id"], "trace-healthy-001"
                )

                render_resp = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "render_waterfall_html",
                            "arguments": {
                                "file_path": str(trace_file),
                                "output_path": str(out_file),
                            },
                        },
                    }
                )
                assert render_resp is not None
                self.assertFalse(render_resp["result"].get("isError", False))
                self.assertTrue(out_file.exists())

    def test_sandbox_rejects_path_traversal_prefix_collision_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "workspace"
            root.mkdir()
            sibling = base / "workspace_evil"
            sibling.mkdir()
            secret = sibling / "secret.jsonl"
            secret.write_text(get_sample_jsonl("healthy"), encoding="utf-8")

            link_read = root / "escape_read.jsonl"
            link_read.symlink_to(secret)
            link_write_existing = root / "escape_write.html"
            link_write_existing.symlink_to(sibling / "pwned.html")
            link_dir = root / "escape_dir"
            link_dir.symlink_to(sibling)

            # Explicit allowed_roots check for null byte, empty, directory, and root itself.
            for bad in ("", "   ", "ok\x00evil.jsonl", str(root), str(link_dir)):
                with self.assertRaises(ValueError):
                    validate_sandboxed_path(bad, allowed_roots=[root])

            # Reject relative traversal, absolute escape, sibling prefix collision,
            # home expansion escape, and symlink escapes (existing & dangling).
            escape_candidates = [
                str(root / ".." / "workspace_evil" / "secret.jsonl"),
                str(secret),
                "/etc/passwd",
                "~/.ssh/id_rsa",
                str(link_read),
                str(link_write_existing),
                str(link_dir / "nested.html"),
            ]
            with patch.dict(os.environ, {ALLOWED_ROOTS_ENV: str(root)}):
                for tool_name in (
                    "analyze_trace",
                    "detect_anomalies",
                    "summarize_session_costs",
                    "render_waterfall_html",
                ):
                    for bad_path in escape_candidates:
                        resp = handle_request(
                            {
                                "jsonrpc": "2.0",
                                "id": 20,
                                "method": "tools/call",
                                "params": {"name": tool_name, "arguments": {"file_path": bad_path}},
                            }
                        )
                        assert resp is not None
                        self.assertTrue(
                            resp["result"].get("isError", False),
                            f"{tool_name} accepted escaping file_path={bad_path!r}",
                        )
                        self.assertIn("escapes allowed workspace roots", resp["result"]["content"][0]["text"])

                for bad_out in (
                    str(root / ".." / "workspace_evil" / "evil.html"),
                    str(sibling / "evil.html"),
                    str(link_write_existing),
                    str(link_dir / "evil.html"),
                    str(root),
                    "evil\x00.html",
                    "~/.evil.html",
                ):
                    resp = handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 21,
                            "method": "tools/call",
                            "params": {
                                "name": "render_waterfall_html",
                                "arguments": {"sample": "healthy", "output_path": bad_out},
                            },
                        }
                    )
                    assert resp is not None
                    self.assertTrue(
                        resp["result"].get("isError", False),
                        f"render_waterfall_html accepted escaping output_path={bad_out!r}",
                    )
                self.assertFalse((sibling / "evil.html").exists())
                self.assertFalse((sibling / "pwned.html").exists())

    def test_default_allowed_roots_ignore_empty_env_and_reject_outside_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.html"
            with patch.dict(os.environ, {ALLOWED_ROOTS_ENV: f"  {os.pathsep}  "}):
                roots = get_allowed_roots()
                self.assertTrue(len(roots) >= 1)
                self.assertIn(Path.cwd().resolve(strict=False), roots)
                resp = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 30,
                        "method": "tools/call",
                        "params": {
                            "name": "render_waterfall_html",
                            "arguments": {"sample": "healthy", "output_path": str(outside)},
                        },
                    }
                )
                assert resp is not None
                self.assertTrue(resp["result"].get("isError", False))
                self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
