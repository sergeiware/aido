"""Tests for paid_tier_gate() (T-08)."""

from __future__ import annotations

from unittest.mock import patch

from aido.video.nodes.llm_route import paid_tier_gate, run_llm_route


class TestPaidTierGate:
    def test_yes_response_returns_true(self):
        with patch("aido.video.nodes.llm_route._get_video_duration", return_value=120.0):
            with patch("aido.video.nodes.llm_route._get_gemini_spend", return_value=5.50):
                with patch("langgraph.types.interrupt", return_value="y"):
                    result = paid_tier_gate("/tmp/demo.mp4", "gemini-2.5-flash")
        assert result is True

    def test_no_response_returns_false(self):
        with patch("aido.video.nodes.llm_route._get_video_duration", return_value=120.0):
            with patch("aido.video.nodes.llm_route._get_gemini_spend", return_value=5.50):
                with patch("langgraph.types.interrupt", return_value="n"):
                    result = paid_tier_gate("/tmp/demo.mp4", "gemini-2.5-flash")
        assert result is False

    def test_empty_response_returns_false(self):
        with patch("aido.video.nodes.llm_route._get_video_duration", return_value=120.0):
            with patch("aido.video.nodes.llm_route._get_gemini_spend", return_value=0.0):
                with patch("langgraph.types.interrupt", return_value=""):
                    result = paid_tier_gate("/tmp/demo.mp4", "gemini-2.5-flash")
        assert result is False

    def test_yes_with_trailing_newline(self):
        with patch("aido.video.nodes.llm_route._get_video_duration", return_value=60.0):
            with patch("aido.video.nodes.llm_route._get_gemini_spend", return_value=0.0):
                with patch("langgraph.types.interrupt", return_value="yes\n"):
                    result = paid_tier_gate("/tmp/demo.mp4", "gemini-2.5-pro")
        assert result is True


class TestRunLlmRoutePaidTierIntegration:
    def test_paid_tier_gate_fires_before_api_call(self, tmp_path, monkeypatch):
        """When --use-paid-tier, gate must execute before any genai call."""
        monkeypatch.setenv("GEMINI_API_KEY", "key")

        from aido.video.models import SceneSegment

        scenes = [SceneSegment(scene_id=0, start_time="0", end_time="5", keyframe_path="x")]

        gate_called = []

        def _fake_gate(file_path: str, model: str) -> bool:
            gate_called.append(True)
            return False  # decline → fallback

        with patch("aido.video.nodes.llm_route.paid_tier_gate", _fake_gate):
            with patch("aido.video.nodes.llm_route._load_genai") as mock_load:
                result = run_llm_route(
                    file_path="/tmp/demo.mp4",
                    scene_list=scenes,
                    prompt="validate",
                    use_paid_tier=True,
                    output_dir=str(tmp_path),
                )
                # genai.Client should NOT have been called — gate declined
                mock_load.return_value.Client.assert_not_called()

        assert gate_called, "paid_tier_gate must be called"
        assert result.llm_fallback is True

    def test_declined_gate_produces_partial_result(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "key")
        scenes = []

        with patch("aido.video.nodes.llm_route.paid_tier_gate", return_value=False):
            with patch("aido.video.nodes.llm_route._load_genai"):
                result = run_llm_route(
                    file_path="/tmp/demo.mp4",
                    scene_list=scenes,
                    prompt="validate",
                    use_paid_tier=True,
                    output_dir=str(tmp_path),
                )
        assert result.status == "PARTIAL"
        assert result.llm_fallback is True

    def test_confirmed_gate_proceeds_to_api(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "key")

        import json
        from types import SimpleNamespace

        response_data = {"status": "PASS", "scenes": []}
        uploaded = SimpleNamespace(state=SimpleNamespace(name="ACTIVE"), name="files/x")
        response = SimpleNamespace(text=json.dumps(response_data))
        client = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
        client.files.upload.return_value = uploaded
        client.models.generate_content.return_value = response
        genai_mock = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
        genai_mock.Client.return_value = client

        with patch("aido.video.nodes.llm_route.paid_tier_gate", return_value=True):
            with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
                result = run_llm_route(
                    file_path="/tmp/demo.mp4",
                    scene_list=[],
                    prompt="validate",
                    use_paid_tier=True,
                    output_dir=str(tmp_path),
                )
        # API was actually called
        client.files.upload.assert_called_once()
        assert result.llm_fallback is False
