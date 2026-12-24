"""A small local web page to try the models this package can run.

The page is a demonstrator of the public API: the model list and every form field come from
the capability registry (`MusicModelCapabilitiesRegistry`), weights are fetched through the
backends' own download rules, and generation goes through `MusicManager.generate_audio`. The
server is the standard library's `http.server`; the page is one HTML file with plain JavaScript.

    abstractmusic webui            # http://127.0.0.1:8765
    python -m abstractmusic webui --port 9000 --no-open
"""

from .server import DEFAULT_HOST, DEFAULT_PORT, WebUIState, create_server, serve

__all__ = ["DEFAULT_HOST", "DEFAULT_PORT", "WebUIState", "create_server", "serve"]
