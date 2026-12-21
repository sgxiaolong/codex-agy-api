"""Offline tests for remote image transport and redirects."""
import os
import socket
import unittest
from email.message import Message
from unittest.mock import MagicMock, patch

from codex_agy_api.errors import BadRequestError
from codex_agy_api.media import fetch_image_from_url


def response(status, location=None):
    response = MagicMock(status=status, headers=Message())
    response.__enter__.return_value = response
    response.headers["Content-Type"] = "image/png"
    if location:
        response.headers["Location"] = location
    response.read.return_value = b"image"
    return response


@patch.dict(os.environ, {"IMAGE_URL_PROXY": "http://127.0.0.1:8888"})
class ImageTransportTests(unittest.TestCase):
    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    @patch("codex_agy_api.media.http.client.HTTPConnection")
    @patch("codex_agy_api.media.socket.getaddrinfo", side_effect=socket.gaierror("local DNS unavailable"))
    def test_redirect_uses_dedicated_proxy_for_each_hop(self, dns, http, https):
        http.return_value.getresponse.return_value = response(302, "https://cdn.example.org/output?q=1")
        https.return_value.getresponse.return_value = response(200)
        result = fetch_image_from_url("http://images.example.org/input", where="image")
        self.assertEqual(result.mime_type, "image/png")
        dns.assert_not_called()
        for conn, host, port in ((http, "images.example.org", 80), (https, "cdn.example.org", 443)):
            self.assertEqual(conn.call_args.args, ("127.0.0.1", 8888))
            conn.return_value.set_tunnel.assert_called_once_with(host, port)
            conn.return_value.close.assert_called_once()
        self.assertEqual(https.return_value.request.call_args.args[1], "/output?q=1")

    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    @patch("codex_agy_api.media.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("10.0.0.9", 0))])
    def test_proxy_does_not_consult_poisoned_local_dns(self, dns, https):
        https.return_value.getresponse.return_value = response(200)
        fetch_image_from_url("https://images.example.org./img", where="image")
        dns.assert_not_called()
        https.return_value.set_tunnel.assert_called_once_with("images.example.org", 443)

    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    @patch("codex_agy_api.media.socket.getaddrinfo", side_effect=AssertionError("unexpected lookup"))
    def test_proxy_blocks_local_names_and_non_public_literals(self, dns, https):
        for host in ("localhost", "node.LOCALHOST.", "printer.local", "x.internal", "single",
                     "169.254.169.254", "192.168.0.1", "[::1]", "[::ffff:127.0.0.1]", "127.1",
                     "2130706433", "0x7f000001", "127.0.0.1.", "224.0.0.1", "a..local"):
            with self.subTest(host=host), self.assertRaises(BadRequestError):
                fetch_image_from_url(f"https://{host}/img", where="image")
        https.assert_not_called()
        dns.assert_not_called()

    @patch.dict(os.environ, {"IMAGE_URL_PROXY": ""})
    @patch("codex_agy_api.media.urllib.request.build_opener")
    @patch("codex_agy_api.media.socket.getaddrinfo")
    def test_system_path_still_requires_safe_local_dns(self, dns, opener):
        dns.side_effect = [socket.gaierror("lookup failed"), [(2, 1, 6, "", ("10.0.0.7", 0))]]
        for _ in range(2):
            with self.assertRaises(BadRequestError):
                fetch_image_from_url("https://images.example.org/test", where="image")
        self.assertEqual(dns.call_count, 2)
        opener.assert_not_called()

    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    def test_proxy_failure_does_not_fall_back_to_direct_download(self, https):
        https.return_value.getresponse.side_effect = OSError("proxy unavailable")
        with patch("codex_agy_api.media.urllib.request.build_opener") as direct:
            with self.assertRaises(BadRequestError):
                fetch_image_from_url("https://images.example.org/test", where="image")
            direct.assert_not_called()

    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    def test_reject_private_redirect_before_connecting(self, https):
        https.return_value.getresponse.return_value = response(302, "https://127.0.0.1/private")
        with self.assertRaises(BadRequestError) as blocked:
            fetch_image_from_url("https://1.1.1.1/test", where="image")
        self.assertEqual(blocked.exception.error_code, "blocked_image_url")
        self.assertEqual(https.call_count, 1)

    @patch("codex_agy_api.media.http.client.HTTPSConnection")
    def test_size_limit_and_redirect_loop(self, https):
        for status, count in [(200, 1), (302, 6)]:
            https.reset_mock()
            https.return_value.getresponse.return_value = response(status, "/loop")
            with self.assertRaises(BadRequestError):
                fetch_image_from_url("https://1.1.1.1/test", where="image", max_bytes=2)
            self.assertEqual(https.call_count, count)

    @patch.dict(os.environ, {"IMAGE_URL_PROXY": ""})
    @patch("codex_agy_api.media.urllib.request.build_opener")
    def test_system_proxy_also_validates_each_redirect(self, opener):
        opener.return_value.open.return_value = response(307, "http://127.0.0.1/local")
        with self.assertRaises(BadRequestError) as blocked:
            fetch_image_from_url("https://1.1.1.1/test", where="image")
        self.assertEqual(blocked.exception.error_code, "blocked_image_url")
        opener.return_value.open.assert_called_once()
