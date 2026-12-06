import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConnectionTests(unittest.TestCase):
    def test_incomplete_browser_connection_does_not_block_other_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / 'manifest.json').write_text('[]')
            (data / 'annotations.jsonl').touch()
            (data / 'dict.txt').write_text('A\n')
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            child = subprocess.Popen([sys.executable, str(ROOT / 'scripts/annotate.py'),
                '--data', str(data), '--dict', str(data / 'dict.txt'), '--port', str(port)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            idle = None
            try:
                url = f'http://127.0.0.1:{port}'
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(url + '/data', timeout=.2) as response:
                            response.read()
                        break
                    except OSError:
                        time.sleep(.02)
                idle = socket.create_connection(('127.0.0.1', port), timeout=1)
                idle.sendall(b'GET / HTTP/1.1\r\n')  # Browser has not finished headers.
                with urllib.request.urlopen(url + '/data', timeout=1) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(json.loads(response.read())['rows'], [])
            finally:
                if idle:
                    idle.close()
                child.terminate()
                child.wait(timeout=5)
