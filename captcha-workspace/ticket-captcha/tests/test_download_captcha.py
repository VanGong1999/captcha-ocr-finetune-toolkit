import asyncio
import base64
import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from pyppeteer import launch

from src.helper.download_captcha import BrowserHandle, save_base64_img, task, tip_to_channel


RED = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
BLUE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
BROWSER_PATH = os.environ.get("CAPTCHA_BROWSER_PATH")


@unittest.skipUnless(BROWSER_PATH, "Set CAPTCHA_BROWSER_PATH to run browser tests")
class BrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.browser = await launch(
            headless=True,
            executablePath=BROWSER_PATH,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        self.addAsyncCleanup(self.browser.close)
        self.page = await self.browser.newPage()
        self.handle = BrowserHandle.__new__(BrowserHandle)
        self.handle.browser = None
        self.handle.page = self.page
        self.handle._prev = None

    async def test_fill_new_form_uses_check_code_last_six_digits(self):
        await self.page.setContent("""<form>
            <div class="t-form-item__fpdm"><input></div>
            <div class="t-form-item__fphm"><input></div>
            <div class="t-form-item__kprq"><input></div>
            <div class="t-form-item__kpje"><label>校验码</label><input></div>
            </form>""")
        await asyncio.wait_for(
            self.handle._fill_basement(
                "044001900111", "12345678", "20240801", "12345678901234567890"
            ),
            1,
        )
        values = await self.page.evaluate(
            "() => [...document.querySelectorAll('input')].map(e => e.value)"
        )
        self.assertEqual(values, ["044001900111", "12345678", "20240801", "567890"])

    async def test_legacy_form_still_accepts_invoice_values(self):
        await self.page.setContent(
            '<input id="fpdm"><input id="fphm"><input id="kprq"><input id="kjje">'
        )
        await self.handle._fill_basement(
            "044001900111", "12345678", "20240801", "123456"
        )
        values = await self.page.evaluate(
            "() => [...document.querySelectorAll('input')].map(e => e.value)"
        )
        self.assertEqual(values, ["044001900111", "12345678", "20240801", "123456"])

    async def test_refresh_waits_for_new_image_and_reads_new_color_tip(self):
        await self.page.setContent(f"""<form><a><img width="120" height="50" src="data:image/png;base64,{RED}"></a>
            <div class="t-form-item__yzm"><div class="yzm-tips">请输入验证码图片中红色文字</div></div>
            <span class="form-box-tip__yzm">点击图片刷新</span></form>
            <script>document.querySelector('img').onclick = () => setTimeout(() => {{
                document.querySelector('img').src = 'data:image/png;base64,{BLUE}';
                document.querySelector('.yzm-tips').innerText = '请输入验证码图片中蓝色文字';
            }}, 30);</script>""")
        image, tip = await asyncio.wait_for(
            self.handle._get_verify_code(max_wait_time=0.3), 1
        )
        self.assertEqual(image, "data:image/png;base64," + BLUE)
        self.assertEqual(tip, "请输入验证码图片中蓝色文字")

    async def test_refresh_rejects_unchanged_legacy_image(self):
        await self.page.setContent(
            f'<img id="yzm_img" width="120" height="50" src="data:image/png;base64,{RED}"><div id="yzminfo">请输入验证码文字</div>'
        )
        with self.assertRaises(TimeoutError):
            await self.handle._get_verify_code(max_wait_time=0.1)


class ImageTests(unittest.TestCase):
    def test_all_prompt_is_not_black_and_original_question_is_retained(self):
        self.assertEqual(tip_to_channel('请输入验证码文字'), 'all')
        self.assertEqual(tip_to_channel('请输入黑色文字'), 'black')
        with self.assertRaises(ValueError):
            tip_to_channel('请输入红色和蓝色文字')
        with tempfile.TemporaryDirectory() as directory:
            save_base64_img('data:image/png;base64,' + RED, directory, '请输入验证码文字')
            image, = Path(directory).glob('all-*.png')
            metadata = json.loads(image.with_suffix('.json').read_text())
            self.assertEqual(metadata['target_mode'], 'all')
            self.assertEqual(metadata['source_prompt'], '请输入验证码文字')
            self.assertEqual(metadata['image_sha256'], hashlib.sha256(image.read_bytes()).hexdigest())

    def test_percent_encoded_base64_saves_original_png_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            encoded = RED[:36] + "%0A" + RED[36:]
            save_base64_img(
                "data:image/png;base64," + encoded,
                directory,
                "请输入验证码图片中蓝色文字",
            )
            files = list(Path(directory).glob("blue-*.png"))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), base64.b64decode(RED))

    def test_invalid_image_is_not_written(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_base64_img(
                    "data:image/png;base64,aGVsbG8=", directory, "请输入验证码文字"
                )
            self.assertEqual(list(Path(directory).iterdir()), [])


class LifecycleTests(unittest.TestCase):
    @unittest.skipUnless(BROWSER_PATH, "Set CAPTCHA_BROWSER_PATH to run browser tests")
    def test_browser_uses_desktop_viewport(self):
        class LocalBrowser(BrowserHandle):
            async def _init(self):
                self.url = 'data:text/html,<input id="fpdm">'
                await super()._init()

        browser = LocalBrowser(debug=False, browser_path=BROWSER_PATH)
        try:
            self.assertEqual(browser.page.viewport, {"width": 1920, "height": 1080})
        finally:
            browser.close()

    def test_public_refresh_times_out_even_if_browser_call_hangs(self):
        class HangingBrowser(BrowserHandle):
            async def _init(self):
                pass

            async def _get_verify_code(self, max_wait_time):
                await asyncio.sleep(0.05)

        browser = HangingBrowser()
        try:
            with self.assertRaises(TimeoutError):
                browser.get_verify_code(max_wait_time=0.01)
        finally:
            browser.close()


class TaskTests(unittest.TestCase):
    def test_zero_count_downloads_until_interrupted_and_waits_between_images(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:

            class Browser:
                attempts = 0
                closed = False

                def __init__(self, **kwargs):
                    pass

                def fill_basement(self, *args):
                    pass

                def get_verify_code(self):
                    self.attempts += 1
                    if self.attempts == 4:
                        raise KeyboardInterrupt()
                    return "data:image/png;base64," + RED, "请输入验证码文字"

                def wait(self, seconds):
                    events.append((len(list(Path(directory).glob("*.png"))), seconds))

                def close(self):
                    Browser.closed = True

            invoice = pd.DataFrame(
                [
                    dict(
                        InvCode="044001900111",
                        InvNum="12345678",
                        InvDate="20240801",
                        InvCheckCode="123456",
                    )
                ]
            )
            with patch("src.helper.download_captcha.BrowserHandle", Browser):
                with self.assertRaises(KeyboardInterrupt):
                    task(invoice, directory, 0, min_interval=10, max_interval=20)
            self.assertEqual(len(list(Path(directory).glob("*.png"))), 3)
            self.assertEqual([count for count, _ in events], [1, 2, 3])
            self.assertTrue(all(10 <= seconds <= 20 for _, seconds in events))
            self.assertTrue(Browser.closed)

    def test_waits_after_each_saved_image_except_the_last(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:

            class Browser:
                def __init__(self, **kwargs):
                    pass

                def fill_basement(self, *args):
                    pass

                def get_verify_code(self):
                    events.append(("refresh", len(list(Path(directory).glob("*.png")))))
                    return "data:image/png;base64," + RED, "请输入验证码文字"

                def wait(self, seconds):
                    events.append(
                        ("wait", len(list(Path(directory).glob("*.png"))), seconds)
                    )

                def close(self):
                    pass

            invoice = pd.DataFrame(
                [
                    dict(
                        InvCode="044001900111",
                        InvNum="12345678",
                        InvDate="20240801",
                        InvCheckCode="123456",
                    )
                ]
            )
            with patch("src.helper.download_captcha.BrowserHandle", Browser):
                task(invoice, directory, 3)
            self.assertEqual(
                [e[:2] for e in events],
                [
                    ("refresh", 0),
                    ("wait", 1),
                    ("refresh", 1),
                    ("wait", 2),
                    ("refresh", 2),
                ],
            )
            for event in events:
                if event[0] == "wait":
                    self.assertGreaterEqual(event[2], 3)
                    self.assertLessEqual(event[2], 10)

    def test_failed_attempt_does_not_count_as_download_and_browser_closes(self):
        class Browser:
            closed = False
            attempts = 0

            def __init__(self, **kwargs):
                pass

            def fill_basement(self, *args):
                pass

            def get_verify_code(self):
                self.attempts += 1
                if self.attempts == 1:
                    raise TimeoutError("temporary failure")
                return "data:image/png;base64," + RED, "请输入验证码文字"

            def close(self):
                Browser.closed = True

        invoice = pd.DataFrame(
            [
                dict(
                    InvCode="044001900111",
                    InvNum="12345678",
                    InvDate="20240801",
                    InvCheckCode="123456",
                )
            ]
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.helper.download_captcha.BrowserHandle", Browser),
        ):
            task(invoice, directory, 1)
            self.assertEqual(len(list(Path(directory).glob("*.png"))), 1)
            self.assertTrue(Browser.closed)


if __name__ == "__main__":
    unittest.main()
