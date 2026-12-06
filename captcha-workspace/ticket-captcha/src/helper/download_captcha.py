"""
下载国税网验证码，默认保存到dataset/origin
"""

import os
import re
import time
import asyncio
import base64
import hashlib
import json
import random
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
from loguru import logger
from pyppeteer import launch


class BrowserHandle:
    """浏览器操作"""

    image_selector = "#yzm_img, form a img"
    tip_selector = "#yzminfo, .t-form-item__yzm .yzm-tips"

    def __init__(self, debug=True, browser_path=None):
        self.url = "https://inv-veri.chinatax.gov.cn/"
        self.debug = debug
        self.browser = None
        self.browser_path = browser_path
        self._prev = None
        self._loop = asyncio.new_event_loop()
        try:
            self._call_async_func(self._init)
        except BaseException:
            self.close()
            raise

    def _call_async_func(self, func, *args, timeout=45, **kwargs):
        return self._loop.run_until_complete(
            asyncio.wait_for(func(*args, **kwargs), timeout=timeout)
        )

    def fill_basement(self, inv_code, inv_num, inv_date, inv_chk):
        return self._call_async_func(
            self._fill_basement, inv_code, inv_num, inv_date, inv_chk
        )

    def get_verify_code(self, max_wait_time=15):
        return self._call_async_func(
            self._get_verify_code, max_wait_time=max_wait_time, timeout=max_wait_time
        )

    def wait(self, seconds):
        self._call_async_func(asyncio.sleep, seconds, timeout=seconds + 5)

    def close(self):
        if not self._loop.is_closed():
            try:
                self._call_async_func(self._close, timeout=10)
            finally:
                self._loop.close()

    async def _init(self):
        logger.info("正在启动浏览器并打开税务网站")
        self.browser = await launch(
            headless=(not self.debug),
            ignoreHTTPSErrors=True,
            defaultViewport={"width": 1920, "height": 1080},
            executablePath=self.browser_path,
            loop=self._loop,
            args=[
                "--disable-infobars",
                "--start-maximized",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        self.page = await self.browser.newPage()
        await self.page.evaluate(
            """() =>{ Object.defineProperties(navigator,{ webdriver:{ get: () => false } }) }"""
        )
        response = await self.page.goto(self.url)
        if response is not None and response.status >= 400:
            raise RuntimeError(f"税务网站访问失败：HTTP {response.status}")
        await self.page.waitForSelector("#fpdm, .t-form-item__fpdm input", visible=True)
        logger.info("查验页面已就绪")

    async def _fill_basement(self, inv_code, inv_num, inv_date, inv_chk):
        """填写基础信息"""
        fields = [
            ("#fpdm, .t-form-item__fpdm input", inv_code),
            ("#fphm, .t-form-item__fphm input", inv_num),
            ("#kprq, .t-form-item__kprq input", inv_date),
            ("#kjje, .t-form-item__kpje input", inv_chk),
        ]
        for selector, value in fields:
            element = await self.page.waitForSelector(selector, visible=True)
            if selector == fields[-1][0]:
                label = await self.page.evaluate("""() => {
                    const e = document.querySelector('.t-form-item__kpje label');
                    return e ? e.textContent : '';
                }""")
                if "校验码" in label:
                    value = value[-6:]
            await element.click({"clickCount": 3})
            await element.type(value)
            # 日期选择器和表单校验在失焦时更新状态。
            await element.press("Tab")

    async def _refresh_verify_code(self, max_wait_time=15):
        """refresh verify code"""
        ele_refresh = await self.page.waitForSelector(
            self.image_selector, visible=True, timeout=max_wait_time * 1000
        )
        await ele_refresh.click()

    async def _get_verify_code(self, max_wait_time=15):
        """get verify code"""
        before = await self.page.evaluate(
            "selector => document.querySelector(selector)?.src || ''",
            self.image_selector,
        )
        await self._refresh_verify_code(max_wait_time)
        deadline = time.monotonic() + max_wait_time
        while time.monotonic() < deadline:
            image, tip, loaded = await self.page.evaluate(
                """(imageSelector, tipSelector) => {
                const image = document.querySelector(imageSelector);
                const tip = document.querySelector(tipSelector);
                return [image ? image.src : '', tip ? tip.textContent.trim() : '',
                        !!image && image.complete && image.naturalWidth > 0];
            }""",
                self.image_selector,
                self.tip_selector,
            )
            digest = hashlib.md5(image.encode("utf-8")).hexdigest()
            if (
                loaded
                and image.startswith("data:image/png;base64,")
                and image != before
                and digest != self._prev
            ):
                try:
                    tip_to_channel(tip)
                except ValueError:
                    pass
                else:
                    self._prev = digest
                    return image, tip
            await asyncio.sleep(0.1)
        raise TimeoutError(f"{max_wait_time} 秒内未获取到新的验证码图片和颜色提示")

    async def _close(self):
        if self.browser:
            await self.browser.close()
            self.browser = None


def tip_to_channel(tip: str):
    if not isinstance(tip, str):
        raise ValueError('验证码提示必须为文字')
    tip = re.sub(r"\s+", "", tip)
    if tip in ("请输入验证码文字", "请输入验证码图片中文字"):
        return 'all'
    match = re.fullmatch(r'请输入(?:验证码图片中)?(红色|蓝色|黄色|黑色)文字', tip)
    if match:
        return {'红色':'red','蓝色':'blue','黄色':'yellow','黑色':'black'}[match[1]]
    raise ValueError(f"Unknown tip message:{tip}")


def save_base64_img(base64_str: str, save_dir: str, tip: str):
    """base64对象转换为图片"""
    channel = tip_to_channel(tip)
    if not isinstance(base64_str, str) or not base64_str.startswith(
        "data:image/png;base64,"
    ):
        raise ValueError("验证码不是 PNG Base64 图片")
    base64_data = re.sub(r"\s+", "", unquote(base64_str.split(",", 1)[1]))
    byte_data = base64.b64decode(base64_data, validate=True)
    if not byte_data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("验证码数据不是 PNG 图片")
    os.makedirs(save_dir, exist_ok=True)
    file_path = Path(save_dir) / f"{channel}-{time.time_ns()}.png"
    file_path.write_bytes(byte_data)
    file_path.with_suffix('.json').write_text(json.dumps(dict(
        source_prompt=tip, target_mode=channel,
        image_sha256=hashlib.sha256(byte_data).hexdigest(),
        source_url='https://inv-veri.chinatax.gov.cn/', schema_version=2
    ), ensure_ascii=False, indent=2))
    logger.info(f"save captcha img to {file_path}")


def task(
    inv_data: pd.DataFrame,
    save_dir,
    num,
    debug=False,
    browser_path=None,
    min_interval=3,
    max_interval=10,
):
    if num < 0 or inv_data.empty:
        raise ValueError("下载数量必须大于等于 0（0 表示不限张数），发票样例不能为空")
    if not 0 <= min_interval <= max_interval:
        raise ValueError("等待间隔必须满足 0 <= min_interval <= max_interval")
    brow = BrowserHandle(debug=debug, browser_path=browser_path)
    cnt = failures = 0
    target = str(num) if num else "不限"
    needs_invoice = True
    try:
        while num == 0 or cnt < num:
            try:
                if needs_invoice:
                    row_data = inv_data.sample(n=1).iloc[0]
                    brow.fill_basement(
                        row_data.InvCode,
                        row_data.InvNum,
                        row_data.InvDate,
                        row_data.InvCheckCode,
                    )
                    needs_invoice = False
                    logger.info("发票样例已填写，开始获取验证码")
                base64_img, tip = brow.get_verify_code()
                save_base64_img(base64_img, save_dir, tip)
            except Exception as e:
                failures += 1
                needs_invoice = True
                logger.warning(
                    f"下载失败（连续 {failures}/3 次）：{type(e).__name__}: {e}"
                )
                if failures >= 3:
                    raise RuntimeError(
                        f"连续下载失败，已保存 {cnt}/{target} 张图片：{type(e).__name__}: {e}"
                    ) from e
                continue
            cnt += 1
            failures = 0
            logger.info(f"[{cnt}/{target}] 验证码已保存")
            if num == 0 or cnt < num:
                interval = random.uniform(min_interval, max_interval)
                logger.info(f"等待 {interval:.2f} 秒后刷新下一张验证码")
                brow.wait(interval)
    finally:
        brow.close()
