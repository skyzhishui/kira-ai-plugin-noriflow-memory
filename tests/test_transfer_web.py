"""Run the settings page against isolated API fixtures with NORIFLOW_TEST_BROWSER=1."""

import asyncio
import os
import unittest
from pathlib import Path
from urllib.parse import urlsplit

WEB = Path(__file__).resolve().parents[1] / "web"


@unittest.skipUnless(
    os.getenv("NORIFLOW_TEST_BROWSER") == "1", "requires Playwright and Chromium"
)
class TransferWebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from playwright.async_api import async_playwright

        pw = await async_playwright().start()
        self.addAsyncCleanup(pw.stop)
        browser = await pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        self.addAsyncCleanup(browser.close)
        self.page = await browser.new_page()
        self.page.set_default_timeout(5000)
        self.requests = []
        self.running = True
        self.reads = 0
        self.initial_revision = "initial"
        self.fail_refresh = False
        self.put_gate = asyncio.Event()
        self.put_gate.set()
        self.put_started = asyncio.Event()
        self.transfer_gate = asyncio.Event()
        self.transfer_gate.set()
        self.values = {
            "storage_backend": "sqlite",
            "recall_top_k": 5,
            "local": False,
            "remote": ["a"],
        }
        self.schema = {
            key: {"type": kind}
            for key, kind in (
                ("storage_backend", "str"),
                ("recall_top_k", "int"),
                ("local", "bool"),
                ("remote", "list"),
            )
        }
        await self.page.route("**/*", self.route)
        self.save = self.page.get_by_role("button", name="保存配置", exact=True)
        self.card = self.page.locator(".transfer-card")

    async def open_settings(self):
        await self.page.goto("http://localhost/index.html#settings")
        if self.running:
            await self.card.locator("progress").wait_for()

    async def route(self, route):
        path = urlsplit(route.request.url).path
        if path in ("/index.html", "/memory.css", "/memory.js", "/transfer.js"):
            return await route.fulfill(path=WEB / path[1:])
        if path.endswith("/transfer"):
            if not self.transfer_gate.is_set():
                await self.transfer_gate.wait()
            running = self.running
            if not running:
                self.values.update(
                    storage_backend="postgres", recall_top_k=9, remote=["b", "c"]
                )
            return await route.fulfill(
                json={
                    "ready": True,
                    "backend": self.values["storage_backend"],
                    "revision": "initial" if running else "switched",
                    "history": [],
                    "job": {
                        "running": running,
                        "switched": not running,
                        "started": 1,
                        "copied": 1,
                    },
                }
            )
        if path.endswith("/config"):
            if route.request.method == "PUT":
                self.requests.append(route.request.post_data_json)
                if not self.put_gate.is_set():
                    self.put_started.set()
                    await self.put_gate.wait()
                return await route.fulfill(
                    json={"revision": "saved", "saved": True, "changes": 1}
                )
            self.reads += 1
            if self.fail_refresh and self.reads == 2:
                return await route.fulfill(status=503, json={"detail": "模拟同步失败"})
            return await route.fulfill(
                json={
                    "values": self.values,
                    "revision": self.initial_revision
                    if self.reads == 1
                    else "switched",
                    "schema": self.schema,
                    "groups": [{"label": "测试", "fields": list(self.schema)}],
                }
            )
        await route.abort()

    def field(self, name):
        return (
            self.page.locator(".cfg-field")
            .filter(has=self.page.get_by_text(name, exact=True))
            .locator("input,textarea")
        )

    async def submit(self, expected):
        async with self.page.expect_response(lambda r: r.request.method == "PUT"):
            await self.save.click()
        self.assertEqual(self.requests, [{"values": expected, "revision": "switched"}])

    async def test_conflict_preserves_edits_and_refreshes_clean_fields(self):
        await self.open_settings()
        await self.field("recall_top_k").fill("8")
        await self.field("local").check()
        self.running = False
        notice = self.page.locator(".cfg-conflicts")
        await notice.wait_for()
        self.assertTrue(await self.save.is_disabled())
        self.assertEqual(await self.field("recall_top_k").input_value(), "8")
        self.assertEqual(await self.field("remote").input_value(), "b\nc")
        self.assertEqual(self.requests, [])
        await notice.get_by_text("使用已保存值").click()
        self.assertEqual(await self.field("recall_top_k").input_value(), "9")
        await self.submit({"local": True})

    async def test_identical_edits_need_no_confirmation(self):
        await self.open_settings()
        await self.field("recall_top_k").fill("9")
        await self.field("local").check()
        self.running = False
        await self.submit({"local": True})
        self.assertTrue(await self.page.locator(".cfg-conflicts").is_hidden())

    async def test_switch_finished_before_first_poll(self):
        self.running = False
        await self.open_settings()
        await self.card.get_by_text("已切换并保存配置。", exact=True).wait_for()
        await self.page.wait_for_function(
            "!document.querySelector('.settings-actions button').disabled"
        )
        self.assertEqual(self.reads, 2)
        self.assertEqual(await self.field("storage_backend").input_value(), "postgres")
        await self.field("local").check()
        await self.submit({"local": True})

    async def test_already_synchronized_switch_skips_refresh(self):
        self.running = False
        self.initial_revision = "switched"
        self.values.update(
            storage_backend="postgres", recall_top_k=9, remote=["b", "c"]
        )
        await self.open_settings()
        await self.card.get_by_text("已切换并保存配置。", exact=True).wait_for()
        await self.field("local").check()
        await self.submit({"local": True})
        self.assertEqual(self.reads, 1)

    async def test_stale_save_response_keeps_synced_snapshot(self):
        self.transfer_gate.clear()
        await self.page.goto("http://localhost/index.html#settings")
        await self.field("local").check()
        self.put_gate.clear()
        await self.save.click()
        await asyncio.wait_for(self.put_started.wait(), 5)
        # The PUT committed, another tab then reset local, and the first status
        # poll syncs that snapshot before the delayed PUT response arrives.
        self.values["local"] = False
        self.running = False
        self.transfer_gate.set()
        await self.page.wait_for_function(
            """() => [...document.querySelectorAll(".cfg-field")].some(
              el => el.textContent.includes("storage_backend") &&
                    el.querySelector("input")?.value === "postgres")"""
        )
        self.put_gate.set()
        await self.page.wait_for_function(
            "!document.querySelector('.settings-actions button').disabled"
        )
        self.assertEqual(self.reads, 2)
        await self.field("recall_top_k").fill("7")
        async with self.page.expect_response(lambda r: r.request.method == "PUT"):
            await self.save.click()
        self.assertEqual(
            self.requests,
            [
                {"values": {"local": True}, "revision": "initial"},
                {"values": {"local": True, "recall_top_k": 7}, "revision": "switched"},
            ],
        )

    async def test_retry_then_explicitly_keep_edit(self):
        await self.open_settings()
        self.fail_refresh = True
        await self.field("recall_top_k").fill("8")
        self.running = False
        retry = self.card.get_by_text("刷新任务状态")
        await retry.wait_for()
        self.assertTrue(await self.save.is_disabled())
        self.assertEqual(self.reads, 2)
        await retry.click()
        await self.page.get_by_text("保留本页修改").click()
        self.assertEqual(self.reads, 3)
        self.assertEqual(await self.field("storage_backend").input_value(), "postgres")
        await self.submit({"recall_top_k": 8})


if __name__ == "__main__":
    unittest.main()
