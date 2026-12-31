"""Zero-dependency MediaWiki Action API write client locked exclusively to the Persian wiki."""

from __future__ import annotations

import http.client
import http.cookiejar
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .config import DEFAULT_TARGET_API, USER_AGENT, assert_safe_target_api


class MediaWikiError(RuntimeError):
    """Structured error returned by MediaWiki API."""

    def __init__(self, code: str, info: str) -> None:
        self.code = code
        self.info = info
        super().__init__(f"{code}: {info}")


class MediaWikiClient:
    """MediaWiki write client strictly restricted to https://dev.fandom.com/fa/api.php."""

    def __init__(
        self,
        api_url: str = DEFAULT_TARGET_API,
        timeout: int = 45,
        retries: int = 6,
        user_agent: str = USER_AGENT,
    ) -> None:
        # Hard guard checked at construction AND again before every login/write action
        self.api_url = assert_safe_target_api(api_url)
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent
        self.cookie_jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookie_jar))
        self._logged_in = False

    def request(self, params: dict[str, Any], method: str = "POST") -> dict[str, Any]:
        """Send an Action API request after re-verifying target endpoint safety."""
        assert_safe_target_api(self.api_url)
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                encoded = urllib.parse.urlencode(params)
                if method.upper() == "GET":
                    req = urllib.request.Request(
                        f"{self.api_url}?{encoded}",
                        headers={"User-Agent": self.user_agent},
                    )
                else:
                    req = urllib.request.Request(
                        self.api_url,
                        data=encoded.encode("utf-8"),
                        headers={
                            "User-Agent": self.user_agent,
                            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
                        },
                    )
                with self._opener.open(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if "error" in payload:
                    err = payload["error"]
                    code = str(err.get("code", "unknown"))
                    info = str(err.get("info", "Unknown API error"))
                    if code in {"ratelimited", "maxlag", "readonly"} and attempt + 1 < self.retries:
                        time.sleep(min(40.0, 4.0 * (attempt + 1)))
                        continue
                    raise MediaWikiError(code, info)
                return payload
            except MediaWikiError:
                raise
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
                json.JSONDecodeError,
            ) as exc:
                last_exc = exc
                if attempt + 1 >= self.retries:
                    raise
                wait = min(30.0, 2.0 * (2**attempt))
                print(
                    f"  [MediaWiki retry {attempt + 1}/{self.retries}] {type(exc).__name__} -> sleeping {wait:.1f}s",
                    flush=True,
                )
                time.sleep(wait)

        raise RuntimeError(f"MediaWiki request failed after retries: {type(last_exc).__name__}")

    def login(self, username: str, password: str) -> None:
        """Authenticate via POST form body (strictly blocked unless target is Persian wiki)."""
        assert_safe_target_api(self.api_url)
        tok_resp = self.request(
            {
                "action": "query",
                "meta": "tokens",
                "type": "login",
                "format": "json",
                "formatversion": "2",
            },
            method="GET",
        )
        login_token = tok_resp["query"]["tokens"]["logintoken"]
        resp = self.request(
            {
                "action": "login",
                "lgname": username,
                "lgpassword": password,
                "lgtoken": login_token,
                "format": "json",
            },
            method="POST",
        )
        login_res = resp.get("login", {})
        if login_res.get("result") != "Success":
            reason = str(login_res.get("reason", login_res.get("result", "Unknown failure")))
            raise RuntimeError(f"MediaWiki login failed: {reason}")
        self._logged_in = True

    def refresh_csrf_token(self) -> str:
        """Fetch a fresh CSRF edit token strictly from the verified Persian wiki."""
        assert_safe_target_api(self.api_url)
        resp = self.request(
            {
                "action": "query",
                "meta": "tokens",
                "type": "csrf",
                "format": "json",
                "formatversion": "2",
            },
            method="GET",
        )
        return str(resp["query"]["tokens"]["csrftoken"])

    def edit_page(
        self,
        title: str,
        text: str,
        summary: str,
        token: str,
        bot: bool = True,
    ) -> dict[str, Any]:
        """Publish or update a wiki page strictly on the verified Persian wiki."""
        assert_safe_target_api(self.api_url)
        params: dict[str, Any] = {
            "action": "edit",
            "title": title,
            "text": text,
            "summary": summary,
            "token": token,
            "format": "json",
        }
        if bot:
            params["bot"] = "1"
        return self.request(params, method="POST")

    def protect_page(
        self,
        title: str,
        token: str,
        protections: str = "edit=sysop|move=sysop",
        expiry: str = "infinite",
        reason: str = "قفل تغییرمسیر انگلیسی برای جلوگیری از ویرایش یا خرابکاری",
    ) -> dict[str, Any]:
        """Protect a page (e.g., an English redirect) strictly on the verified Persian wiki."""
        assert_safe_target_api(self.api_url)
        return self.request(
            {
                "action": "protect",
                "title": title,
                "protections": protections,
                "expiry": expiry,
                "reason": reason,
                "token": token,
                "format": "json",
            },
            method="POST",
        )
