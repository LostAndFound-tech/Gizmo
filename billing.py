"""Paid plans with Stripe: Checkout to subscribe, the customer portal to manage, and a webhook that keeps `users.plan` right.

The server never sees card details. Stripe hosts the payment page; Stripe tells us (webhook) what happened; we only flip
a user between the "free" and "pro" plans (the message limits live in auth.PLAN_LIMITS).

    POST /api/billing/checkout   -> {"url": ...}  Stripe's payment page for the signed-in user. Body: {"source": "android"|"web"}
    POST /api/billing/portal     -> {"url": ...}  Stripe's page to cancel, change card, see invoices
    GET  /api/billing            -> plan, limits, price label, subscription state
    POST /api/billing/webhook    <- Stripe (signature checked). Not for browsers.
    GET  /billing/done           the page Stripe sends people back to

Settings (.env):
    STRIPE_SECRET_KEY       sk_live_... (or sk_test_... while testing)
    STRIPE_WEBHOOK_SECRET   whsec_... from the webhook endpoint you create in the Stripe dashboard
    STRIPE_PRICE_PRO        price_... for the monthly subscription
    PRO_PRICE_LABEL         what to show, e.g. "$9 / month"
    APP_URL                 your public https address (Stripe sends people back here)
    STRIPE_API_BASE         only for tests; defaults to https://api.stripe.com

Billing is off (and the upgrade buttons hidden) until the first three are set.

How a subscription becomes a plan: whenever Stripe sends any subscription event, we fetch that subscription from Stripe
and use ITS current state (not the event's), so late or out-of-order events can't leave someone on the wrong plan.
active, trialing and past_due (Stripe is still retrying the card) mean "pro"; anything else means "free".
Pro given by hand (setplan.py) is never offered a purchase, and is only changed if that person later subscribes or cancels through Stripe.
Plans other than free/pro have no message limit of their own, so use only those two.
"""
from __future__ import annotations

import asyncio
import hashlib
import html as htmllib
import hmac
import json
import os
import sqlite3
import time
from typing import Optional

import aiohttp
from aiohttp import web

import auth
from core.log import log_error, log_event

SECRET = os.getenv("STRIPE_SECRET_KEY", "")
WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")
PRICE_PRO = os.getenv("STRIPE_PRICE_PRO", "")
PRICE_LABEL = os.getenv("PRO_PRICE_LABEL", "")
API_BASE = os.getenv("STRIPE_API_BASE", "https://api.stripe.com").rstrip("/")

PRO_STATUSES = {"active", "trialing", "past_due"}
LIVE_STATUSES = PRO_STATUSES | {"incomplete", "unpaid", "paused"}      # worth cancelling when an account is deleted
SIGNATURE_TOLERANCE = 300
SOURCES = {"web", "android", "ios"}


def configured() -> bool:
    return bool(SECRET and PRICE_PRO and WEBHOOK_SECRET)


def init_db() -> None:
    with auth.db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS subscriptions (
            owner_id            TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            customer_id         TEXT,
            subscription_id     TEXT,
            status              TEXT,
            price_id            TEXT,
            current_period_end  REAL,
            cancel_at_period_end INTEGER NOT NULL DEFAULT 0,
            source              TEXT,           -- where they started checkout: web | android | ios
            started_at          REAL,           -- when this subscription was first seen as paid
            updated_at          REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sub_customer ON subscriptions(customer_id);
        CREATE INDEX IF NOT EXISTS idx_sub_id ON subscriptions(subscription_id);
        CREATE TABLE IF NOT EXISTS stripe_events (
            id          TEXT PRIMARY KEY,
            type        TEXT,
            received_at REAL NOT NULL
        );
        """)


# ── talking to Stripe ─────────────────────────────────────────────────────────

class StripeError(Exception):
    pass


async def _stripe(method: str, path: str, form: Optional[list[tuple[str, str]]] = None, idem: Optional[str] = None) -> dict:
    headers = {"Authorization": f"Bearer {SECRET}"}
    if idem:
        headers["Idempotency-Key"] = idem
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as s:
            async with s.request(method, API_BASE + path, data=form, headers=headers) as r:
                text = await r.text()
                try:
                    data = json.loads(text)
                except ValueError:
                    data = {}
                if r.status >= 300:
                    msg = (data.get("error") or {}).get("message") or f"Stripe answered {r.status}"
                    raise StripeError(msg)
                return data
    except aiohttp.ClientError as e:
        raise StripeError(f"could not reach Stripe: {e}") from e
    except asyncio.TimeoutError as e:
        raise StripeError("Stripe took too long to answer") from e


# ── webhook signatures ────────────────────────────────────────────────────────

def verify_signature(payload: bytes, header: str, secret: str, now: Optional[float] = None,
                     tolerance: int = SIGNATURE_TOLERANCE) -> bool:
    """Stripe-Signature: t=1700000000,v1=<hex>[,v1=<hex>]. v1 = HMAC-SHA256(secret, f"{t}.{payload}")."""
    if not header or not secret:
        return False
    parts = [p.split("=", 1) for p in header.split(",") if "=" in p]
    try:
        t = int(next(v for k, v in parts if k.strip() == "t"))
    except (StopIteration, ValueError):
        return False
    sigs = [v.strip() for k, v in parts if k.strip() == "v1"]
    if not sigs or abs((now or time.time()) - t) > tolerance:
        return False
    expected = hmac.new(secret.encode(), f"{t}.".encode() + payload, hashlib.sha256).hexdigest()
    return any(hmac.compare_digest(expected, s) for s in sigs)


# ── who is subscribed ─────────────────────────────────────────────────────────

def _row(owner_id: str) -> Optional[dict]:
    with auth.db() as db:
        db.row_factory = sqlite3.Row
        r = db.execute("SELECT * FROM subscriptions WHERE owner_id=?", (owner_id,)).fetchone()
    return dict(r) if r else None


def _owner_for(customer_id: Optional[str] = None, subscription_id: Optional[str] = None) -> Optional[str]:
    with auth.db() as db:
        for col, val in (("subscription_id", subscription_id), ("customer_id", customer_id)):
            if val:
                r = db.execute(f"SELECT owner_id FROM subscriptions WHERE {col}=?", (val,)).fetchone()
                if r:
                    return r[0]
    return None


def _user_exists(uid: str) -> bool:
    try:
        with auth.db() as db:
            return bool(uid) and db.execute("SELECT 1 FROM users WHERE id=?", (uid,)).fetchone() is not None
    except Exception:
        return False


def _period_end(sub: dict) -> Optional[float]:
    """Newer Stripe API versions keep the period on each subscription item, older ones on the subscription."""
    if sub.get("current_period_end"):
        return float(sub["current_period_end"])
    ends = [i.get("current_period_end") for i in (sub.get("items") or {}).get("data", []) if i.get("current_period_end")]
    return float(max(ends)) if ends else None


def record_subscription(owner_id: str, sub: dict, customer_id: Optional[str] = None, source: Optional[str] = None,
                        now: Optional[float] = None) -> str:
    """Store what Stripe says about this subscription and set the user's plan to match. Returns the plan."""
    now = now or time.time()
    status = str(sub.get("status") or "")
    price = ""
    items = (sub.get("items") or {}).get("data", [])
    if items:
        price = ((items[0].get("price") or {}).get("id")) or ""
    prev = _row(owner_id)
    src = (sub.get("metadata") or {}).get("source") or source or (prev or {}).get("source")
    started = (prev or {}).get("started_at")
    if status in PRO_STATUSES and not started:
        started = now
    with auth.db() as db:
        db.execute(
            "INSERT INTO subscriptions(owner_id, customer_id, subscription_id, status, price_id, current_period_end, "
            "cancel_at_period_end, source, started_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(owner_id) DO UPDATE SET customer_id=COALESCE(excluded.customer_id, customer_id), "
            "subscription_id=excluded.subscription_id, status=excluded.status, price_id=excluded.price_id, "
            "current_period_end=excluded.current_period_end, cancel_at_period_end=excluded.cancel_at_period_end, "
            "source=COALESCE(excluded.source, source), started_at=COALESCE(started_at, excluded.started_at), "
            "updated_at=excluded.updated_at",
            (owner_id, customer_id or sub.get("customer"), sub.get("id"), status, price, _period_end(sub),
             1 if (sub.get("cancel_at_period_end") or sub.get("cancel_at")) else 0, src, started, now))
        cur = db.execute("SELECT plan FROM users WHERE id=?", (owner_id,)).fetchone()
        plan = "pro" if status in PRO_STATUSES else "free"
        if cur and cur[0] in ("free", "pro") and cur[0] != plan:
            db.execute("UPDATE users SET plan=? WHERE id=?", (plan, owner_id))
            log_event("Billing", "PLAN_CHANGED", user=owner_id, plan=plan, status=status, source=src or "")
    return plan


async def handle_event(evt: dict) -> str:
    """Act on one verified Stripe event. Returns a short word for the log. Raises StripeError to make Stripe retry."""
    kind = str(evt.get("type") or "")
    obj = (evt.get("data") or {}).get("object") or {}

    if kind == "checkout.session.completed":
        if obj.get("mode") not in (None, "subscription"):
            return "ignored"
        uid = obj.get("client_reference_id") or (obj.get("metadata") or {}).get("user_id") or ""
        sub_id, customer = obj.get("subscription"), obj.get("customer")
        if not (uid and sub_id) or not _user_exists(uid):
            return "no-user"
        sub = await _stripe("GET", f"/v1/subscriptions/{sub_id}")
        record_subscription(uid, sub, customer, (obj.get("metadata") or {}).get("source"))
        return "subscribed"

    if kind in ("customer.subscription.created", "customer.subscription.updated", "customer.subscription.deleted"):
        sub_id, customer = obj.get("id"), obj.get("customer")
        uid = (obj.get("metadata") or {}).get("user_id") or _owner_for(customer, sub_id) or ""
        if not uid or not _user_exists(uid):
            return "no-user"
        sub = await _stripe("GET", f"/v1/subscriptions/{sub_id}")           # the source of truth, whatever order events arrive in
        record_subscription(uid, sub, customer)
        return "updated"

    return "ignored"


async def cancel_for_user(owner_id: str) -> None:
    """Called before an account is deleted, so nobody keeps being charged. Raises StripeError if it can't be done."""
    if not SECRET:
        return
    row = _row(owner_id)
    if not row or not row.get("subscription_id") or row.get("status") not in LIVE_STATUSES:
        return
    try:
        await _stripe("DELETE", f"/v1/subscriptions/{row['subscription_id']}")
    except StripeError as e:
        if "No such subscription" in str(e):                                # already gone on Stripe's side
            return
        raise


# ── routes ────────────────────────────────────────────────────────────────────

DONE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gizmo</title><style>body{font-family:system-ui,sans-serif;background:#0f1b24;color:#e6eef2;display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}
main{max-width:26rem;padding:2rem;text-align:center}a{color:#5eead4}h1{font-size:1.4rem}</style></head><body><main>
<h1>__TITLE__</h1><p>__BODY__</p><p><a href="__HOME__">Back to Gizmo</a></p>
<p style="font-size:.85rem;opacity:.7">On Android? <a href="gizmo://billing">Open the Gizmo app</a>.</p></main></body></html>"""


def register_routes(app: web.Application) -> None:
    init_db()

    def need_user(request, write=False):
        if write and not auth.origin_ok(request):
            return None, web.json_response({"error": "bad origin"}, status=403)
        user = auth.get_user(request)
        if not user:
            return None, web.json_response({"error": "not signed in"}, status=401)
        return user, None

    def home(request) -> str:
        return auth.APP_URL or auth._base_url(request)

    async def view(request):
        user, err = need_user(request)
        if err:
            return err
        row = _row(user["id"]) or {}
        usage = auth.get_usage(user["id"])
        return web.json_response({
            "plan": user["plan"],
            "available": configured() and user["plan"] in ("free", "pro"),
            "price_label": PRICE_LABEL,
            "free_limit": auth.PLAN_LIMITS["free"], "pro_limit": auth.PLAN_LIMITS["pro"], "limit": usage["limit"],
            "window_hours": auth.QUOTA_WINDOW_HOURS,
            "subscription": ({"status": row.get("status"), "renews_at": row.get("current_period_end"),
                              "cancels": bool(row.get("cancel_at_period_end"))} if row.get("subscription_id") else None),
        })

    async def checkout(request):
        user, err = need_user(request, write=True)
        if err:
            return err
        if not configured():
            return web.json_response({"error": "Payments aren't set up on this server."}, status=503)
        if not auth._rate_ok(f"checkout:{user['id']}", 10, 3600):
            return web.json_response({"error": "Too many tries. Wait a bit."}, status=429)
        body = await auth._json(request)
        source = body.get("source") if body.get("source") in SOURCES else "web"
        row = _row(user["id"]) or {}
        if user["plan"] == "pro" and row.get("status") in PRO_STATUSES:
            return web.json_response({"error": "You're already on Pro."}, status=409)
        if user["plan"] != "free":                # Pro given by hand (setplan.py) or any other plan: nothing to buy, and paying
            return web.json_response({"error": "Your plan is managed by hand, so there's nothing to buy."}, status=409)   # would only be undone when they cancel
        base = home(request)
        form = [
            ("mode", "subscription"),
            ("line_items[0][price]", PRICE_PRO), ("line_items[0][quantity]", "1"),
            ("success_url", f"{base}/billing/done?status=success"), ("cancel_url", f"{base}/billing/done?status=cancel"),
            ("client_reference_id", user["id"]),
            ("metadata[user_id]", user["id"]), ("metadata[source]", source),
            ("subscription_data[metadata][user_id]", user["id"]), ("subscription_data[metadata][source]", source),
            ("allow_promotion_codes", "true"),
        ]
        if row.get("customer_id"):
            form.append(("customer", row["customer_id"]))
        else:
            form.append(("customer_email", user["email"]))
        try:
            s = await _stripe("POST", "/v1/checkout/sessions", form)
        except StripeError as e:
            log_error("Billing", "checkout failed", exc=e)
            return web.json_response({"error": "Couldn't start checkout. Try again in a moment."}, status=502)
        if not s.get("url"):
            return web.json_response({"error": "Couldn't start checkout."}, status=502)
        log_event("Billing", "CHECKOUT_STARTED", user=user["id"], source=source)
        return web.json_response({"url": s["url"]})

    async def portal(request):
        user, err = need_user(request, write=True)
        if err:
            return err
        row = _row(user["id"]) or {}
        if not configured() or not row.get("customer_id"):
            return web.json_response({"error": "There's no subscription to manage."}, status=404)
        if not auth._rate_ok(f"portal:{user['id']}", 10, 3600):
            return web.json_response({"error": "Too many tries. Wait a bit."}, status=429)
        try:
            s = await _stripe("POST", "/v1/billing_portal/sessions",
                              [("customer", row["customer_id"]), ("return_url", f"{home(request)}/billing/done?status=portal")])
        except StripeError as e:
            log_error("Billing", "portal failed", exc=e)
            return web.json_response({"error": "Couldn't open the billing page. Try again in a moment."}, status=502)
        return web.json_response({"url": s.get("url")})

    async def webhook(request):
        payload = await request.read()
        if not WEBHOOK_SECRET or not verify_signature(payload, request.headers.get("Stripe-Signature", ""), WEBHOOK_SECRET):
            return web.Response(status=400, text="bad signature")
        try:
            evt = json.loads(payload)
        except ValueError:
            return web.Response(status=400, text="bad body")
        eid = str(evt.get("id") or "")
        if eid:
            with auth.db() as db:
                if db.execute("SELECT 1 FROM stripe_events WHERE id=?", (eid,)).fetchone():
                    return web.Response(text="duplicate")
        try:
            outcome = await handle_event(evt)
        except StripeError as e:                                   # 5xx makes Stripe retry for a few days
            log_error("Billing", f"webhook {evt.get('type')} failed", exc=e)
            return web.Response(status=500, text="try again")
        except Exception as e:
            log_error("Billing", f"webhook {evt.get('type')} crashed", exc=e)
            return web.Response(status=500, text="try again")
        if eid:
            with auth.db() as db:
                db.execute("INSERT OR IGNORE INTO stripe_events(id, type, received_at) VALUES(?,?,?)", (eid, evt.get("type"), time.time()))
                db.execute("DELETE FROM stripe_events WHERE received_at < ?", (time.time() - 30 * 86400,))
        log_event("Billing", "WEBHOOK", type=evt.get("type"), outcome=outcome)
        return web.Response(text="ok")

    async def done(request):
        status = request.query.get("status", "")
        title, text = {
            "success": ("You're all set", "Thank you. Your plan updates within a few seconds of the payment going through."),
            "cancel": ("No problem", "Nothing was charged."),
            "portal": ("All done", "Your billing changes are saved."),
        }.get(status, ("Gizmo", ""))
        page = DONE_PAGE.replace("__TITLE__", title).replace("__BODY__", text).replace("__HOME__", htmllib.escape(home(request), quote=True))
        return web.Response(text=page, content_type="text/html")

    app.router.add_get ("/api/billing",          view)
    app.router.add_post("/api/billing/checkout", checkout)
    app.router.add_post("/api/billing/portal",   portal)
    app.router.add_post("/api/billing/webhook",  webhook)
    app.router.add_get ("/billing/done",         done)
