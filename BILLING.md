# Taking payments (Stripe)

Free users get `FREE_WINDOW_MESSAGES` (30) messages per window; **Pro** gets `PRO_WINDOW_MESSAGES` (1000). Stripe hosts the
payment page. Your server only starts it, listens for Stripe's webhook, and flips the user between `free` and `pro`.
Billing stays off, and the upgrade buttons stay hidden, until the three Stripe settings below are filled in.

## Set it up (about 20 minutes)

1. **Stripe account.** Work in *test mode* first (the toggle in the dashboard).
2. **Product.** Product catalogue > Add product > "Gizmo Pro" > recurring, monthly, your price. Copy the **price id** (`price_...`).
3. **Customer portal.** Settings > Billing > Customer portal: turn on *cancel subscriptions* and *update payment methods*, save.
   (The "Manage subscription" button won't work until this is saved once.)
4. **Webhook.** Developers > Webhooks > Add endpoint:
   - URL: `https://YOUR-DOMAIN/api/billing/webhook`
   - Events: `checkout.session.completed`, `customer.subscription.created`, `customer.subscription.updated`, `customer.subscription.deleted`
   - Copy the **signing secret** (`whsec_...`).
5. **`.env`:**
   ```
   STRIPE_SECRET_KEY=sk_test_...
   STRIPE_WEBHOOK_SECRET=whsec_...
   STRIPE_PRICE_PRO=price_...
   PRO_PRICE_LABEL=$9 / month
   APP_URL=https://YOUR-DOMAIN
   ```
6. **Try it on your PC before the live server exists.** Install the Stripe CLI and run
   `stripe listen --forward-to localhost:10000/api/billing/webhook`; it prints a temporary `whsec_...` to use in step 5.
   Pay with test card `4242 4242 4242 4242`, any future date, any CVC. Your plan should flip to Pro within a few seconds;
   cancel from "Manage subscription" and it flips back.
7. **Go live:** swap in the live-mode key, a live webhook endpoint and secret, and the live price id.

## What happens when

| Event | Result |
|---|---|
| Someone pays | plan becomes `pro`, limit 1000 |
| Card fails, Stripe is retrying (`past_due`) | stays `pro`, shows "update your card" |
| They cancel | stays `pro` until the paid period ends, then `free` |
| Refund / dispute / deleted in Stripe | `free` as soon as Stripe says the subscription ended |
| They delete their Gizmo account | the Stripe subscription is cancelled first; if that fails the account is **not** deleted |
| Pro you gave by hand (`python setplan.py their@email pro`) | stays Pro with no payment, is never offered a purchase, and only changes if that person later subscribes and cancels through Stripe |

Whenever Stripe sends a subscription event, the server asks Stripe for that subscription's *current* state, so a delayed or
out-of-order event can't put someone on the wrong plan. Replays of old webhooks are rejected (signature + 5-minute window).

## Giving someone Pro (or taking it away) by hand

`python setplan.py` lists accounts and their plans. `python setplan.py friend@x.com pro` gives them the Pro limit with no
payment; `... free` puts them back. Run it in the project folder (on Render, in the service's Shell tab). It works
whether or not the server is running. Only `pro` and `free` are accepted: they're the only plans with a message limit.

## The Android app and Google Play

- The app opens the Stripe page in the browser; it never handles card details.
- Google lets apps sell with their own payment processor only in some countries and **only if you enrol in the matching
  programme**. The app therefore shows the upgrade button only where `UPGRADE_COUNTRIES` allows (default `US`, in
  `android/app/build.gradle.kts`). Elsewhere it shows the plan but no way to buy.
- As of Google's June 2026 changes, sales made this way carry a **service fee (10% for subscriptions)** and have to be
  **reported to Google**. The server records, for every subscription, where checkout started (`web` or `android`) and when
  it first became paid (`subscriptions.source`, `started_at`), so the reporting can be done from your own database. Sending
  the reports to Google is not built, and the exact rules and dates are worth re-reading on Google's page when you enrol.

## Before real people pay

Stripe will ask for your business details. You'll also want terms, a privacy policy that covers what Gizmo stores, and a
refund policy; the web page already links `/terms` and `/privacy`. Sales tax or VAT depends on where you and your customers
are (Stripe Tax can calculate it). I'm not a lawyer or accountant, so check those with one.
