"""Set an account to Pro or Free by hand.

    python setplan.py                       list accounts and their plans
    python setplan.py someone@x.com pro     give them Pro (the larger message limit, no payment needed)
    python setplan.py someone@x.com free    put them back on Free

Run it from the project folder (it reads DATA_DIR from .env or the environment, like the server does). It changes the
database directly, so it works whether or not the server is running, and takes effect on their next message.
On Render, run it in the service's Shell tab (the data lives on the disk, DATA_DIR=/var/data).

Only "pro" and "free" are accepted: they are the only plans that have a message limit (anything else would get the free one).
A plan you set by hand is never changed by Stripe unless that same person later subscribes or cancels through Stripe.
"""
import os
import sqlite3
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

path = os.path.join(os.getenv("DATA_DIR", "./data"), "gizmo.db")
if not os.path.exists(path):
    sys.exit(f"No database at {path}. Run this from the project folder, or set DATA_DIR.")

db = sqlite3.connect(path)
args = sys.argv[1:]

if not args:
    for email, plan in db.execute("SELECT email, plan FROM users ORDER BY created_at"):
        print(f"{plan:6} {email}")
    sys.exit(0)

if len(args) != 2 or args[1].lower() not in ("pro", "free"):
    sys.exit("Usage: python setplan.py [email pro|free]")
email, plan = args[0].strip(), args[1].lower()

row = db.execute("SELECT id, plan FROM users WHERE email=? COLLATE NOCASE", (email,)).fetchone()
if not row:
    sys.exit(f"No account with the email {email}. Run it with no arguments to see the accounts.")
uid, old = row

try:
    sub = db.execute("SELECT status FROM subscriptions WHERE owner_id=?", (uid,)).fetchone()
except sqlite3.OperationalError:
    sub = None                                            # billing has never run on this database
if plan == "free" and sub and sub[0] in ("active", "trialing", "past_due"):
    print(f"Note: {email} has a live Stripe subscription ({sub[0]}). They are paying, so Stripe will put them back on Pro "
          "at its next update. Cancel it in the Stripe dashboard first if you mean to end it.")

with db:
    db.execute("UPDATE users SET plan=? WHERE id=?", (plan, uid))
print(f"{email}: {old} -> {plan}")
