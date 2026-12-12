"""
Grocery Store Invoice Agent - tools + memory + human approval
=============================================================

Story: "FreshMart Grocery" buys from 5 suppliers (vegetables, milk, rice,
spices, snacks) and receives many invoices every month. The owner asks:

    "Check all unpaid supplier invoices and pay the ones that are correct."

The agent must be careful, because paying money is risky:
  * some invoices are DUPLICATES (supplier sent the same bill twice)
  * some goods were never delivered (no delivery receipt)
  * some suppliers give a discount for paying early

What this file shows
--------------------
  1. TOOLS              - Python functions the agent can use
  2. SHORT-TERM MEMORY  - the `messages` list for the current task
  3. LONG-TERM MEMORY   - rules saved in memory.db that survive between runs
  4. HUMAN-IN-THE-LOOP  - the agent must ask you before paying anything
  5. THE AGENT LOOP     - think -> tool -> result -> think ... -> answer

How to run
----------
  python grocery_agent.py                 # offline demo (FakeBrain, no API key)
  python grocery_agent.py --yes           # offline, auto-approve all payments
  python grocery_agent.py --real          # use Claude (needs ANTHROPIC_API_KEY)
  python grocery_agent.py --real "Which supplier do we owe the most?"
  python grocery_agent.py --reset-memory  # forget everything learned

Run it twice: on the 2nd run the agent recalls what it learned on the 1st.
"""

import json
import os
import random
import sqlite3
import sys
from datetime import date, timedelta

STORE_DB = "grocery.db"    # invoices - rebuilt fresh on every run
MEMORY_DB = "memory.db"    # long-term memory - KEPT between runs
TODAY = date(2026, 12, 12)

RISKY_TOOLS = {"pay_invoice"}   # these need a human "yes" first


# ===========================================================================
# PART 1: Build the grocery store's database
# ===========================================================================
SUPPLIERS = [
    (1, "Fresh Farms",    "Vegetables & fruits", "accounts@freshfarms.in"),
    (2, "Dairy King",     "Milk, curd, paneer",  "billing@dairyking.in"),
    (3, "Golden Grain",   "Rice, atta, dal",     "finance@goldengrain.in"),
    (4, "Spice Route",    "Masala & spices",     "pay@spiceroute.in"),
    (5, "Crunchy Snacks", "Chips & biscuits",    "ar@crunchysnacks.in"),
]


def create_store_database():
    if os.path.exists(STORE_DB):
        os.remove(STORE_DB)
    db = sqlite3.connect(STORE_DB)
    db.executescript("""
        CREATE TABLE suppliers (id INTEGER PRIMARY KEY, name TEXT,
                                supplies TEXT, email TEXT);
        CREATE TABLE invoices (
            id TEXT PRIMARY KEY,          -- our internal id
            supplier_id INTEGER,
            supplier_invoice_no TEXT,     -- the number printed on their bill
            amount REAL, invoice_date TEXT, due_date TEXT,
            delivery_received INTEGER,    -- 1 = goods arrived, 0 = not yet
            status TEXT,                  -- UNPAID / PAID / ON_HOLD
            note TEXT);
        CREATE TABLE payments (invoice_id TEXT, amount REAL, paid_on TEXT, note TEXT);
    """)
    db.executemany("INSERT INTO suppliers VALUES (?,?,?,?)", SUPPLIERS)

    random.seed(7)
    prefix = {1: "FF", 2: "DK", 3: "GG", 4: "SR", 5: "CS"}
    rows = []
    for n in range(1, 13):
        sup = (n - 1) % 5 + 1
        inv_date = TODAY - timedelta(days=random.randint(2, 25))
        rows.append([f"INV-{2000 + n}", sup, f"{prefix[sup]}-{500 + n}",
                     random.choice([8400, 12500, 18750, 24000, 31200, 46800]),
                     inv_date.isoformat(), (inv_date + timedelta(days=30)).isoformat(),
                     1, "UNPAID", ""])
    rows[0][4] = (TODAY - timedelta(days=4)).isoformat()   # Fresh Farms: recent -> discount
    rows[1][6] = 0                                          # Dairy King: milk not delivered
    rows[4][4] = (TODAY - timedelta(days=40)).isoformat()   # Crunchy Snacks: already overdue
    rows[4][5] = (TODAY - timedelta(days=10)).isoformat()
    for i in (5, 11):                                       # two invoices already paid
        rows[i][7] = "PAID"
    dup = list(rows[2])                                     # Golden Grain sends a bill twice
    dup[0] = "INV-2013"
    rows.append(dup)

    db.executemany("INSERT INTO invoices VALUES (?,?,?,?,?,?,?,?,?)", rows)
    db.commit()
    db.close()


def create_memory_database():
    """Long-term memory. Only seeded the very first time - then it grows."""
    first_time = not os.path.exists(MEMORY_DB)
    db = sqlite3.connect(MEMORY_DB)
    db.execute("CREATE TABLE IF NOT EXISTS memory (id INTEGER PRIMARY KEY, "
               "fact TEXT, saved_on TEXT)")
    if first_time:  # rules the owner told the agent "last week"
        db.executemany("INSERT INTO memory (fact, saved_on) VALUES (?, ?)", [
            ("Fresh Farms gives a 2% discount if paid within 10 days of the invoice date.",
             "2026-12-05"),
            ("Never pay Dairy King unless the delivery receipt is confirmed - "
             "they have billed for undelivered milk before.", "2026-12-05"),
        ])
    db.commit()
    db.close()


def run_sql(path, sql, params=()):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    rows = [dict(r) for r in db.execute(sql, params).fetchall()]
    db.commit()
    db.close()
    return rows


# ===========================================================================
# PART 2: TOOLS
# ===========================================================================
def list_unpaid_invoices(supplier=None):
    sql = """SELECT i.id, s.name AS supplier, i.supplier_invoice_no, i.amount,
                    i.invoice_date, i.due_date
             FROM invoices i JOIN suppliers s ON s.id = i.supplier_id
             WHERE i.status = 'UNPAID'"""
    params = ()
    if supplier:
        sql += " AND s.name = ?"
        params = (supplier,)
    rows = run_sql(STORE_DB, sql + " ORDER BY i.due_date", params)
    for r in rows:
        r["days_since_invoice"] = (TODAY - date.fromisoformat(r["invoice_date"])).days
        r["overdue"] = r["due_date"] < TODAY.isoformat()
    return rows


def find_duplicate_invoices():
    """Same supplier + same bill number + same amount = probably sent twice."""
    return run_sql(STORE_DB, """
        SELECT s.name AS supplier, i.supplier_invoice_no, i.amount,
               GROUP_CONCAT(i.id) AS our_ids
        FROM invoices i JOIN suppliers s ON s.id = i.supplier_id
        GROUP BY i.supplier_id, i.supplier_invoice_no, i.amount
        HAVING COUNT(*) > 1""")


def check_delivery_receipt(invoice_id):
    rows = run_sql(STORE_DB, "SELECT id, delivery_received FROM invoices WHERE id = ?",
                   (invoice_id,))
    if not rows:
        return {"error": "invoice not found"}
    return {"invoice_id": invoice_id, "delivered": bool(rows[0]["delivery_received"])}


def pay_invoice(invoice_id, amount, note=""):
    """RISKY: moves money. The agent loop asks a human before this runs."""
    rows = run_sql(STORE_DB, "SELECT * FROM invoices WHERE id = ?", (invoice_id,))
    if not rows:
        return {"error": "invoice not found"}
    inv = rows[0]
    if inv["status"] != "UNPAID":
        return {"error": f"{invoice_id} is {inv['status']} - not paid again"}
    if amount > inv["amount"]:
        return {"error": f"amount {amount} is more than the bill ({inv['amount']})"}
    run_sql(STORE_DB, "UPDATE invoices SET status='PAID', note=? WHERE id=?", (note, invoice_id))
    run_sql(STORE_DB, "INSERT INTO payments VALUES (?,?,?,?)",
            (invoice_id, amount, TODAY.isoformat(), note))
    return {"status": "paid", "invoice_id": invoice_id, "amount": amount, "note": note}


def hold_invoice(invoice_id, reason):
    run_sql(STORE_DB, "UPDATE invoices SET status='ON_HOLD', note=? WHERE id=?",
            (reason, invoice_id))
    return {"status": "on_hold", "invoice_id": invoice_id, "reason": reason}


def recall_memory(keyword=""):
    """Search long-term memory. Empty keyword = return everything."""
    return run_sql(MEMORY_DB, "SELECT fact, saved_on FROM memory WHERE fact LIKE ?",
                   (f"%{keyword}%",))


def save_memory(fact):
    """Remember something useful for next time."""
    if run_sql(MEMORY_DB, "SELECT 1 FROM memory WHERE fact = ?", (fact,)):
        return {"status": "already remembered"}
    run_sql(MEMORY_DB, "INSERT INTO memory (fact, saved_on) VALUES (?, ?)",
            (fact, TODAY.isoformat()))
    return {"status": "saved", "fact": fact}


def get_payment_summary():
    return run_sql(STORE_DB, """
        SELECT status, COUNT(*) AS invoices, SUM(amount) AS bill_total
        FROM invoices GROUP BY status""")


TOOLS = {f.__name__: f for f in [
    list_unpaid_invoices, find_duplicate_invoices, check_delivery_receipt,
    pay_invoice, hold_invoice, recall_memory, save_memory, get_payment_summary]}

TOOL_SCHEMAS = [
    {"name": "list_unpaid_invoices",
     "description": "List UNPAID supplier invoices. Optionally filter by supplier name.",
     "input_schema": {"type": "object", "properties": {"supplier": {"type": "string"}}}},
    {"name": "find_duplicate_invoices",
     "description": "Find invoices billed twice (same supplier, bill number and amount).",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "check_delivery_receipt",
     "description": "Check whether the goods for an invoice were actually delivered.",
     "input_schema": {"type": "object", "properties": {"invoice_id": {"type": "string"}},
                      "required": ["invoice_id"]}},
    {"name": "pay_invoice",
     "description": "Pay a supplier invoice. A human must approve. Amount may be lower "
                    "than the bill if a discount applies; explain it in note.",
     "input_schema": {"type": "object",
                      "properties": {"invoice_id": {"type": "string"},
                                     "amount": {"type": "number"},
                                     "note": {"type": "string"}},
                      "required": ["invoice_id", "amount"]}},
    {"name": "hold_invoice",
     "description": "Put an invoice ON HOLD (do not pay) with a reason.",
     "input_schema": {"type": "object",
                      "properties": {"invoice_id": {"type": "string"},
                                     "reason": {"type": "string"}},
                      "required": ["invoice_id", "reason"]}},
    {"name": "recall_memory",
     "description": "Search long-term memory for rules and past lessons. "
                    "Empty keyword returns all. ALWAYS check memory before paying.",
     "input_schema": {"type": "object", "properties": {"keyword": {"type": "string"}}}},
    {"name": "save_memory",
     "description": "Save a lesson or rule to long-term memory for future runs.",
     "input_schema": {"type": "object", "properties": {"fact": {"type": "string"}},
                      "required": ["fact"]}},
    {"name": "get_payment_summary",
     "description": "Count and total of invoices by status (PAID / UNPAID / ON_HOLD).",
     "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM_PROMPT = (
    "You are the accounts-payable agent for FreshMart Grocery. "
    f"Today is {TODAY.isoformat()}. Amounts are in Indian rupees. "
    "Before paying anything: recall memory, check for duplicate invoices, and follow "
    "every rule in memory. Put suspicious invoices on hold instead of paying them. "
    "When you learn something new about a supplier, save it to memory. "
    "Finish with a short report: what was paid, what is on hold and why."
)


# ===========================================================================
# PART 3: HUMAN-IN-THE-LOOP - the approval gate
# ===========================================================================
def ask_human_approval(tool_name, args, auto_approve=False):
    """Returns (approved: bool, args: dict, reason: str)."""
    print("\n  " + "-" * 60)
    print(f"  ⏸  APPROVAL NEEDED: {tool_name}")
    for k, v in args.items():
        print(f"       {k}: {v}")
    if auto_approve:
        print("     → auto-approved (--yes)")
        return True, args, ""
    while True:
        try:
            ans = input("     Approve? [y]es / [n]o / [e]dit amount: ").strip().lower()
        except EOFError:                       # no keyboard (e.g. scheduled job)
            print("     → no human available, REJECTED for safety")
            return False, args, "no human available to approve"
        if ans in ("y", "yes"):
            return True, args, ""
        if ans in ("n", "no"):
            reason = input("     Reason (optional): ").strip() if sys.stdin.isatty() else ""
            return False, args, reason or "rejected by human"
        if ans in ("e", "edit"):
            try:
                new = float(input("     New amount: "))
                args = {**args, "amount": new,
                        "note": f"Amount changed by human from {args['amount']:,.0f}"}
                return True, args, ""
            except (ValueError, EOFError):
                print("     Not a number, try again.")


# ===========================================================================
# PART 4: The "brain"
# ===========================================================================
class RealBrain:
    """Claude decides what to do."""
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()

    def think(self, messages):
        resp = self.client.messages.create(
            model="claude-sonnet-5-5", max_tokens=3000,
            system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS, messages=messages)
        return {"assistant_content": resp.content,
                "text": "".join(b.text for b in resp.content if b.type == "text"),
                "tool_calls": [{"id": b.id, "name": b.name, "input": b.input}
                               for b in resp.content if b.type == "tool_use"]}


class FakeBrain:
    """Offline stand-in for an AI, written as a step-by-step plan.
    Each `yield` asks for ONE tool and receives its result back.
    A real LLM figures out this plan by itself from the system prompt."""

    def __init__(self):
        self.plan = self._plan()
        self.started = False

    def think(self, messages):
        if not self.started:
            self.started = True
            step = next(self.plan)
        else:
            result = json.loads(messages[-1]["content"][0]["content"])
            step = self.plan.send(result)
        return step

    @staticmethod
    def _call(name, args, thought):
        return {"assistant_content": thought, "text": thought,
                "tool_calls": [{"id": f"call_{random.randint(0, 10**9)}",
                                "name": name, "input": args}]}

    def _plan(self):
        memory = yield self._call("recall_memory", {"keyword": ""},
                                  "Before touching money, let me check what I remember.")
        facts = " ".join(m["fact"] for m in memory)
        names = [s[1] for s in SUPPLIERS]
        must_check = [n for n in names if n in facts and "delivery" in facts.split(n)[1][:80]]
        discount = {n: 0.02 for n in names if n in facts and "2% discount" in facts.split(n)[1][:40]}
        watch = [n for n in names if n in facts and "duplicate" in facts.split(n)[1][:60]]

        unpaid = yield self._call("list_unpaid_invoices", {},
                                  f"Memory says: check delivery for {must_check}, "
                                  f"discount for {list(discount)}"
                                  + (f", watch duplicates from {watch}" if watch else "")
                                  + ". Now listing unpaid invoices.")
        dups = yield self._call("find_duplicate_invoices", {},
                                f"{len(unpaid)} unpaid invoices. Checking for duplicates.")
        dup_ids = {d["our_ids"].split(",")[-1]: d for d in dups}   # hold the later copy

        paid, held, rejected = [], [], []
        for inv in unpaid:
            iid, sup = inv["id"], inv["supplier"]
            if iid in dup_ids:
                d = dup_ids[iid]
                yield self._call("hold_invoice",
                                 {"invoice_id": iid,
                                  "reason": f"Duplicate of {d['our_ids'].split(',')[0]} "
                                            f"(bill {d['supplier_invoice_no']})"},
                                 f"{iid} is a duplicate bill from {sup} - holding it.")
                held.append(f"{iid} {sup}: duplicate")
                continue
            if sup in must_check:
                r = yield self._call("check_delivery_receipt", {"invoice_id": iid},
                                     f"Memory rule: verify delivery for {sup} ({iid}).")
                if not r["delivered"]:
                    yield self._call("hold_invoice",
                                     {"invoice_id": iid, "reason": "Goods not delivered yet"},
                                     f"No delivery receipt for {iid} - holding it.")
                    held.append(f"{iid} {sup}: not delivered")
                    continue
            amount, note = inv["amount"], "Full payment"
            if sup in discount and inv["days_since_invoice"] <= 10:
                amount = round(inv["amount"] * (1 - discount[sup]), 2)
                note = f"2% early-payment discount (saved Rs {inv['amount'] - amount:,.0f})"
            r = yield self._call("pay_invoice",
                                 {"invoice_id": iid, "amount": amount, "note": note},
                                 f"{iid} from {sup} looks correct. Requesting payment of "
                                 f"Rs {amount:,.0f}.")
            if r.get("status") == "paid":
                paid.append(f"{iid} {sup}: Rs {r['amount']:,.0f} ({r.get('note', note)})")
            else:
                rejected.append(f"{iid} {sup}: {r.get('reason') or r.get('error')}")

        for d in dups:
            if d["supplier"] not in watch:
                yield self._call("save_memory",
                                 {"fact": f"{d['supplier']} sent a duplicate invoice "
                                          f"({d['supplier_invoice_no']}) in Dec 2026 - "
                                          f"double-check their bill numbers."},
                                 f"Saving a lesson about {d['supplier']} for next time.")

        summary = yield self._call("get_payment_summary", {}, "Final totals.")
        lines = ["PAID:"] + [f"  ✅ {p}" for p in paid or ["(none)"]]
        lines += ["ON HOLD:"] + [f"  ⏸  {h}" for h in held or ["(none)"]]
        if rejected:
            lines += ["NOT PAID (rejected or refused):"] + [f"  ❌ {r}" for r in rejected]
        lines += ["TOTALS:"] + [f"  {s['status']}: {s['invoices']} invoices, "
                                f"Rs {s['bill_total']:,.0f}" for s in summary]
        report = "\n".join(lines)
        yield {"assistant_content": report, "text": report, "tool_calls": []}


# ===========================================================================
# PART 5: THE AGENT LOOP (now with an approval gate)
# ===========================================================================
def run_agent(task, brain, auto_approve=False, max_steps=40):
    print(f"TASK: {task}\n" + "=" * 70)
    messages = [{"role": "user", "content": task}]          # short-term memory

    for step in range(1, max_steps + 1):
        decision = brain.think(messages)                     # 1. THINK
        if decision["text"] and decision["tool_calls"]:
            print(f"\n[step {step}] 🧠 {decision['text']}")
        if not decision["tool_calls"]:                       # 2. DONE?
            print("\n" + "=" * 70 + "\nFINAL REPORT\n" + decision["text"])
            return decision["text"]

        messages.append({"role": "assistant", "content": decision["assistant_content"]})
        results = []
        for call in decision["tool_calls"]:
            name, args = call["name"], dict(call["input"])

            if name in RISKY_TOOLS:                          # 3. HUMAN GATE
                ok, args, reason = ask_human_approval(name, args, auto_approve)
                if not ok:
                    output = {"status": "rejected", "reason": reason}
                    print(f"     ❌ {output}")
                    results.append({"type": "tool_result", "tool_use_id": call["id"],
                                    "content": json.dumps(output)})
                    continue

            print(f"[step {step}] 🔧 {name}({json.dumps(args)[:90]})")
            try:                                             # 4. ACT
                output = TOOLS[name](**args)
            except Exception as e:
                output = {"error": str(e)}
            print(f"          ↳ {json.dumps(output)[:110]}")
            results.append({"type": "tool_result", "tool_use_id": call["id"],
                            "content": json.dumps(output)})
        messages.append({"role": "user", "content": results})  # 5. REMEMBER result

    print("Stopped: step limit reached.")


if __name__ == "__main__":
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    words = [a for a in sys.argv[1:] if not a.startswith("--")]

    if "--reset-memory" in flags and os.path.exists(MEMORY_DB):
        os.remove(MEMORY_DB)
        print("[setup] Long-term memory erased.")
    create_store_database()
    create_memory_database()
    print(f"[setup] {STORE_DB}: 5 suppliers, 13 invoices | "
          f"{MEMORY_DB}: {len(recall_memory())} remembered facts\n")

    task = words[0] if words else (
        "Check all unpaid supplier invoices and pay the ones that are correct.")
    brain = RealBrain() if "--real" in flags else FakeBrain()
    run_agent(task, brain, auto_approve="--yes" in flags)

    print("\n--- Long-term memory now contains ---")
    for m in recall_memory():
        print(f"  • ({m['saved_on']}) {m['fact']}")