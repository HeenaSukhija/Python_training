"""
Day 12 - Agent Foundations: Single-Agent Prototype
==================================================
"FreshMart Grocery - Accounts Assistant"

A single AI agent that:
  1. PARSES the user's requirement        -> tool: parse_requirements
  2. SEARCHES a document repository       -> tool: search_documents (BM25)
  3. Looks up live invoice data           -> tool: query_invoices
  4. Does exact arithmetic                -> tool: calculate
  5. DECIDES which tools to use, and when (the agent loop)
  6. Returns ONE consolidated answer with sources

No extra libraries needed for the offline demo. For the real AI brain:
    pip install anthropic
    set ANTHROPIC_API_KEY=your-key        (Windows)  /  export ... (Mac/Linux)

Run:
    python day12_agent.py                          # interactive chat (offline brain)
    python day12_agent.py "your question"          # one question
    python day12_agent.py --samples                # run 5 sample queries -> markdown file
    python day12_agent.py --real "your question"   # use Claude as the brain
"""

import ast
import json
import math
import operator
import os
import re
import sqlite3
import sys
from collections import Counter
from datetime import date, timedelta

try:                                   # print safely on Windows terminals
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "knowledge_base")
DB_FILE = os.path.join(HERE, "freshmart.db")
TODAY = date(2026, 12, 12)
SUPPLIERS = ["Fresh Farms", "Dairy King", "Golden Grain", "Spice Route", "Crunchy Snacks"]


# ===========================================================================
# 1. KNOWLEDGE SOURCE: a small document repository (created on first run)
# ===========================================================================
DOCUMENTS = {
    "payment_policy.md": """# FreshMart Supplier Payment Policy

## Approval limits
Invoices up to Rs 25,000 can be approved by the accounts executive.
Invoices above Rs 25,000 and up to Rs 1,00,000 need approval from the store manager.
Invoices above Rs 1,00,000 need approval from the owner before payment.

## Payment terms
Standard payment terms are net 30 days from the invoice date unless the supplier contract says otherwise.
Payments are made by bank transfer (NEFT/RTGS) every Tuesday and Friday.

## Holding an invoice
An invoice must be put on hold if goods were not delivered, the amount does not match the purchase order, or the supplier GSTIN is missing.
""",
    "duplicate_invoice_sop.md": """# SOP: Handling Duplicate Invoices

## What counts as a duplicate
Two invoices from the same supplier with the same bill number and the same amount are treated as duplicates.

## Steps when the same invoice arrives twice
1. Pay only the first invoice received. Put the second copy on hold.
2. Email the supplier and ask them to confirm the duplicate in writing.
3. Once confirmed, cancel the duplicate in the system with the note DUPLICATE.
4. Record the incident so the team double-checks that supplier's bills for the next 3 months.
""",
    "contract_fresh_farms.md": """# Supplier Contract: Fresh Farms (vegetables and fruits)

## Early payment discount
Fresh Farms gives a 2% early payment discount if the invoice is paid within 10 days of the invoice date.
After 10 days the full invoice amount is payable.

## Delivery and quality
Deliveries arrive daily before 6 AM. Spoiled produce must be reported within 4 hours of delivery for a credit note.
""",
    "contract_dairy_king.md": """# Supplier Contract: Dairy King (milk, curd, paneer)

## Delivery receipt rule
No Dairy King invoice may be paid unless a signed delivery receipt is on file. Dairy King has billed for undelivered milk in the past.

## Returns
Spoiled or leaking packets can be returned within 24 hours. Dairy King issues a credit note against the next invoice.

## Payment terms
Payment is due within 15 days of the invoice date. A late fee of 1.5% per month applies after that.
""",
    "contract_golden_grain.md": """# Supplier Contract: Golden Grain (rice, atta, dal)

## Payment terms
Golden Grain allows net 45 days from the invoice date.

## Volume discount
If total purchases from Golden Grain exceed Rs 1,00,000 in a calendar month, a 5% volume rebate is credited the next month.
""",
    "store_faq.md": """# FreshMart Accounts FAQ

## Who do I contact for supplier disputes?
Raise disputes with the store manager first. If unresolved in 7 days, escalate to the owner.

## When are payment runs?
Supplier payment runs happen every Tuesday and Friday.

## What documents are needed to pay an invoice?
The invoice with supplier GSTIN, the purchase order, and the delivery receipt.
""",
}


def build_knowledge_base():
    os.makedirs(DOCS_DIR, exist_ok=True)
    for name, text in DOCUMENTS.items():
        path = os.path.join(DOCS_DIR, name)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)


def build_database():
    db = sqlite3.connect(DB_FILE)
    db.executescript("""
        DROP TABLE IF EXISTS invoices;
        CREATE TABLE invoices (id TEXT PRIMARY KEY, supplier TEXT, bill_no TEXT,
            amount REAL, invoice_date TEXT, delivered INTEGER, status TEXT);""")
    d = lambda n: (TODAY - timedelta(days=n)).isoformat()
    db.executemany("INSERT INTO invoices VALUES (?,?,?,?,?,?,?)", [
        ("INV-2001", "Fresh Farms",    "FF-501", 12500, d(4),  1, "UNPAID"),
        ("INV-2002", "Dairy King",     "DK-502", 18750, d(9),  0, "UNPAID"),
        ("INV-2003", "Golden Grain",   "GG-503",  8400, d(12), 1, "UNPAID"),
        ("INV-2004", "Spice Route",    "SR-504", 46800, d(20), 1, "UNPAID"),
        ("INV-2005", "Crunchy Snacks", "CS-505", 31200, d(40), 1, "UNPAID"),
        ("INV-2006", "Fresh Farms",    "FF-506", 24000, d(15), 1, "PAID"),
        ("INV-2007", "Dairy King",     "DK-507",  8400, d(18), 1, "UNPAID"),
        ("INV-2008", "Golden Grain",   "GG-508",128000, d(6),  1, "UNPAID"),
        ("INV-2013", "Golden Grain",   "GG-503",  8400, d(11), 1, "UNPAID"),
    ])
    db.commit()
    db.close()


# ===========================================================================
# 2. TOOLS
# ===========================================================================

# ---- Tool A: requirement parser ------------------------------------------
INTENT_KEYWORDS = {
    "policy_or_contract": ["policy", "rule", "limit", "approval", "approve", "allowed",
                           "should i do", "what should", "process", "sop", "contract",
                           "terms", "discount", "late fee", "penalty", "gstin", "who",
                           "when", "documents", "rebate", "return"],
    "invoice_data": ["unpaid", "paid", "status", "owe", "outstanding", "show",
                     "list", "pending", "due"],
    "calculation": ["how much", "total", "calculate", "sum", "what amount",
                    "amount should", "after discount", "add up"],
}
STOPWORDS = set("""a an the is are was were be to of and or for in on at by with from
this that it we i you our my me can could should would do does what which how much many
any all please tell show give if there their them they its""".split())


def parse_requirements(user_input):
    """Turn free text into structured requirements the agent can plan with."""
    text = user_input.lower()
    invoice_ids = sorted(set(re.findall(r"inv-\d+", text)))
    no_ids = re.sub(r"inv-\d+", " ", text)
    suppliers = [s for s in SUPPLIERS if s.lower() in text]
    amounts = [float(a.replace(",", "")) for a in
               re.findall(r"(?:rs\.?|₹|inr)\s*([\d,]+(?:\.\d+)?)", no_ids)]
    expression = None
    m = re.search(r"(\d[\d,\.\s]*[\+\-\*/][\d,\.\s\+\-\*/()]*\d)", no_ids)
    if m:
        expression = m.group(1).replace(",", "").strip()

    intents = [name for name, words in INTENT_KEYWORDS.items()
               if any(w in text for w in words)]
    if invoice_ids and "invoice_data" not in intents:
        intents.append("invoice_data")
    if expression and "calculation" not in intents:
        intents.append("calculation")
    if not intents:
        intents = ["general_question"]

    sub_questions = [q.strip(" ?.") for q in re.split(r"\?|\band also\b|\. ", user_input)
                     if len(q.strip(" ?.")) > 3]
    keywords = [w for w in re.findall(r"[a-z]+", no_ids) if w not in STOPWORDS and len(w) > 2]

    return {"intents": intents, "invoice_ids": [i.upper() for i in invoice_ids],
            "suppliers": suppliers, "amounts": amounts, "expression": expression,
            "keywords": keywords, "sub_questions": sub_questions}


# ---- Tool B: document search (BM25 ranking over paragraph chunks) --------
def _tokens(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOPWORDS]


def _load_chunks():
    chunks = []
    for name in sorted(os.listdir(DOCS_DIR)):
        with open(os.path.join(DOCS_DIR, name), encoding="utf-8") as f:
            text = f.read()
        title = text.splitlines()[0].lstrip("# ").strip()
        for section in re.split(r"\n(?=## )", text):
            lines = section.strip().splitlines()
            if not lines or lines[0].startswith("# "):     # skip the bare title
                lines = lines[1:]
            body = "\n".join(lines).strip()
            if body:
                chunks.append({"source": name, "doc_title": title, "text": body,
                               "tokens": _tokens(title + " " + body)})
    return chunks


def search_documents(query, top_k=3):
    """BM25 keyword search. Returns the best matching sections with their source file."""
    chunks = _load_chunks()
    q = _tokens(query)
    n = len(chunks)
    avg_len = sum(len(c["tokens"]) for c in chunks) / n
    df = Counter(t for c in chunks for t in set(c["tokens"]))
    k1, b = 1.5, 0.75
    scored = []
    for c in chunks:
        tf = Counter(c["tokens"])
        score = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(c["tokens"]) / avg_len))
        if score > 0:
            scored.append({"source": c["source"], "section": c["text"].splitlines()[0].lstrip("# "),
                           "text": c["text"], "score": round(score, 2)})
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:top_k] or [{"result": "no matching documents"}]


# ---- Tool C: invoice database ---------------------------------------------
def query_invoices(invoice_id=None, supplier=None, status=None):
    sql, params = "SELECT * FROM invoices WHERE 1=1", []
    if invoice_id:
        sql += " AND id = ?"; params.append(invoice_id.upper())
    if supplier:
        sql += " AND supplier = ?"; params.append(supplier)
    if status:
        sql += " AND status = ?"; params.append(status.upper())
    db = sqlite3.connect(DB_FILE)
    db.row_factory = sqlite3.Row
    rows = [dict(r) for r in db.execute(sql + " ORDER BY id", params)]
    db.close()
    for r in rows:
        r["days_since_invoice"] = (TODAY - date.fromisoformat(r["invoice_date"])).days
        r["delivered"] = bool(r["delivered"])
    return rows


# ---- Tool D: safe calculator ---------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def calculate(expression):
    """Exact arithmetic (+ - * / and brackets) - LLMs are bad at maths."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only + - * / and brackets are allowed")
    return {"expression": expression,
            "result": round(ev(ast.parse(expression.replace(",", ""), mode="eval").body), 2)}


TOOLS = {f.__name__: f for f in [parse_requirements, search_documents, query_invoices, calculate]}

TOOL_SCHEMAS = [
    {"name": "parse_requirements",
     "description": "ALWAYS call first. Parses the user's request into intents, invoice ids, "
                    "suppliers, amounts, expressions and sub-questions.",
     "input_schema": {"type": "object", "properties": {"user_input": {"type": "string"}},
                      "required": ["user_input"]}},
    {"name": "search_documents",
     "description": "Search the company knowledge base (payment policy, SOPs, supplier "
                    "contracts, FAQ). Use for rules, limits, terms, discounts, processes.",
     "input_schema": {"type": "object",
                      "properties": {"query": {"type": "string"},
                                     "top_k": {"type": "integer", "default": 3}},
                      "required": ["query"]}},
    {"name": "query_invoices",
     "description": "Look up live invoice records (amount, date, delivered, status). "
                    "Filter by invoice_id, supplier, and/or status (PAID/UNPAID).",
     "input_schema": {"type": "object",
                      "properties": {"invoice_id": {"type": "string"},
                                     "supplier": {"type": "string"},
                                     "status": {"type": "string"}}}},
    {"name": "calculate",
     "description": "Evaluate an arithmetic expression exactly, e.g. '12500 * (1 - 2/100)'.",
     "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}},
                      "required": ["expression"]}},
]

SYSTEM_PROMPT = (
    "You are FreshMart Grocery's accounts assistant. Today is " + TODAY.isoformat() + ". "
    "First call parse_requirements on the user's message. Then decide which other tools you "
    "need: search_documents for policies/contracts, query_invoices for invoice data, "
    "calculate for any arithmetic. Do not call tools you don't need. Never guess a rule or a "
    "number - look it up. Finish with one consolidated answer and cite the source files."
)


# ===========================================================================
# 3. THE BRAIN (decides the next action)
# ===========================================================================
class RealBrain:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()

    def think(self, messages):
        r = self.client.messages.create(model="claude-sonnet-5-5", max_tokens=2000,
                                        system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS,
                                        messages=messages)
        return {"content": r.content,
                "text": "".join(b.text for b in r.content if b.type == "text"),
                "tool_calls": [{"id": b.id, "name": b.name, "input": b.input}
                               for b in r.content if b.type == "tool_use"]}


class RuleBrain:
    """Offline stand-in for an LLM. It makes the SAME kind of decisions a real
    model would - but from simple rules on the parsed requirements, so you can
    run and study the agent loop with no API key."""

    def __init__(self, user_input):
        self.user_input = user_input
        self.plan = self._plan()
        self.started = False
        self.n = 0

    def think(self, messages):
        if not self.started:
            self.started = True
            return next(self.plan)
        return self.plan.send(json.loads(messages[-1]["content"][0]["content"]))

    def _call(self, name, args, thought):
        self.n += 1
        return {"content": thought, "text": thought,
                "tool_calls": [{"id": f"call_{self.n}", "name": name, "input": args}]}

    def _plan(self):
        req = yield self._call("parse_requirements", {"user_input": self.user_input},
                               "Step 1: understand what is being asked.")
        intents = req["intents"]
        evidence, sources = [], []

        decided = []
        if "policy_or_contract" in intents or "general_question" in intents: decided.append("search_documents")
        if "invoice_data" in intents or req["invoice_ids"]: decided.append("query_invoices")
        if "calculation" in intents: decided.append("calculate")
        skipped = [t for t in ["search_documents", "query_invoices", "calculate"] if t not in decided]
        plan_note = (f"Intents = {intents}. Plan: use {decided or ['no tools']}"
                     + (f"; not needed: {skipped}." if skipped else "."))

        docs, invoices = [], []
        if "search_documents" in decided:
            query = " ".join(req["suppliers"] + req["keywords"])
            docs = yield self._call("search_documents", {"query": query, "top_k": 2},
                                    plan_note + " Searching the knowledge base.")
            plan_note = ""
            best = max((d.get("score", 0) for d in docs), default=0)
            docs = [d for d in docs if d.get("score", 0) >= 0.6 * best]   # drop weak matches
            for d in docs:
                if "text" in d:
                    body = " ".join(l for l in d["text"].splitlines()[1:] if l.strip())
                    evidence.append(f"- **{d['section']}** ({d['source']}): {body}")
                    sources.append(d["source"])

        if "query_invoices" in decided:
            targets = ([{"invoice_id": i} for i in req["invoice_ids"]] or
                       [{"supplier": s, **({"status": "UNPAID"} if "unpaid" in self.user_input.lower() else {})}
                        for s in req["suppliers"]] or
                       [{"status": "UNPAID"}])
            for args in targets:
                rows = yield self._call("query_invoices", args,
                                        (plan_note + " " if plan_note else "") + f"Looking up invoices {args}.")
                plan_note = ""
                invoices += rows
            if invoices:
                evidence.append("- **Invoice records** (freshmart.db):")
                for r in invoices:
                    evidence.append(f"  - {r['id']} | {r['supplier']} | bill {r['bill_no']} | "
                                    f"Rs {r['amount']:,.0f} | {r['days_since_invoice']} days old | "
                                    f"delivered: {'yes' if r['delivered'] else 'NO'} | {r['status']}")
                sources.append("freshmart.db")
            else:
                evidence.append("- No matching invoices found in freshmart.db.")

        conclusion = None
        tier_doc = next((d for d in docs if "approval" in d.get("section", "").lower()), None)
        if tier_doc and req["amounts"]:
            amt = req["amounts"][0]
            num = lambda x: float(x.replace(",", ""))
            for line in tier_doc["text"].splitlines():
                lo = re.search(r"above Rs ([\d,]+)", line)
                hi = re.search(r"up to Rs ([\d,]+)", line)
                if (not lo or amt > num(lo.group(1))) and (not hi or amt <= num(hi.group(1))) and (lo or hi):
                    who = re.search(r"(?:by|from) the ([a-z ]+?)(?: before|\.|$)", line)
                    conclusion = (f"An invoice of Rs {amt:,.0f} needs approval from the "
                                  f"**{who.group(1) if who else '?'}** (rule: \"{line.strip()}\").")
                    break
        if "calculate" in decided:
            expr = req["expression"]
            pct_doc = next((d for d in docs if "%" in d.get("text", "")), None)
            if not expr and invoices and pct_doc:
                pct = float(re.search(r"(\d+(?:\.\d+)?)%", pct_doc["text"]).group(1))
                days = re.search(r"within (\d+) days", pct_doc["text"])
                inv = invoices[0]
                if days and inv["days_since_invoice"] > int(days.group(1)):
                    conclusion = (f"{inv['id']} is {inv['days_since_invoice']} days old, past the "
                                  f"{days.group(1)}-day window, so the full Rs {inv['amount']:,.0f} is payable.")
                else:
                    expr = f"{inv['amount']:.0f} * (1 - {pct:g}/100)"
            elif not expr and len(invoices) > 1:
                expr = " + ".join(f"{r['amount']:.0f}" for r in invoices)
            if expr:
                calc = yield self._call("calculate", {"expression": expr},
                                        "Doing the arithmetic with the calculator tool, not guessing.")
                evidence.append(f"- **Calculation:** {calc['expression']} = **{calc['result']:,.2f}**")
                if pct_doc and invoices and len(invoices) == 1:
                    inv = invoices[0]
                    conclusion = (f"{inv['id']} is {inv['days_since_invoice']} days old, inside the discount "
                                  f"window. Pay **Rs {calc['result']:,.2f}** instead of Rs {inv['amount']:,.0f} "
                                  f"(saving Rs {inv['amount'] - calc['result']:,.2f}).")

        lines = [f"**Understood request:** {', '.join(intents)}"
                 + (f" | invoices: {', '.join(req['invoice_ids'])}" if req["invoice_ids"] else "")
                 + (f" | suppliers: {', '.join(req['suppliers'])}" if req["suppliers"] else "")
                 + (f" | amounts: {', '.join(f'Rs {a:,.0f}' for a in req['amounts'])}" if req["amounts"] else ""),
                 "", "**What I found:**"] + evidence
        if conclusion:
            lines += ["", f"**Answer:** {conclusion}"]
        lines += ["", f"**Sources:** {', '.join(dict.fromkeys(sources)) or 'none'}"]
        report = "\n".join(lines)
        yield {"content": report, "text": report, "tool_calls": []}


# ===========================================================================
# 4. THE AGENT LOOP: observe -> reason -> act -> evaluate -> repeat
# ===========================================================================
def run_agent(user_input, real=False, max_steps=10, verbose=True):
    brain = RealBrain() if real else RuleBrain(user_input)
    messages = [{"role": "user", "content": user_input}]       # state / short-term memory
    trace = []

    for step in range(1, max_steps + 1):
        decision = brain.think(messages)                          # REASON
        if not decision["tool_calls"]:                            # EVALUATE: done?
            return {"answer": decision["text"], "trace": trace, "steps": step}

        if decision["text"] and verbose:
            print(f"  [think] {decision['text']}")
        messages.append({"role": "assistant", "content": decision["content"]})
        results = []
        for call in decision["tool_calls"]:                       # ACT
            try:
                out = TOOLS[call["name"]](**call["input"])
            except Exception as e:
                out = {"error": str(e)}
            trace.append({"step": step, "tool": call["name"], "input": call["input"],
                          "thought": decision["text"]})
            if verbose:
                print(f"  [tool ] {call['name']}({json.dumps(call['input'])[:90]})")
                print(f"  [obs  ] {json.dumps(out, ensure_ascii=False)[:110]}")
            results.append({"type": "tool_result", "tool_use_id": call["id"],
                            "content": json.dumps(out, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})    # OBSERVE
    return {"answer": "Stopped: step limit reached.", "trace": trace, "steps": max_steps}


# ===========================================================================
# 5. SAMPLE QUERIES -> markdown file (deliverable)
# ===========================================================================
SAMPLE_QUERIES = [
    "What is the approval limit for paying a supplier invoice of Rs 60,000?",
    "Show me all unpaid invoices from Dairy King.",
    "Can we take the early payment discount on INV-2001 from Fresh Farms, and how much should we pay?",
    "What should I do if a supplier sends the same invoice twice?",
    "Calculate 18750 + 8400 + 31200 for me.",
]


def run_samples(real=False):
    out = ["# Day 12 - Sample Queries and Responses", "",
           f"Brain: {'Claude (claude-sonnet-5-5)' if real else 'offline RuleBrain'} | "
           f"Date in system: {TODAY.isoformat()}", ""]
    for i, q in enumerate(SAMPLE_QUERIES, 1):
        print(f"\n=== Query {i}: {q}")
        r = run_agent(q, real=real)
        print(r["answer"])
        used = [t["tool"] for t in r["trace"]]
        out += [f"## Query {i}", "", f"> {q}", "", "**Agent trace (tools chosen):**", ""]
        out += [f"{n}. `{t['tool']}({json.dumps(t['input'], ensure_ascii=False)})`"
                for n, t in enumerate(r["trace"], 1)]
        skipped = [t for t in ["search_documents", "query_invoices", "calculate"] if t not in used]
        out += ["", f"*Tools skipped as not needed:* {', '.join(skipped) or 'none'}", "",
                "**Response:**", "", r["answer"], "", "---", ""]
    path = os.path.join(HERE, "sample_queries_and_responses.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    build_knowledge_base()
    build_database()
    real = "--real" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    if "--samples" in sys.argv:
        run_samples(real)
    elif args:
        print(run_agent(args[0], real=real)["answer"])
    else:
        print("FreshMart Accounts Agent - ask a question (blank line to quit)")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            print("\nAgent:\n" + run_agent(q, real=real)["answer"])
