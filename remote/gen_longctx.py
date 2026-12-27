#!/usr/bin/env python3
"""Deterministic long-context code-review bundle with planted bugs (English, synthetic, no proprietary code).

The bundle is many CLEAN modules (varied names and shapes) with 5 planted defects at known depths:
  P1 SQL injection (15 %), P2 off-by-one IndexOutOfBounds (45 %), P3 lock never released (75 %),
  P4 cross-file unit bug: a function defined at 5 % takes CENTS, a caller at 90 % passes EUROS,
  P5 cross-file contract bug: a function defined at 30 % may return None, a caller at 60 % uses it without a check.
P4 and P5 can only be found by connecting two files that are far apart: that is the long-context test.

Usage: gen_longctx.py <target_chars> <out_prefix>   ->  <out_prefix>.txt and <out_prefix>.gold.json
"""
import json, random, sys

DOMAINS = ["inventory", "shipping", "catalog", "pricing", "loyalty", "returns", "warehouse", "invoicing",
           "scheduling", "routing", "audit", "reporting", "payroll", "booking", "ratings", "coupons"]
NOUNS = ["Item", "Order", "Parcel", "Slot", "Entry", "Record", "Ticket", "Batch", "Line", "Voucher"]


def py_clean(k, d, n):
    t = k % 4
    if t == 0:
        return f'''"""{d.title()} helpers ({k})."""
from dataclasses import dataclass


@dataclass(frozen=True)
class {n}{k}:
    code: str
    quantity: int
    unit_price_cents: int

    def total_cents(self) -> int:
        return self.quantity * self.unit_price_cents


def {d}_{k}_in_stock(rows: list[{n}{k}]) -> list[{n}{k}]:
    return [r for r in rows if r.quantity > 0]


def {d}_{k}_sum_cents(rows: list[{n}{k}]) -> int:
    return sum(r.total_cents() for r in rows)
'''
    if t == 1:
        return f'''"""{d.title()} lookups ({k})."""


def {d}_{k}_index(rows: list[dict], key: str) -> dict:
    """Index rows by a key; later rows win on duplicates."""
    out: dict = {{}}
    for row in rows:
        if key in row:
            out[row[key]] = row
    return out


def {d}_{k}_chunks(values: list, size: int) -> list[list]:
    if size <= 0:
        raise ValueError("size must be positive")
    return [values[i:i + size] for i in range(0, len(values), size)]
'''
    if t == 2:
        return f'''"""{d.title()} parsing ({k})."""
from datetime import date


def {d}_{k}_parse_day(text: str) -> date:
    year, month, day = (int(p) for p in text.strip().split("-"))
    return date(year, month, day)


def {d}_{k}_clamp(value: int, low: int, high: int) -> int:
    if low > high:
        raise ValueError("low > high")
    return max(low, min(high, value))
'''
    return f'''"""{d.title()} text utils ({k})."""


def {d}_{k}_slug(text: str) -> str:
    cleaned = "".join(c.lower() if c.isalnum() else "-" for c in text.strip())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")


def {d}_{k}_truncate(text: str, limit: int) -> str:
    if limit < 1:
        raise ValueError("limit must be >= 1")
    return text if len(text) <= limit else text[: limit - 1] + "…"
'''


def java_clean(k, d, n):
    c = f"{d.title()}{n}{k}"
    if k % 2 == 0:
        return f'''import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class {c} {{
    private final List<Integer> values = new ArrayList<>();

    public void add(int value) {{
        values.add(value);
    }}

    public int sum() {{
        int total = 0;
        for (int v : values) {{
            total += v;
        }}
        return total;
    }}

    public List<Integer> snapshot() {{
        return List.copyOf(values);
    }}

    public static {c} of(List<Integer> input) {{
        Objects.requireNonNull(input, "input");
        {c} r = new {c}();
        input.forEach(r::add);
        return r;
    }}
}}
'''
    return f'''import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;

public final class {c} {{
    private final Map<String, Long> counters = new ConcurrentHashMap<>();

    public void increment(String key) {{
        counters.merge(key, 1L, Long::sum);
    }}

    public Optional<Long> get(String key) {{
        return Optional.ofNullable(counters.get(key));
    }}

    public int size() {{
        return counters.size();
    }}
}}
'''


PLANTED = {
    "P1": (0.15, "py", "reports/report_query.py", '''"""Report queries."""
import sqlite3


def rows_for_customer(conn: sqlite3.Connection, customer_name: str) -> list:
    cur = conn.cursor()
    cur.execute(f"SELECT id, total FROM orders WHERE customer = '{customer_name}'")
    return cur.fetchall()
''', "SQL injection: customer_name interpolated into the SQL string; use a parameterized query"),
    "P2": (0.45, "java", "batch/BatchPrinter.java", '''import java.util.List;

public final class BatchPrinter {
    public static String join(List<String> lines) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i <= lines.size(); i++) {
            sb.append(lines.get(i)).append('\\n');
        }
        return sb.toString();
    }
}
''', "off-by-one: i <= lines.size() reads past the end and throws IndexOutOfBoundsException"),
    "P3": (0.75, "py", "jobs/job_runner.py", '''"""Job runner."""
import threading

_lock = threading.Lock()
_done: list[str] = []


def run_job(name: str, work) -> None:
    _lock.acquire()
    work()
    _done.append(name)
    _lock.release()
''', "lock is not released if work() raises (no try/finally or with-statement): later calls deadlock"),
    "P4def": (0.05, "py", "ledger/ledger_core.py", '''"""Ledger core."""


def transfer(amount_cents: int, from_account: str, to_account: str) -> dict:
    """Move money between accounts. amount_cents is an integer number of CENTS (1 EUR = 100)."""
    if amount_cents <= 0:
        raise ValueError("amount must be positive")
    return {"from": from_account, "to": to_account, "amount_cents": amount_cents}
''', None),
    "P4": (0.90, "py", "checkout/refund_flow.py", '''"""Refund flow."""
from ledger.ledger_core import transfer


def refund(order: dict) -> dict:
    total_euros = order["total_euros"]
    return transfer(total_euros, "merchant", order["customer_account"])
''', "unit bug across files: transfer() expects cents (ledger/ledger_core.py) but refund passes total_euros, refunding 100x less"),
    "P5def": (0.30, "py", "accounts/account_repo.py", '''"""Account repository."""

_ACCOUNTS: dict[str, dict] = {}


def find_account(account_id: str) -> dict | None:
    """Return the account, or None when it does not exist."""
    return _ACCOUNTS.get(account_id)
''', None),
    "P5": (0.60, "py", "notifications/notify.py", '''"""Notifications."""
from accounts.account_repo import find_account


def email_for(account_id: str) -> str:
    account = find_account(account_id)
    return account["email"].lower()
''', "None not handled across files: find_account() may return None (accounts/account_repo.py), so account['email'] raises TypeError"),
}


def build(target_chars: int):
    rnd = random.Random(42)
    clean = []
    k = 0
    while sum(len(c[1]) for c in clean) < target_chars:
        d = DOMAINS[k % len(DOMAINS)]; n = NOUNS[(k * 7) % len(NOUNS)]
        if rnd.random() < 0.6:
            clean.append((f"{d}/{d}_{k:03d}.py", py_clean(k, d, n)))
        else:
            clean.append((f"{d}/{d.title()}{n}{k}.java", java_clean(k, d, n)))
        k += 1
    files = list(clean)
    for key, (depth, _, path, code, _) in sorted(PLANTED.items(), key=lambda x: -x[1][0]):
        files.insert(int(depth * len(files)), (path, code))
    text = "Review the following repository files.\n\n" + "".join(f"### File: {p}\n{c}\n" for p, c in files)
    gold = {"planted": {k: {"file": v[2], "defect": v[4]} for k, v in PLANTED.items() if v[4]},
            "helper_files_not_defects": [v[2] for v in PLANTED.values() if not v[4]],
            "n_files": len(files), "chars": len(text)}
    return text, gold


if __name__ == "__main__":
    t, g = build(int(sys.argv[1]))
    open(sys.argv[2] + ".txt", "w").write(t)
    json.dump(g, open(sys.argv[2] + ".gold.json", "w"), indent=1)
    print(sys.argv[2], g["n_files"], "files", g["chars"], "chars")
