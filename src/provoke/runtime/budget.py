"""Persistent request reservations for this diagnostic round, outside Agent policy."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time


class BudgetLimit(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, max_calls=200, max_tokens=2_000_000, token_policy='reserved'):
        if token_policy not in ('reserved','usage_threshold'):
            raise ValueError('Unknown token budget policy')
        self.path = path
        self.token_policy = token_policy
        self.limits = {'max_calls': max_calls, 'max_tokens': max_tokens}
        if token_policy == 'usage_threshold':self.limits['token_policy'] = token_policy
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS limits (value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, owner TEXT, reserved INTEGER, '
                       'status TEXT, attempted INTEGER, tokens INTEGER, seconds REAL, cancellation INTEGER)')
            db.execute('BEGIN IMMEDIATE')
            previous = db.execute('SELECT value FROM limits').fetchone()
            if previous and json.loads(previous[0]) != self.limits:
                raise ValueError('Persistent round limits cannot be changed')
            if not previous:
                db.execute('INSERT INTO limits VALUES (?)', (json.dumps(self.limits),))

    def snapshot(self, db=None) -> dict:
        if db is None:
            with closing(sqlite3.connect(self.path)) as connection:
                return self.snapshot(connection)
        rows = db.execute('SELECT reserved,status,attempted,tokens,seconds,cancellation FROM attempts').fetchall()
        return dict(self.limits, model_attempts=sum(r[2] for r in rows),
                    pending_reservations=sum(r[1] == 'pending' for r in rows),
                    known_tokens=sum(r[3] or 0 for r in rows),
                    charged_tokens=sum(r[3] if r[3] is not None else r[0] if r[1] != 'unsent' and self.token_policy=='reserved' else 0 for r in rows),
                    unknown_usage_calls=sum(r[1] == 'unknown' for r in rows),
                    request_seconds=sum(r[4] or 0 for r in rows),
                    cancellation_unconfirmed=sum(r[5] or 0 for r in rows),
                    overrun=self.token_policy=='reserved' and any(r[3] is not None and r[3] > r[0] for r in rows),
                    token_threshold_exceeded=sum(r[3] or 0 for r in rows)>self.limits['max_tokens'])

    def can_start(self, calls: int, tokens: int, db=None) -> bool:
        s = self.snapshot(db)
        return (not (s['pending_reservations'] or s['unknown_usage_calls'] or s['cancellation_unconfirmed'] or s['overrun'])
                and s['model_attempts'] + calls <= s['max_calls']
                and (s['charged_tokens'] < s['max_tokens'] if self.token_policy=='usage_threshold' else s['charged_tokens'] + tokens <= s['max_tokens']))

    def reserve(self, owner: dict, tokens: int) -> int:
        if type(tokens) is not int or tokens < 0 or tokens == 0 and self.token_policy != 'usage_threshold':
            raise ValueError('Positive reservation or explicit usage-threshold zero required')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if not self.can_start(1, tokens, db):
                raise BudgetLimit('Cumulative budget or unresolved request stops further generation')
            return db.execute('INSERT INTO attempts(owner,reserved,status,attempted) VALUES (?,?,?,?)',
                              (json.dumps(owner), tokens, 'pending', 1)).lastrowid

    def settle(self, number: int, row: dict) -> None:
        attempted = bool(row.get('model_attempt'))
        tokens = (row.get('usage') or {}).get('total_tokens')
        known = type(tokens) is int and tokens >= 0
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            current = db.execute('SELECT status FROM attempts WHERE id=?', (number,)).fetchone()
            if not current or current[0] != 'pending':
                raise ValueError('Reservation must be settled exactly once')
            db.execute('UPDATE attempts SET status=?,attempted=?,tokens=?,seconds=?,cancellation=? WHERE id=?',
                       ('known' if attempted and known else 'unknown' if attempted else 'unsent', int(attempted),
                        tokens if attempted and known else None, row.get('elapsed_seconds', 0),
                        int(bool(row.get('cancellation_unconfirmed'))), number))


def budget_backend(model: str, config: dict, trace, ledger: Ledger, owner: dict):
    """Track one pending call; threshold mode charges only returned usage."""
    from provoke.llm.backend import Backend

    class BudgetBackend(Backend):
        def call(self, *args, **kwargs):
            try:
                number = ledger.reserve(owner, 0 if self.config.get('token_budget_policy')=='usage_threshold' else int(self.config['context_tokens']))
            except BudgetLimit as exc:
                self.halted = True
                row = dict(status='preflight_failed', model_attempt=False, usage=None, error=str(exc),
                           call_id='cumulative_budget_stop', elapsed_seconds=0)
                self.emit({'event': 'cumulative_budget_stop', **row})
                return row
            started = time.monotonic()
            try:
                row = super().call(*args, **kwargs)
            except BaseException:
                # A crash leaves a pending reservation and blocks automatic continuation.
                raise
            ledger.settle(number, row)
            self.emit({'event': 'cumulative_budget_settled', 'ledger_id': number,
                       'wrapper_seconds': time.monotonic() - started, 'budget': ledger.snapshot()})
            return row

    return BudgetBackend(model, config, trace)
