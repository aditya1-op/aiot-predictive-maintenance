"""Local, single-workspace synthetic fleet demo. Run: python -m web.app."""
from __future__ import annotations
import csv
from contextlib import contextmanager
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, Response, jsonify, request
from run_experiment import generate_assets, features, WINDOW, SIGNALS, RUL_CAP

ROOT = Path(__file__).resolve().parents[1]


def create_app(database=None):
    app = Flask(__name__, static_folder='static', static_url_path='/static')
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
    db_path = Path(database or os.environ.get('FLEETSCOPE_DB', ROOT / 'instance/fleet.db'))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / 'results/summary.json').read_text())
    model_path = ROOT / 'results/selected_model.joblib'
    # Only the trusted, repository-owned artifact is loaded. No model uploads.
    model = joblib.load(model_path)
    model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
    generated = generate_assets()
    ids = summary['selection']['sealed_test_asset_ids'][:8]
    assets = {aid: generated[aid] for aid in ids}
    predictions = {aid: np.clip(model.predict(np.array([
        features(signal[end-WINDOW:end]) for end in range(WINDOW, len(signal)+1)
    ])), 0, RUL_CAP) for aid, signal in assets.items()}
    names = ['Feed pump', 'Drive motor', 'Air compressor', 'Coolant pump',
             'Conveyor drive', 'Exhaust fan', 'Hydraulic pump', 'Mixer motor']
    initial = {aid: max(WINDOW, int(len(assets[aid]) * fraction))
               for aid, fraction in zip(ids, (.30, .40, .50, .60, .72, .82, .92, .97))}

    @contextmanager
    def connect():
        db = sqlite3.connect(db_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    with connect() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS replay (asset_id INTEGER PRIMARY KEY, cycle INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, asset_id INTEGER NOT NULL,
            title TEXT NOT NULL, assignee TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));
        CREATE UNIQUE INDEX IF NOT EXISTS one_active_ticket ON tickets(asset_id) WHERE status != 'completed';
        ''')
        db.executemany('INSERT OR IGNORE INTO replay VALUES (?,?)', initial.items())

    def snapshot(db):
        rows = []
        for row in db.execute('SELECT * FROM replay ORDER BY asset_id'):
            aid, cycle = row['asset_id'], row['cycle']
            if aid not in assets:
                continue
            rul = float(predictions[aid][cycle-WINDOW])
            status = 'critical' if rul <= 30 else 'watch' if rul <= 75 else 'normal'
            rows.append(dict(id=aid, name=names[ids.index(aid)], code=f'AS-{aid:03}',
                cycle=cycle, total_cycles=len(assets[aid]), rul=round(rul, 1), status=status,
                ended=cycle == len(assets[aid]),
                sensors=dict(zip(SIGNALS, map(float, assets[aid][cycle-1])))))
        return rows

    @app.before_request
    def same_origin():
        if request.method in ('POST', 'PATCH'):
            origin = request.headers.get('Origin')
            if origin and origin != request.host_url.rstrip('/'):
                return jsonify(error='Cross-origin writes are disabled.'), 403
            if not request.is_json:
                return jsonify(error='Send application/json.'), 415

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'self'"
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/')
    def index():
        return app.send_static_file('index.html')

    @app.get('/api/fleet')
    def fleet():
        with connect() as db:
            rows = snapshot(db)
            tickets = [dict(t) for t in db.execute('SELECT * FROM tickets ORDER BY id DESC')]
        return jsonify(assets=rows, tickets=tickets, model=dict(
            name=summary['selection']['selected_model'], version=model_id,
            test_rmse=summary['test']['rmse'], test_mae=summary['test']['mae'],
            source='Synthetic held-out asset replay', window=WINDOW, features=72))

    @app.get('/api/assets/<int:aid>')
    def detail(aid):
        if aid not in assets:
            return jsonify(error='Asset not found.'), 404
        with connect() as db:
            cycle = db.execute('SELECT cycle FROM replay WHERE asset_id=?', (aid,)).fetchone()[0]
        start = max(WINDOW, cycle-59)
        return jsonify(cycles=list(range(start, cycle+1)),
            predictions=predictions[aid][start-WINDOW:cycle-WINDOW+1].round(2).tolist(),
            temperature=assets[aid][start-1:cycle, 0].round(2).tolist(),
            vibration=assets[aid][start-1:cycle, 1].round(2).tolist())

    @app.post('/api/replay/step')
    def step():
        with connect() as db:
            db.execute('BEGIN IMMEDIATE')
            for aid, signal in assets.items():
                db.execute('UPDATE replay SET cycle=min(cycle+5, ?) WHERE asset_id=?', (len(signal), aid))
        return jsonify(ok=True)

    @app.post('/api/replay/reset')
    def reset():
        with connect() as db:
            db.executemany('UPDATE replay SET cycle=? WHERE asset_id=?', [(c, aid) for aid, c in initial.items()])
        return jsonify(ok=True)

    @app.post('/api/tickets')
    def create_ticket():
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify(error='Expected a JSON object.'), 400
        aid, title, assignee = data.get('asset_id'), data.get('title'), data.get('assignee', '')
        if type(aid) is not int or aid not in assets:
            return jsonify(error='Choose an existing asset.'), 400
        if not isinstance(title, str) or not 3 <= len(title.strip()) <= 120:
            return jsonify(error='Title must be 3–120 characters.'), 400
        if not isinstance(assignee, str) or len(assignee.strip()) > 60:
            return jsonify(error='Assignee must be at most 60 characters.'), 400
        try:
            with connect() as db:
                cur = db.execute('INSERT INTO tickets(asset_id,title,assignee) VALUES (?,?,?)',
                                 (aid, title.strip(), assignee.strip()))
                ticket_id = cur.lastrowid
        except sqlite3.IntegrityError:
            return jsonify(error='This asset already has an active ticket.'), 409
        return jsonify(id=ticket_id), 201

    @app.patch('/api/tickets/<int:ticket_id>')
    def update_ticket(ticket_id):
        data = request.get_json()
        status = data.get('status') if isinstance(data, dict) else None
        transitions = {'open': 'in_progress', 'in_progress': 'completed'}
        with connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status FROM tickets WHERE id=?', (ticket_id,)).fetchone()
            if row is None:
                return jsonify(error='Ticket not found.'), 404
            if status != transitions.get(row['status']) or status is None:
                return jsonify(error='Move open tickets to in_progress, then completed.'), 400
            db.execute("UPDATE tickets SET status=?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE id=?", (status, ticket_id))
        return jsonify(ok=True)

    @app.get('/api/export')
    def export():
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['source', 'asset', 'cycle', 'predicted_rul_cycles', 'state', 'model_version'])
        with connect() as db:
            for row in snapshot(db):
                writer.writerow(['synthetic replay', row['code'], row['cycle'], row['rul'], row['status'], model_id])
        return Response(output.getvalue(), mimetype='text/csv', headers={'Content-Disposition': 'attachment; filename=fleetscope-snapshot.csv'})

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=8000, debug=False)
