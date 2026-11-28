"""Web dashboard: view attendance, export CSV, manage registered people.

Usage:
    python app.py     ->  open http://127.0.0.1:5000
"""
import csv
import io
from datetime import date

from flask import Flask, Response, redirect, render_template, request, url_for

from database import delete_person, get_attendance, get_people, init_db

app = Flask(__name__)
init_db()


@app.route("/")
def index():
    selected = request.args.get("date") or date.today().isoformat()
    records = get_attendance(selected)
    people = get_people()
    present = {r["name"] for r in records}
    absent = [p["name"] for p in people if p["name"] not in present]
    return render_template(
        "index.html",
        selected=selected,
        records=records,
        people=people,
        absent=absent,
    )


@app.route("/export")
def export():
    selected = request.args.get("date") or date.today().isoformat()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Name", "Date", "Time"])
    for r in get_attendance(selected):
        writer.writerow([r["name"], r["date"], r["time"]])
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=attendance_{selected}.csv"},
    )


@app.route("/people/<int:person_id>/delete", methods=["POST"])
def remove_person(person_id):
    delete_person(person_id)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
