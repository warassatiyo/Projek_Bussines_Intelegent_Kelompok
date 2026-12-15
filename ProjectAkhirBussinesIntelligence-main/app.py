"""
Aplikasi Web Flask Dashboard Business Intelligence:
Estimasi Harga Rumah Jabodetabek menggunakan Multiple Linear Regression (MLR).
"""

import os
from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from ml_engine import HousePriceEngine

app = Flask(__name__)
engine = HousePriceEngine()

ALLOWED_EXPORTS = {
    "01_house_raw.csv",
    "02_house_clean.csv",
    "04_predictions.csv",
    "05_model_evaluation.csv",
    "06_coefficients.csv",
    "08_price_by_city.csv",
    "09_data_quality_check.csv",
    "10_cleaning_log.csv",
    "12_dashboard_house.csv",
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview")
def api_overview():
    return jsonify(engine.get_overview())


@app.route("/api/powerbi")
def api_powerbi():
    city = request.args.get("city", "")
    split = request.args.get("split", "")
    certificate = request.args.get("certificate", "")
    furnishing = request.args.get("furnishing", "")
    min_b = request.args.get("min_building", type=float)
    max_b = request.args.get("max_building", type=float)
    return jsonify(
        engine.get_powerbi_view(
            city=city,
            split=split,
            certificate=certificate,
            furnishing=furnishing,
            min_building=min_b,
            max_building=max_b,
        )
    )


@app.route("/api/eda")
def api_eda():
    return jsonify(engine.get_eda())


@app.route("/api/model")
def api_model():
    return jsonify(engine.get_model_details())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    return jsonify(engine.predict(payload))


@app.route("/api/houses")
def api_houses():
    city = request.args.get("city", "")
    split = request.args.get("split", "")
    search = request.args.get("search", "")
    sort_by = request.args.get("sort_by", "Actual_Price")
    sort_dir = request.args.get("sort_dir", "desc")
    try:
        page = int(request.args.get("page", 1))
    except ValueError:
        page = 1
    try:
        per_page = int(request.args.get("per_page", 15))
    except ValueError:
        per_page = 15

    return jsonify(
        engine.get_houses(
            city=city,
            split=split,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
            page=page,
            per_page=per_page,
        )
    )


@app.route("/api/outputs")
def api_outputs():
    files = []
    for name in sorted(ALLOWED_EXPORTS):
        path = os.path.join(engine.out_dir, name)
        if os.path.isfile(path):
            files.append({
                "name": name,
                "size_kb": round(os.path.getsize(path) / 1024, 1),
            })
    return jsonify({"files": files})


@app.route("/api/export/<path:filename>")
def api_export(filename):
    if filename not in ALLOWED_EXPORTS:
        abort(404)
    return send_from_directory(engine.out_dir, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
