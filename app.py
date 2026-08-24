from flask import Flask, jsonify, request

from predict import predict_placement


app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        student = request.get_json()

        required_fields = [
            "CGPA",
            "Attendance",
            "CodingScore",
            "Projects",
            "Internship",
            "CommunicationSkills",
        ]

        for field in required_fields:
            if field not in student:
                return jsonify({
                    "error": f"Missing field: {field}"
                }), 400

        result = predict_placement(student)

        return jsonify(result)

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000
    )

    