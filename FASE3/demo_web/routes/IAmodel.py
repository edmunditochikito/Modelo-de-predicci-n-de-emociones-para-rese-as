from flask import Blueprint, render_template, request, jsonify

from FASE2.codigo_modelo.ia_logic import (
    TRAIN_CSV,
    TEST_CSV,
    BALANCED_TRAIN_CSV,
    MODEL_FILE,
    VECTORIZER_FILE,
    load_csv_safely,
    get_label_distribution,
    generate_balanced_train,
    train_model,
    predict_text,
)

ia_bp = Blueprint("ia", __name__)


@ia_bp.route("/", methods=["GET"])
def index():
    """Página principal de la demo web."""
    train_exists = TRAIN_CSV.exists()
    test_exists = TEST_CSV.exists()
    balanced_exists = BALANCED_TRAIN_CSV.exists()
    model_ready = MODEL_FILE.exists() and VECTORIZER_FILE.exists()

    dist_original = None
    dist_balanced = None

    if train_exists:
        try:
            df_train = load_csv_safely(TRAIN_CSV)
            dist_original = get_label_distribution(df_train)
        except Exception:
            dist_original = "Error al leer train.csv"

    if balanced_exists:
        try:
            df_bal = load_csv_safely(BALANCED_TRAIN_CSV)
            dist_balanced = get_label_distribution(df_bal)
        except Exception:
            dist_balanced = "Error al leer train_balanced.csv"

    return render_template(
        "index.html",
        train_exists=train_exists,
        test_exists=test_exists,
        balanced_exists=balanced_exists,
        model_ready=model_ready,
        dist_original=dist_original,
        dist_balanced=dist_balanced,
        metrics=None,
        prediction=None,
        last_review=None,
    )


# ---------- API: subir datasets ----------
@ia_bp.route("/upload_datasets", methods=["POST"])
def upload_datasets():
    try:
        train_file = request.files.get("train_file")
        test_file = request.files.get("test_file")

        if not train_file or not test_file:
            return jsonify({
                "status": "error",
                "message": "Debes subir ambos archivos: train y test."
            }), 400

        train_file.save(TRAIN_CSV)
        test_file.save(TEST_CSV)

        df_train = load_csv_safely(TRAIN_CSV)
        dist_original = get_label_distribution(df_train)

        return jsonify({
            "status": "success",
            "message": "Archivos train.csv y test.csv subidos correctamente.",
            "train_exists": True,
            "test_exists": True,
            "dist_original": dist_original
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error al subir archivos: {e}"
        }), 500


# ---------- API: balancear datos ----------
@ia_bp.route("/balance_data", methods=["POST"])
def balance_data():
    try:
        if not TRAIN_CSV.exists():
            return jsonify({
                "status": "error",
                "message": "Primero debes subir el dataset de entrenamiento (train.csv)."
            }), 400

        df_train = load_csv_safely(TRAIN_CSV)
        dist_original = get_label_distribution(df_train)

        generate_balanced_train()

        df_bal = load_csv_safely(BALANCED_TRAIN_CSV)
        dist_balanced = get_label_distribution(df_bal)

        return jsonify({
            "status": "success",
            "message": "Dataset balanceado generado (train_balanced.csv).",
            "balanced_exists": True,
            "dist_original": dist_original,
            "dist_balanced": dist_balanced
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error al balancear datos: {e}"
        }), 500


# ---------- API: entrenar modelo ----------
@ia_bp.route("/train_model", methods=["POST"])
def train_model_endpoint():
    try:
        metrics_text = train_model()
        return jsonify({
            "status": "success",
            "message": "Entrenamiento completado. Modelo guardado.",
            "model_ready": True,
            "metrics": metrics_text
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error durante el entrenamiento: {e}"
        }), 500


# ---------- API: predicción simple ----------
@ia_bp.route("/predict", methods=["POST"])
def predict_endpoint():
    try:
        data = request.get_json() or request.form
        review_text = data.get("review_text", "").strip()

        if not review_text:
            return jsonify({
                "status": "error",
                "message": "Escribe una reseña para poder predecir."
            }), 400

        pred = predict_text(review_text)

        return jsonify({
            "status": "success",
            "message": "Predicción realizada correctamente.",
            "prediction": int(pred)
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error al hacer la predicción: {e}"
        }), 500


# ---------- API: predicción batch (2 formatos) ----------
@ia_bp.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Acepta:

    1) Lista:
    [
      {"Pregunta": "...", "Respuesta": "..."},
      {"pregunta": "...", "respuesta": "..."}
    ]

    2) Objeto tipo survey:
    {
      "surveyId": "...",
      "responses": [
        {
          "responseId": "...",
          "items": [
            {"pregunta": "...", "respuesta": "..."},
            ...
          ]
        }
      ]
    }
    """
    try:
        data = request.get_json(silent=True)

        if data is None:
            return jsonify({
                "status": "error",
                "message": "JSON inválido o vacío."
            }), 400

        resultados = []

        def procesar_pareja(pregunta, respuesta):
            pregunta = (pregunta or "").strip()
            respuesta = (respuesta or "").strip()
            if not respuesta:
                return
            estrellas = predict_text(respuesta)
            resultados.append({
                "Pregunta": pregunta,
                "Respuesta": respuesta,
                "estrellas": int(estrellas)
            })

        # Formato 1: lista simple
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                pregunta = item.get("Pregunta") or item.get("pregunta") or ""
                respuesta = item.get("Respuesta") or item.get("respuesta") or ""
                procesar_pareja(pregunta, respuesta)

        # Formato 2: objeto survey
        elif isinstance(data, dict) and "responses" in data:
            for resp in data.get("responses", []):
                items = resp.get("items") or []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    pregunta = it.get("Pregunta") or it.get("pregunta") or ""
                    respuesta = it.get("Respuesta") or it.get("respuesta") or ""
                    procesar_pareja(pregunta, respuesta)

        else:
            return jsonify({
                "status": "error",
                "message": "Formato de entrada no soportado."
            }), 400

        return jsonify({
            "status": "success",
            "resultados": resultados
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error al procesar el batch: {e}"
        }), 500
