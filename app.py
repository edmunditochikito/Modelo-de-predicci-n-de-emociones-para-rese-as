from flask import Flask
from routes.IAmodel import ia_bp

def create_app():
    app = Flask(__name__)
    app.secret_key = "cambia-esta-clave"

    # Registrar blueprint principal
    app.register_blueprint(ia_bp)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
