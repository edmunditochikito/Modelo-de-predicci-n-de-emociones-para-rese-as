// main.js
const Toast = Swal.mixin({
  toast: true,
  position: "top-end",
  showConfirmButton: false,
  timer: 3000,
  timerProgressBar: true,
  didOpen: (toast) => {
    toast.onmouseenter = Swal.stopTimer;
    toast.onmouseleave = Swal.resumeTimer;
  }
});

function toastMessage(type, message) {
  Toast.fire({
    icon: type,
    title: message
  });
}

function showLoader(title = "Procesando...", text = "Por favor espera") {
  Swal.fire({
    title: title,
    html: text,
    allowOutsideClick: false,
    allowEscapeKey: false,
    didOpen: () => {
      Swal.showLoading();
    }
  });
}

function closeLoader() {
  Swal.close();
}

document.addEventListener("DOMContentLoaded", () => {
  const formUpload = document.querySelector("#formUpload");
  const formBalanceData = document.querySelector("#formBalanceData");
  const formTrainModel = document.querySelector("#formTrainModel");
  const formPredict = document.querySelector("#formPredict");

  const badgeTrain = document.querySelector("#badgeTrain");
  const badgeTest = document.querySelector("#badgeTest");
  const distOriginalPre = document.querySelector("#distOriginal");
  const distBalancedPre = document.querySelector("#distBalanced");
  const metricsPre = document.querySelector("#metricsPre");
  const reviewText = document.querySelector("#reviewText");
  const predictionResult = document.querySelector("#predictionResult");
  const btnBalanceData = document.querySelector("#btnBalanceData");
  const btnTrainModel = document.querySelector("#btnTrainModel");
  const btnPredict = document.querySelector("#btnPredict");

  // ---------- 0) Cargar estado inicial ----------
  async function loadStatus() {
    try {
      const response = await axios.get("/status");
      const data = response.data;

      // Badges de train / test
      if (badgeTrain) {
        if (data.train_exists) {
          badgeTrain.classList.remove("bg-secondary");
          badgeTrain.classList.add("bg-success");
          badgeTrain.textContent = "Train: OK";
        } else {
          badgeTrain.classList.remove("bg-success");
          badgeTrain.classList.add("bg-secondary");
          badgeTrain.textContent = "Train: No encontrado";
        }
      }

      if (badgeTest) {
        if (data.test_exists) {
          badgeTest.classList.remove("bg-secondary");
          badgeTest.classList.add("bg-success");
          badgeTest.textContent = "Test: OK";
        } else {
          badgeTest.classList.remove("bg-success");
          badgeTest.classList.add("bg-secondary");
          badgeTest.textContent = "Test: No encontrado";
        }
      }

      // Distribuciones
      if (distOriginalPre) {
        distOriginalPre.textContent = data.dist_original || "N/A";
      }
      if (distBalancedPre) {
        distBalancedPre.textContent = data.dist_balanced || "N/A";
      }

      // Botones según estado
      if (btnBalanceData) {
        btnBalanceData.disabled = !data.train_exists;
      }
      if (btnTrainModel) {
        btnTrainModel.disabled = !(data.balanced_exists && data.test_exists);
      }
      if (btnPredict) {
        btnPredict.disabled = !data.model_ready;
      }

    } catch (error) {
      console.error("Error cargando estado inicial:", error);
      toastMessage("error", "No se pudo cargar el estado inicial");
    }
  }

  loadStatus();

  // ---------- 1) Subir datasets ----------
  if (formUpload) {
    formUpload.addEventListener("submit", async (e) => {
      e.preventDefault();

      const formData = new FormData(formUpload);

      try {
        showLoader("Subiendo archivos...", "Cargando train.csv y test.csv");

        const response = await axios.post("/upload_datasets", formData, {
          headers: { "Content-Type": "multipart/form-data" }
        });

        closeLoader();
        const data = response.data;
        toastMessage(data.status, data.message);

        if (data.status === "success") {
          if (badgeTrain) {
            badgeTrain.classList.remove("bg-secondary");
            badgeTrain.classList.add("bg-success");
            badgeTrain.textContent = "Train: OK";
          }
          if (badgeTest) {
            badgeTest.classList.remove("bg-secondary");
            badgeTest.classList.add("bg-success");
            badgeTest.textContent = "Test: OK";
          }
          if (distOriginalPre && data.dist_original) {
            distOriginalPre.textContent = data.dist_original;
          }
          if (btnBalanceData) {
            btnBalanceData.disabled = false;
          }
        }

      } catch (error) {
        closeLoader();
        console.error(error);
        toastMessage("error", "Ocurrió un error inesperado al subir los datasets");
      }
    });
  }

  // ---------- 2) Balanceo ----------
  if (formBalanceData && btnBalanceData) {
    formBalanceData.addEventListener("submit", async (e) => {
      e.preventDefault();

      try {
        showLoader("Balanceando datos...", "Esto puede tardar unos segundos");

        const response = await axios.post("/balance_data");
        closeLoader();

        const data = response.data;
        toastMessage(data.status, data.message);

        if (data.status === "success") {
          if (distOriginalPre && data.dist_original) {
            distOriginalPre.textContent = data.dist_original;
          }
          if (distBalancedPre && data.dist_balanced) {
            distBalancedPre.textContent = data.dist_balanced;
          }
          if (btnTrainModel) {
            btnTrainModel.disabled = false;
          }
        }

      } catch (error) {
        closeLoader();
        console.error(error);
        toastMessage("error", "Ocurrió un error inesperado al balancear los datos");
      }
    });
  }

  // ---------- 3) Entrenamiento ----------
  if (formTrainModel && btnTrainModel) {
    formTrainModel.addEventListener("submit", async (e) => {
      e.preventDefault();

      try {
        showLoader("Entrenando modelo...", "Generando modelo de reseñas");

        const response = await axios.post("/train_model");
        closeLoader();

        const data = response.data;
        toastMessage(data.status, data.message);

        if (data.status === "success") {
          if (metricsPre && data.metrics) {
            metricsPre.textContent = data.metrics;
          }
          if (btnPredict) {
            btnPredict.disabled = false;
          }
        }

      } catch (error) {
        closeLoader();
        console.error(error);
        toastMessage("error", "Ocurrió un error inesperado durante el entrenamiento");
      }
    });
  }

  // ---------- 4) Predicción ----------
  if (formPredict && reviewText && predictionResult) {
    formPredict.addEventListener("submit", async (e) => {
      e.preventDefault();

      const text = reviewText.value.trim();
      if (!text) {
        toastMessage("warning", "Escribe una reseña para poder predecir");
        return;
      }

      try {
        showLoader("Calculando predicción...", "Analizando reseña");

        const response = await axios.post("/predict", {
          review_text: text
        });

        closeLoader();

        const data = response.data;
        toastMessage(data.status, data.message);

        if (data.status === "success" && typeof data.prediction !== "undefined") {
          predictionResult.textContent = `Predicción: ${data.prediction} ⭐`;
        }

      } catch (error) {
        closeLoader();
        console.error(error);
        toastMessage("error", "Ocurrió un error inesperado al predecir");
      }
    });
  }
});
