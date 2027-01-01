import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from tensorflow.keras.models import load_model

MODEL_PATH = Path(__file__).with_name("modelo_emociones.h5")
IMG_SIZE = (64, 64)
VIEW_SIZE = (640, 480)

# Mismo orden que las carpetas de Data (alfabético)
EMOTIONS = {
    "angry": "#ff4444",
    "fear": "#ff8844",
    "happy": "#44ff44",
    "sad": "#4444ff",
    "surprise": "#ffff44",
}
LABELS = list(EMOTIONS)

BG, PANEL, WHITE = "#1e1e2e", "#2e2e3e", "#ffffff"


class EmotionDetectorApp:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.camera = None
        self.bars = {}
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        root.title("Detector de emociones")
        root.geometry("1200x700")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.build_ui()
        if MODEL_PATH.exists():
            self.set_model(MODEL_PATH)

    def build_ui(self):
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        tk.Label(main, text="DETECTOR DE EMOCIONES", font=("Arial", 24, "bold"),
                 bg=BG, fg="#00ff88").pack(pady=(0, 20))

        # Los controles se empaquetan antes para que no queden fuera de la ventana
        controls = tk.Frame(main, bg=BG)
        controls.pack(side=tk.BOTTOM, fill=tk.X, pady=(20, 0))

        self.btn_start = self.button(controls, "INICIAR CÁMARA", self.start_camera, "#00ff88")
        self.btn_stop = self.button(controls, "DETENER", self.stop_camera, "#ff4444")
        self.btn_image = self.button(controls, "CARGAR IMAGEN", self.load_image, "#4488ff")
        self.button(controls, "CARGAR MODELO", self.choose_model, "#ff88ff")
        self.btn_stop.config(state=tk.DISABLED)

        stats = self.panel(main, "Análisis de emociones")
        stats.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        video = self.panel(main, "Cámara en vivo")
        video.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        self.video_label = tk.Label(video, bg="#000000")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        for name, color in EMOTIONS.items():
            self.add_bar(stats, name, color)

        self.status = tk.Label(stats, text="Modelo no cargado", bg=PANEL, fg="#ffaa00")
        self.status.pack(side=tk.BOTTOM, pady=10)

    def panel(self, parent, title):
        frame = tk.Frame(parent, bg=PANEL, relief=tk.RAISED, bd=2)
        tk.Label(frame, text=title, font=("Arial", 14, "bold"),
                 bg=PANEL, fg=WHITE).pack(padx=15, pady=10)
        return frame

    def button(self, parent, text, command, color):
        btn = tk.Button(parent, text=text, command=command, bg=color,
                        font=("Arial", 12, "bold"), bd=3, width=15, height=2)
        btn.pack(side=tk.LEFT, padx=10)
        return btn

    def add_bar(self, parent, name, color):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill=tk.X, padx=15, pady=8)
        font = ("Arial", 10, "bold")

        tk.Label(row, text=name.upper(), font=font, width=10, anchor="w",
                 bg=PANEL, fg=WHITE).pack(side=tk.LEFT)
        track = tk.Frame(row, bg=BG, width=150, height=22)
        track.pack(side=tk.LEFT)
        fill = tk.Frame(track, bg=color)
        percent = tk.Label(row, text="0.0%", font=font, width=7, anchor="e",
                           bg=PANEL, fg=WHITE)
        percent.pack(side=tk.LEFT)
        self.bars[name] = (fill, percent)

    def set_model(self, path):
        try:
            model = load_model(path)
            if model.output_shape[-1] != len(LABELS):
                raise ValueError(f"El modelo debe tener {len(LABELS)} clases.")
        except Exception as error:
            self.status.config(text="Error al cargar el modelo", fg="#ff4444")
            messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{error}")
            return False

        self.model = model
        self.status.config(text="Modelo cargado", fg="#00ff88")
        return True

    def choose_model(self):
        path = filedialog.askopenfilename(
            title="Seleccionar modelo",
            filetypes=[("Modelos H5", "*.h5"), ("Todos los archivos", "*.*")],
        )
        if path and self.set_model(path):
            messagebox.showinfo("Modelo", "Modelo cargado correctamente")

    def has_model(self):
        if self.model is None:
            messagebox.showwarning("Aviso", "Primero carga un modelo")
        return self.model is not None

    def analyze(self, image):
        """Detecta los rostros de una imagen RGB y los anota sobre ella."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        for x, y, w, h in faces:
            face = cv2.resize(image[y:y + h, x:x + w], IMG_SIZE)
            batch = face[np.newaxis].astype("float32") / 255.0
            scores = self.model.predict(batch, verbose=0)[0]
            self.update_bars(scores)

            best = int(np.argmax(scores))
            text = f"{LABELS[best].upper()} {scores[best]:.1%}"
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

        return len(faces)

    def update_bars(self, scores):
        for name, score in zip(LABELS, scores):
            fill, percent = self.bars[name]
            fill.place(x=0, y=0, relwidth=float(score), relheight=1)
            percent.config(text=f"{score:.1%}")

    def show(self, image):
        picture = Image.fromarray(image)
        picture.thumbnail(VIEW_SIZE)
        photo = ImageTk.PhotoImage(picture)
        self.video_label.config(image=photo)
        self.video_label.image = photo  # evita que se libere la imagen

    def start_camera(self):
        if not self.has_model():
            return

        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror("Error", "No se pudo acceder a la cámara")
            return

        self.camera = camera
        self.toggle_buttons(running=True)
        self.next_frame()

    def next_frame(self):
        # Se usa after() porque Tkinter no admite cambios desde otros hilos
        if self.camera is None:
            return

        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            return

        image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        self.analyze(image)
        self.show(image)
        self.root.after(10, self.next_frame)

    def stop_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.toggle_buttons(running=False)

    def toggle_buttons(self, running):
        self.btn_start.config(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_image.config(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_stop.config(state=tk.NORMAL if running else tk.DISABLED)

    def load_image(self):
        if not self.has_model():
            return

        path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png"), ("Todos los archivos", "*.*")],
        )
        if not path:
            return

        try:
            # PIL admite rutas con tildes, cv2.imread en Windows no
            with Image.open(path) as source:
                image = np.array(ImageOps.exif_transpose(source).convert("RGB"))

            if self.analyze(image):
                self.show(image)
            else:
                messagebox.showwarning("Aviso", "No se detectaron rostros en la imagen")
        except Exception as error:
            messagebox.showerror("Error", f"No se pudo procesar la imagen:\n{error}")

    def close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    EmotionDetectorApp(window)
    window.mainloop()