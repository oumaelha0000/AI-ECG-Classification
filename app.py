"""Interface Gradio. Lancement : python app.py"""
import html

import gradio as gr

from cardio_ai.config import CLASS_LABELS
from cardio_ai.inference import ECGClassifier

classifier = ECGClassifier()  # échoue tout de suite si le modèle manque

THEME = gr.themes.Soft(primary_hue="cyan", secondary_hue="slate", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Poppins"), "sans-serif"])
CSS = """
#header {text-align: center;}
#header h1 {color: #0e7490; font-size: 2.2rem;}
.verdict {padding: 14px 18px; border-radius: 10px; color: #fff; font-size: 1.1rem;}
.verdict.normal {background: #15803d;}
.verdict.anormal {background: #b91c1c;}
.verdict.incertain {background: #b45309;}
.footer {text-align: center; font-size: 0.85rem; color: #64748b;}
"""
UNCERTAIN_BELOW = 0.60


def verdict(prediction):
    confidence = prediction.probabilities[prediction.label]
    if prediction.warning:
        return ('<div class="verdict incertain"><b>Pas de verdict</b><br>'
                f"{html.escape(prediction.warning)} Les scores ne sont pas fiables.</div>")
    if confidence < UNCERTAIN_BELOW:
        style, text = "incertain", "Résultat incertain : avis médical nécessaire"
    else:
        style = "normal" if prediction.label == "Normal" else "anormal"
        text = CLASS_LABELS[prediction.label]
    return f'<div class="verdict {style}"><b>{text}</b> (score {confidence:.0%})</div>'


def analyze(image):
    if image is None:
        raise gr.Error("Ajoutez d'abord une image ECG.")
    try:
        prediction = classifier.predict(image)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    scores = {CLASS_LABELS[c]: p for c, p in prediction.probabilities.items()}
    return verdict(prediction), scores, prediction.heatmap, prediction.trace


with gr.Blocks(title="Cardio-AI") as demo:
    gr.HTML('<div id="header"><h1>🫀 Cardio-AI</h1>'
            "<p>Classification d'images ECG par Deep Learning</p></div>")
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Image ECG", type="numpy", height=360)
            button = gr.Button("Lancer l'analyse", variant="primary", size="lg")
        with gr.Column():
            result = gr.HTML()
            with gr.Tabs():
                with gr.TabItem("Scores"):
                    scores = gr.Label(num_top_classes=4, label="Scores du modèle")
                with gr.TabItem("Explication (Grad-CAM)"):
                    heatmap = gr.Image(label="Zones qui ont influencé le résultat")
                with gr.TabItem("Entrée du modèle"):
                    trace = gr.Image(label="Tracé extrait, sans grille ni en-tête")
    gr.HTML('<div class="footer">Nada Assofi, Abderrahmane Hassani, Oumaima El Habti, '
            "Aymane El Badry. Encadrement : Pr Ichrak Benamri (FSBM, 2025/2026)<br>"
            "⚠️ Prototype académique, non validé cliniquement. "
            "Ne pas utiliser pour un diagnostic : un infarctus peut être manqué.</div>")
    button.click(analyze, image, [result, scores, heatmap, trace])


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
