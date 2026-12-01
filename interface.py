import gradio as gr
import tensorflow as tf
import cv2
import numpy as np

# --- 1. CHARGEMENT MODÈLE & FONCTIONS (Même qu'avant) ---
try:
    model = tf.keras.models.load_model("modele_ecg_complet.h5")
except:
    print("⚠️ Modèle non trouvé, assure-toi que le fichier .h5 est là.")

class_names = ["AHB", "HMI", "MI", "Normal"]

def predict_ecg(image):
    if image is None: return None, None
    
    # Preprocessing
    if len(image.shape) == 3: gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else: gray = image
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    resized = cv2.resize(thresh, (224, 224))
    img_final = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    img_batch = np.expand_dims(img_final, axis=0)
    
    # Prediction
    predictions = model.predict(img_batch)
    scores = tf.nn.softmax(predictions[0])
    results = {class_names[i]: float(scores[i]) for i in range(len(class_names))}
    
    return img_final, results

# --- 2. CONFIGURATION DU DESIGN (THEME) ---
# On crée un thème personnalisé basé sur "Soft"
theme = gr.themes.Soft(
    primary_hue="cyan",        # Couleur principale (Boutons, Barres)
    secondary_hue="slate",     # Couleur secondaire (Arrière-plan gris bleuté)
    neutral_hue="slate",       # Couleur du texte
    font=[gr.themes.GoogleFont("Poppins"), "sans-serif"] # Police moderne
).set(
    button_primary_background_fill="*primary_500",
    button_primary_background_fill_hover="*primary_600",
    block_shadow="0 4px 6px -1px rgba(0,0,0,0.1)", # Ombre douce pour les blocs
    block_title_text_weight="700"
)

# CSS pour personnaliser encore plus (Centrer le titre, etc.)
custom_css = """
.container {max-width: 1200px; margin: auto; padding-top: 20px;}
#header {text-align: center; margin-bottom: 20px;}
#header h1 {color: #0e7490; font-size: 2.5rem;} /* Couleur Cyan foncé */
#header p {font-size: 1.1rem; color: #64748b;}
.footer {text-align: center; margin-top: 40px; font-size: 0.8rem; color: #94a3b8;}
"""

# --- 3. INTERFACE ---
with gr.Blocks(theme=theme, css=custom_css, title="ECG AI Doctor") as demo:
    
    # HEADER (HTML)
    with gr.Column(elem_id="header"):
        gr.HTML("""
            <h1>🫀 Cardio-AI Assistant</h1>
            <p>Système intelligent de détection des anomalies cardiaques par Deep Learning</p>
        """)

    with gr.Row():
        # COLONNE GAUCHE : INPUT
        with gr.Column(scale=1):
            gr.Markdown("### 1. Télécharger l'ECG")
            input_image = gr.Image(
                label="Image ECG (Scannée ou Photo)", 
                type="numpy", 
                height=300
            )
            # Bouton large et coloré
            predict_btn = gr.Button("Lancer l'Analyse ⚡", variant="primary", size="lg")

        # COLONNE DROITE : OUTPUTS
        with gr.Column(scale=1):
            gr.Markdown("### 2. Analyse & Résultats")
            
            # On met l'image traitée et le résultat dans des onglets (Tabs) pour gagner de la place
            with gr.Tabs():
                with gr.TabItem("📊 Résultat Diagnostic"):
                    output_label = gr.Label(num_top_classes=4, label="Probabilités")
                
                with gr.TabItem("👁️ Vision IA (Nettoyée)"):
                    output_clean = gr.Image(label="Image après prétraitement", height=250)

    # FOOTER
    gr.HTML("""
        <div class="footer">
            <p>Développé par <b>Oumaima EL Habti</b> - Master Data Science & AI (2026)</p>
            <p>⚠️ Ce système est une aide au diagnostic et ne remplace pas un avis médical.</p>
        </div>
    """)

    # INTERACTION
    predict_btn.click(
        fn=predict_ecg, 
        inputs=input_image, 
        outputs=[output_clean, output_label]
    )

# Lancement
demo.launch()