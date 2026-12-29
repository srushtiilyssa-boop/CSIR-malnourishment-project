#!/usr/bin/env python3
"""
ASHA Nutritional Risk Screening App
Two-page, light-themed interface designed for frontline ASHA workers.
Page 1: Screening mode & child measurements/photos
Page 2: Simple plain-language screening result
"""
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import torch.nn.functional as F

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

import gradio as gr

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
IMAGE_SIZE = 224
MAX_VIEWS = 5
IMG_EMBED_DIM = 256
TAB_EMBED_DIM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MULTIMODAL_THRESHOLD = 0.52
TABULAR_THRESHOLD = 0.50

MODE_TABULAR = "Values Only"
MODE_MULTIMODAL = "Values + Images"

TABULAR_FEATURES = ["age_months", "gender", "head_circumference_cm", "waist_circumference_cm"]
NUMERIC_FEATURES = ["age_months", "head_circumference_cm", "waist_circumference_cm"]
CATEGORICAL_FEATURES = ["gender"]


# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------
def build_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


# ---------------------------------------------------------------------
# Multimodal Model Definitions
# ---------------------------------------------------------------------
class ImageEncoderResNet(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.projection = nn.Linear(512, embed_dim)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.projection(x)


class TabularEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attn = nn.Linear(embed_dim, 1)

    def forward(self, embeddings, mask):
        scores = self.attn(embeddings).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        return (embeddings * weights).sum(dim=1)


class CrossAttentionMultimodal(nn.Module):
    def __init__(self, tab_input_dim):
        super().__init__()
        self.image_encoder = ImageEncoderResNet(IMG_EMBED_DIM)
        self.pool = AttentionPooling(IMG_EMBED_DIM)
        self.tabular_encoder = TabularEncoder(tab_input_dim, TAB_EMBED_DIM)
        self.img_proj = nn.Linear(IMG_EMBED_DIM, 128)
        self.tab_proj = nn.Linear(TAB_EMBED_DIM, 128)
        self.attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.fusion = nn.Sequential(
            nn.Linear(128 + TAB_EMBED_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, images, mask, tabular):
        B, V, C, H, W = images.shape
        flat = images.view(B * V, C, H, W)
        embeds = self.image_encoder(flat).view(B, V, -1)
        img_embed = self.pool(embeds, mask)
        tab_embed = self.tabular_encoder(tabular)
        q = self.img_proj(img_embed).unsqueeze(1)
        k = self.tab_proj(tab_embed).unsqueeze(1)
        attn_out, _ = self.attn(q, k, k)
        attn_out = self.norm(attn_out.squeeze(1))
        combined = torch.cat([attn_out, tab_embed], dim=1)
        return self.fusion(combined)


# ---------------------------------------------------------------------
# Load Models
# ---------------------------------------------------------------------
def load_models():
    train_df = pd.read_csv(Path("data/splits/train.csv"))

    preprocessor = build_preprocessor()
    X_train_tab = preprocessor.fit_transform(train_df[TABULAR_FEATURES])
    y_train = train_df["undernutrition_risk"].values
    tab_input_dim = X_train_tab.shape[1]

    tabular_clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    tabular_clf.fit(X_train_tab, y_train)

    mm_model = CrossAttentionMultimodal(tab_input_dim).to(DEVICE)
    checkpoint = torch.load("checkpoints/best_cross_attention_model.pt", map_location=DEVICE)
    mm_model.load_state_dict(checkpoint["model_state_dict"])
    mm_model.eval()

    return mm_model, tabular_clf, preprocessor


mm_model, tabular_clf, preprocessor = load_models()
print(f"[ASHA Demo] Ready | Device: {DEVICE}")


# ---------------------------------------------------------------------
# Image Transformation & Inference
# ---------------------------------------------------------------------
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_image(img_input):
    if isinstance(img_input, str):
        img = Image.open(img_input).convert("RGB")
    else:
        img = Image.fromarray(img_input.astype("uint8"), "RGB")
    return eval_transform(img)


def preprocess_images(image_list):
    images = [load_image(img) for img in image_list]
    while len(images) < MAX_VIEWS:
        images.append(torch.zeros_like(images[0]))
    image_tensor = torch.stack(images, dim=0).unsqueeze(0)
    mask = torch.zeros(MAX_VIEWS, dtype=torch.float32)
    mask[:len(image_list)] = 1.0
    mask = mask.unsqueeze(0)
    return image_tensor.to(DEVICE), mask.to(DEVICE)


def toggle_image_panel(mode):
    return gr.update(visible=(mode == MODE_MULTIMODAL))


def format_result_card(title, badge, card_class, message):
    return f"""
    <div class="result-card {card_class}">
        <div class="result-badge">{badge}</div>
        <h2>{title}</h2>
        <p>{message}</p>
    </div>
    """


def predict_and_navigate(
    mode, gender, age_years, head_circ_cm, waist_circ_cm,
    img1, img2, img3, img4, img5
):
    if age_years is None or head_circ_cm is None or waist_circ_cm is None:
        html = format_result_card(
            title="Measurements Needed",
            badge="Incomplete Details",
            card_class="card-warn",
            message="Please go back and enter the child's age, head circumference, and waist circumference before screening."
        )
        return html, gr.Tabs(selected="results_page")

    age_months = float(age_years) * 12.0
    gender_code = "f" if str(gender).strip().lower().startswith("f") else "m"

    tabular_input = pd.DataFrame([{
        "age_months": age_months,
        "gender": gender_code,
        "head_circumference_cm": float(head_circ_cm),
        "waist_circumference_cm": float(waist_circ_cm),
    }])
    tabular_processed = preprocessor.transform(tabular_input).astype(np.float32)

    if mode == MODE_TABULAR:
        prob = float(tabular_clf.predict_proba(tabular_processed)[0, 1])
        threshold = TABULAR_THRESHOLD
    else:
        image_list = [img for img in [img1, img2, img3, img4, img5] if img is not None]
        if len(image_list) == 0:
            html = format_result_card(
                title="Photo Needed",
                badge="Missing Photo",
                card_class="card-warn",
                message="Please go back and upload at least one child photo, or choose 'Values Only' if photos are not available."
            )
            return html, gr.Tabs(selected="results_page")

        image_tensor, mask = preprocess_images(image_list)
        tabular_tensor = torch.tensor(tabular_processed).to(DEVICE)
        with torch.no_grad():
            logits = mm_model(image_tensor, mask, tabular_tensor)
            prob = float(torch.sigmoid(logits).item())
        threshold = MULTIMODAL_THRESHOLD

    risk_pct = round(prob * 100)

    if prob >= max(threshold + 0.15, 0.65):
        html = format_result_card(
            title="Immediate Care Recommended",
            badge=f"High Risk ({risk_pct}%)",
            card_class="card-high",
            message=(
                f"This child shows a high risk of undernutrition (estimated risk: {risk_pct}%). "
                "Please refer the child for immediate medical and nutritional care at the nearest health center or Anganwadi nutrition unit."
            )
        )
    elif prob >= threshold:
        html = format_result_card(
            title="Care & Follow-Up Needed",
            badge=f"Moderate Risk ({risk_pct}%)",
            card_class="card-warn",
            message=(
                f"This child shows signs of possible nutritional risk (estimated risk: {risk_pct}%). "
                "Please arrange a follow-up checkup with a health worker, guide the family on supplementary nutrition, and monitor growth closely."
            )
        )
    else:
        html = format_result_card(
            title="Low Risk — Routine Monitoring",
            badge=f"Low Risk ({risk_pct}%)",
            card_class="card-low",
            message=(
                f"This child appears to be at low risk of undernutrition (estimated risk: {risk_pct}%). "
                "No immediate care is flagged right now—please continue regular monthly growth monitoring and routine nutrition advice."
            )
        )

    return html, gr.Tabs(selected="results_page")


def go_to_inputs():
    return gr.Tabs(selected="inputs_page")


# ---------------------------------------------------------------------
# Light, Smooth Two-Page Interface
# ---------------------------------------------------------------------
APP_CSS = """
:root {
    --ink: #1e3a3a;
    --muted: #5c7676;
    --accent: #2a9d8f;
    --accent-soft: #e6f5f3;
    --bg: #f4f9f8;
    --card: #ffffff;
    --border: #dcebe8;
}
body, .gradio-container {
    background: var(--bg) !important;
    color: var(--ink) !important;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 18px 32px 32px !important;
}
.hero {
    padding: 24px 28px;
    border-radius: 18px;
    background: linear-gradient(135deg, #e0f2ef 0%, #f0f9f7 100%);
    border: 1px solid #cce6e1;
    margin-bottom: 16px;
}
.hero h1 {
    margin: 0 0 6px;
    font-size: 1.85rem;
    color: #164a47;
    font-weight: 700;
}
.hero p {
    margin: 0;
    color: #426b68;
    font-size: 1rem;
}
.panel {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 20px 22px !important;
    box-shadow: 0 4px 18px rgba(30, 58, 58, 0.04) !important;
}
.panel h3 {
    margin: 0 0 12px !important;
    color: #1b5c58 !important;
    font-size: 1.08rem !important;
}
.soft-note {
    color: var(--muted);
    font-size: 0.9rem;
    margin: -4px 0 12px;
}
.primary-btn {
    background: linear-gradient(135deg, #2a9d8f, #21867a) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    min-height: 48px !important;
    margin-top: 8px !important;
    box-shadow: 0 6px 16px rgba(42, 157, 143, 0.22) !important;
}
.secondary-btn {
    background: #eef6f5 !important;
    color: #1b5c58 !important;
    border: 1px solid #cde3df !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    min-height: 44px !important;
}
.result-card {
    padding: 28px 30px;
    border-radius: 18px;
    border: 1px solid transparent;
    box-shadow: 0 6px 22px rgba(30, 58, 58, 0.05);
    margin-bottom: 14px;
}
.result-card h2 {
    margin: 10px 0 10px;
    font-size: 1.5rem;
}
.result-card p {
    margin: 0;
    font-size: 1.06rem;
    line-height: 1.65;
}
.result-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.88rem;
    font-weight: 700;
}
.card-low {
    background: #edf9f3;
    border-color: #bfe8d2;
    color: #18573a;
}
.card-low .result-badge {
    background: #d2f1e1;
    color: #134a30;
}
.card-warn {
    background: #fff8eb;
    border-color: #f6dcab;
    color: #6b460c;
}
.card-warn .result-badge {
    background: #fde9c2;
    color: #5c3b08;
}
.card-high {
    background: #fff1f0;
    border-color: #f7c5c0;
    color: #7a211b;
}
.card-high .result-badge {
    background: #fcd8d4;
    color: #6b1a14;
}
footer { display: none !important; }
"""

with gr.Blocks(title="ASHA Child Nutrition Screening") as demo:
    gr.Markdown("""
    <div class="hero">
        <h1>Child Nutrition Screening</h1>
        <p>Simple two-step screening support for ASHA workers.</p>
    </div>
    """)

    with gr.Tabs(selected="inputs_page") as tabs:
        # -------------------------------------------------------------
        # PAGE 1: Data Inputs
        # -------------------------------------------------------------
        with gr.Tab("1. Enter Details", id="inputs_page"):
            with gr.Column(elem_classes="panel"):
                gr.Markdown("### Choose Screening Option")
                mode_selector = gr.Radio(
                    choices=[MODE_TABULAR, MODE_MULTIMODAL],
                    value=MODE_MULTIMODAL,
                    show_label=False
                )

            with gr.Row():
                with gr.Column(elem_classes="panel", scale=1):
                    gr.Markdown("### Child Measurements")
                    gender = gr.Radio(choices=["Female", "Male"], label="Gender", value="Female")
                    age_years = gr.Number(label="Age (years)", value=7.0, precision=1)
                    head_circ = gr.Number(label="Head Circumference (cm)", value=48.0, precision=1)
                    waist_circ = gr.Number(label="Waist Circumference (cm)", value=44.0, precision=1)

                with gr.Column(elem_classes="panel", scale=2, visible=True) as image_panel:
                    gr.Markdown("### Child Photos")
                    gr.Markdown(
                        "Upload 1 to 5 clear photos of the child.",
                        elem_classes="soft-note"
                    )
                    with gr.Row():
                        img1 = gr.Image(label="Photo 1", type="numpy")
                        img2 = gr.Image(label="Photo 2", type="numpy")
                        img3 = gr.Image(label="Photo 3", type="numpy")
                    with gr.Row():
                        img4 = gr.Image(label="Photo 4", type="numpy")
                        img5 = gr.Image(label="Photo 5", type="numpy")

            submit_btn = gr.Button(
                "Check Screening Result ->",
                elem_classes="primary-btn",
                variant="primary"
            )

        # -------------------------------------------------------------
        # PAGE 2: Screening Result
        # -------------------------------------------------------------
        with gr.Tab("2. Screening Result", id="results_page"):
            result_display = gr.HTML(
                format_result_card(
                    title="Ready for Screening",
                    badge="Waiting for Details",
                    card_class="card-low",
                    message="Enter the child's measurements on Page 1 and click 'Check Screening Result' to view care guidance."
                )
            )
            back_btn = gr.Button("<- Screen Another Child", elem_classes="secondary-btn")

    # Event bindings
    mode_selector.change(
        fn=toggle_image_panel,
        inputs=[mode_selector],
        outputs=[image_panel]
    )

    submit_btn.click(
        fn=predict_and_navigate,
        inputs=[
            mode_selector, gender, age_years, head_circ, waist_circ,
            img1, img2, img3, img4, img5
        ],
        outputs=[result_display, tabs]
    )

    back_btn.click(
        fn=go_to_inputs,
        inputs=[],
        outputs=[tabs]
    )

if __name__ == "__main__":
    demo.launch(
        share=False,
        theme=gr.themes.Soft(primary_hue="teal", secondary_hue="emerald"),
        css=APP_CSS
    )
