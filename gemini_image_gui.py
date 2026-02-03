# Gemini Image Generator GUI
#
# Requirements:
#   - Python 3.11+
#   - google-generativeai
#   - python-dotenv
#   - pillow
#
# Install dependencies:
#   pip install --upgrade google-generativeai python-dotenv pillow
#
# Create a .env file in this folder with:
#   GEMINI_API_KEY=your_api_key_here
#
# Run:
#   python gemini_image_gui.py

import io
import os
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dotenv import load_dotenv
from PIL import Image, ImageTk
import google.generativeai as genai

# -----------------------------
# Configuration
# -----------------------------
# Preview 모델은 더 이상 generateContent에서 지원되지 않는 경우가 있어
# 정식 모델 이름으로 변경합니다.
MODEL_NAME = "gemini-2.5-flash-image"
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg"}
OUTPUT_DIR = Path("output")

# -----------------------------
# Helpers
# -----------------------------

def load_api_key() -> str | None:
    """Load GEMINI_API_KEY from .env/environment."""
    load_dotenv()  # Reads .env if present
    return os.getenv("GEMINI_API_KEY")


def load_images(paths: tuple[str, ...]) -> list[Image.Image]:
    """Load images from file paths using Pillow."""
    images: list[Image.Image] = []
    for p in paths:
        ext = Path(p).suffix.lower()
        if ext not in SUPPORTED_EXTS:
            raise ValueError(f"Unsupported image format: {p}")
        try:
            img = Image.open(p)
            img.load()  # Force load to validate
            images.append(img)
        except Exception as e:
            raise ValueError(f"Invalid image file: {p} ({e})") from e
    return images


def save_generated_images(parts) -> list[Path]:
    """Save any image parts from the model response."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    idx = 0
    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "mime_type", "").startswith("image/"):
            img_bytes = inline.data
            ext = inline.mime_type.split("/")[-1]
            filename = f"gen_{ts}_{idx}.{ext}"
            out_path = OUTPUT_DIR / filename
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            saved.append(out_path)
            idx += 1
    return saved


def format_error_message(err: Exception, model_name: str) -> str:
    """Format a user-friendly error message."""
    msg = str(err)
    low = msg.lower()
    if "429" in msg or "resource_exhausted" in low or "quota" in low:
        return (
            "Quota exceeded or rate-limited by the Gemini API.\n"
            "Please wait and try again, or check your billing/plan limits.\n"
            f"Model: {model_name}"
        )
    return f"{msg}\nModel: {model_name}"

# -----------------------------
# GUI App
# -----------------------------

class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Gemini 이미지 생성기")

        self.selected_paths: tuple[str, ...] = ()
        self.preview_images: list[ImageTk.PhotoImage] = []

        # Title
        tk.Label(root, text="Gemini 이미지 생성기", font=("Segoe UI", 14, "bold")).pack(pady=8)

        # Image selection frame
        frm_images = tk.LabelFrame(root, text="이미지 선택 (선택사항)")
        frm_images.pack(fill="x", padx=8, pady=6)

        self.btn_load = tk.Button(frm_images, text="이미지 파일 선택", command=self.on_load_images)
        self.btn_load.pack(anchor="w", padx=6, pady=6)

        self.lbl_selected = tk.Label(frm_images, text="선택된 이미지: 0개")
        self.lbl_selected.pack(anchor="w", padx=6, pady=2)

        # Preview frame (thumbnails)
        self.preview_frame = tk.Frame(frm_images)
        self.preview_frame.pack(fill="x", padx=6, pady=6)

        # Prompt label + text box
        frm_prompt = tk.LabelFrame(root, text="텍스트 프롬프트 (필수)")
        frm_prompt.pack(fill="x", padx=8, pady=6)
        tk.Label(frm_prompt, text="생성하고 싶은 이미지에 대한 설명을 입력하세요.").pack(anchor="w", padx=6, pady=2)
        self.txt_prompt = tk.Text(frm_prompt, height=6, width=70)
        self.txt_prompt.pack(padx=6, pady=6)

        # Generate button
        frm_actions = tk.Frame(root)
        frm_actions.pack(pady=6)
        self.btn_generate = tk.Button(frm_actions, text="이미지 생성", command=self.on_generate)
        self.btn_generate.pack(side="left", padx=4)
        self.btn_reset = tk.Button(frm_actions, text="초기화", command=self.on_reset)
        self.btn_reset.pack(side="left", padx=4)

        # Progress bar
        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.progress.pack(fill="x", padx=8, pady=6)

        # Status label
        self.status_var = tk.StringVar(value="Ready")
        self.lbl_status = tk.Label(root, textvariable=self.status_var)
        self.lbl_status.pack(pady=6)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def on_load_images(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg")],
        )
        if paths:
            self.selected_paths = paths
            self.lbl_selected.config(text=f"선택된 이미지: {len(paths)}개")
            self.render_previews()
            self.set_status(f"Loaded {len(paths)} image(s)")

    def render_previews(self) -> None:
        # Clear previous previews
        for child in self.preview_frame.winfo_children():
            child.destroy()
        self.preview_images.clear()

        if not self.selected_paths:
            return

        # Show thumbnails horizontally, rotate 270 degrees left (CCW) = 90 degrees right
        max_size = (96, 96)
        columns = 4
        for idx, p in enumerate(self.selected_paths):
            try:
                img = Image.open(p)
                img = img.transpose(Image.Transpose.ROTATE_270)
                img.thumbnail(max_size)
                tk_img = ImageTk.PhotoImage(img)
                self.preview_images.append(tk_img)
                lbl = tk.Label(self.preview_frame, image=tk_img)
                row = idx // columns
                col = idx % columns
                lbl.grid(row=row, column=col, padx=4, pady=4, sticky="w")
            except Exception:
                # Skip invalid images; error handled later on generate
                continue

    def on_generate(self) -> None:
        prompt = self.txt_prompt.get("1.0", "end").strip()
        if not prompt:
            messagebox.showwarning("Missing Prompt", "Please enter a prompt before generating.")
            return

        # Disable buttons during generation
        self.btn_generate.config(state="disabled")
        self.btn_load.config(state="disabled")
        self.btn_reset.config(state="disabled")
        self.set_status(f"Generating... (model: {MODEL_NAME})")
        self.progress.start(10)

        # Run generation in background thread
        thread = threading.Thread(target=self.generate_images, args=(prompt,), daemon=True)
        thread.start()

    def generate_images(self, prompt: str) -> None:
        try:
            api_key = load_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not found. Set it in a .env file.")

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(MODEL_NAME)

            # Load images if any selected
            images: list[Image.Image] = []
            if self.selected_paths:
                images = load_images(self.selected_paths)

            # Build request parts: prompt + optional images
            parts = [prompt]
            parts.extend(images)

            response = model.generate_content(parts)

            # Save any generated images
            saved = []
            if response and response.candidates:
                parts_out = response.candidates[0].content.parts
                saved = save_generated_images(parts_out)

            # Update UI
            if saved:
                msg = f"Done: saved {len(saved)} image(s) to {OUTPUT_DIR}"
            else:
                msg = "Done: no images returned by the API"

            self.root.after(0, lambda: self.set_status(msg))

        except Exception as e:
            err_msg = format_error_message(e, MODEL_NAME)
            self.root.after(0, lambda: messagebox.showerror("Error", err_msg))
            self.root.after(0, lambda: self.set_status("Error"))
        finally:
            # Re-enable buttons
            self.root.after(0, lambda: self.btn_generate.config(state="normal"))
            self.root.after(0, lambda: self.btn_load.config(state="normal"))
            self.root.after(0, lambda: self.btn_reset.config(state="normal"))
            self.root.after(0, lambda: self.progress.stop())

    def on_reset(self) -> None:
        self.selected_paths = ()
        self.lbl_selected.config(text="선택된 이미지: 0개")
        self.txt_prompt.delete("1.0", "end")
        for child in self.preview_frame.winfo_children():
            child.destroy()
        self.preview_images.clear()
        self.set_status("Ready")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
