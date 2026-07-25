import torch
import tkinter as tk
from tkinter import ttk, messagebox
from transformers import BertTokenizer, BertForSequenceClassification

# ==========================================
# Model Configuration & Loading
# ==========================================
MODEL_PATH = "model_1.pt"
MAX_LEN = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading model to {DEVICE}...")

# Initialize tokenizer and model architecture
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

try:
    # Load the saved weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
except FileNotFoundError:
    print(f"Error: {MODEL_PATH} not found. Please ensure the model file is in the directory.")
    exit()

model.to(DEVICE)
model.eval()


class AIDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI vs Human Text Detector")
        self.root.geometry("600x500")

        # Set a modern theme
        self.style = ttk.Style()
        self.style.configure("TButton", font=("Helvetica", 12))
        self.style.configure("TLabel", font=("Helvetica", 11))

        self.setup_ui()

    def setup_ui(self):
        """Creates the layout for the GUI."""
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Title
        title_label = ttk.Label(
            main_frame,
            text="AI Text Detector",
            font=("Helvetica", 16, "bold")
        )
        title_label.pack(pady=(0, 20))

        # Instructions
        instr_label = ttk.Label(
            main_frame,
            text="Paste the text you want to analyze below:"
        )
        instr_label.pack(anchor=tk.W)

        # Text Input Area (Scrollable)
        self.text_input = tk.Text(
            main_frame,
            height=12,
            width=60,
            font=("Consolas", 11),
            wrap=tk.WORD
        )
        self.text_input.pack(pady=10, fill=tk.BOTH, expand=True)

        # Analyze Button
        self.analyze_btn = ttk.Button(
            main_frame,
            text="Analyze Text",
            command=self.perform_inference
        )
        self.analyze_btn.pack(pady=10)

        # Results Area
        self.result_var = tk.StringVar(value="Result: Pending...")
        self.result_label = ttk.Label(
            main_frame,
            textvariable=self.result_var,
            font=("Helvetica", 14, "bold")
        )
        self.result_label.pack(pady=10)

        self.prob_var = tk.StringVar(value="Probabilities: N/A")
        self.prob_label = ttk.Label(
            main_frame,
            textvariable=self.prob_var,
            font=("Helvetica", 11)
        )
        self.prob_label.pack()

    def perform_inference(self):
        """Handles the logic of getting text from UI and running it through BERT."""
        text = self.text_input.get("1.0", tk.END).strip()

        if not text:
            messagebox.showwarning("Input Error", "Please enter some text to analyze.")
            return

        # 1. Pre-processing
        enc = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )
        ids = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)

        # 2. Model Prediction
        with torch.no_grad():
            logits = model(ids, attention_mask=mask).logits
            probs = torch.softmax(logits, dim=1)[0]
            pred = torch.argmax(probs).item()

        # 3. Update UI based on result (0 = Human, 1 = AI)
        human_prob = probs[0].item()
        ai_prob = probs[1].item()

        if pred == 1:
            res_text = "RESULT: AI GENERATED"
            self.result_label.config(foreground="red")
        else:
            res_text = "RESULT: HUMAN WRITTEN"
            self.result_label.config(foreground="green")

        self.result_var.set(res_text)
        self.prob_var.set(f"Human: {human_prob:.2%} | AI: {ai_prob:.2%}")


if __name__ == "__main__":
    root = tk.Tk()
    app = AIDetectorGUI(root)
    root.mainloop()
