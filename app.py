from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)

# ✅ CORRECT MODEL (only valid one)
model_name = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

model.eval()  # speed boost

def translate(text):
    tokenizer.src_lang = "eng_Latn"
    
    inputs = tokenizer(text, return_tensors="pt")
    
    translated = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("kan_Knda"),
        max_length=20,      # faster
        num_beams=1,        # faster
        do_sample=True      # faster
    )
    
    return tokenizer.decode(translated[0], skip_special_tokens=True)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    
    if request.method == "POST":
        text = request.form["text"]
        result = translate(text)
    
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)